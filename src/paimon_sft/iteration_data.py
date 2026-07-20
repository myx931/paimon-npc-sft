"""从首轮 reviewed 数据构建更完整、可追溯的 v2 候选训练集。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES, check_leakage, normalize_text
from paimon_sft.inspection import JsonObject

_MEANINGFUL = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")
_DEGENERATE_REPEAT = re.compile(r"(.{1,4})\1{7,}")
_LEADING_INTERJECTIONS: tuple[str, ...] = ("唔", "嗯", "欸", "诶", "哼", "喂", "啊", "哦")


def _load_json(path: Path) -> JsonObject:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON object")
    return {str(key): item for key, item in value.items()}


def _load_jsonl(path: Path) -> list[JsonObject]:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    rows: list[JsonObject] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 必须是 JSON object")
            rows.append({str(key): item for key, item in value.items()})
    return rows


def _stable_key(row: Mapping[str, Any], *, salt: str) -> str:
    payload = f"{salt}:{row.get('record_id', '')}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _starts_with_interjection(response: str) -> bool:
    return response.startswith(_LEADING_INTERJECTIONS)


def _bucket_name(response: str, buckets: Sequence[Mapping[str, Any]]) -> str | None:
    length = len(response)
    for bucket in buckets:
        minimum = bucket.get("min_length")
        maximum = bucket.get("max_length")
        if isinstance(minimum, int) and length >= minimum and (
            maximum is None or isinstance(maximum, int) and length <= maximum
        ):
            return str(bucket["name"])
    return None


def _reject_reason(
    row: Mapping[str, Any], *, minimum_instruction: int, minimum_response: int
) -> str | None:
    instruction = normalize_text(str(row.get("instruction", "")))
    response = normalize_text(str(row.get("response", "")))
    if len(instruction) < minimum_instruction or not _MEANINGFUL.search(instruction):
        return "low_information_instruction"
    if len(response) < minimum_response or not _MEANINGFUL.search(response):
        return "low_information_response"
    if instruction == response:
        return "exact_prompt_echo"
    if _DEGENERATE_REPEAT.search(response):
        return "degenerate_repetition"
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return "invalid_messages"
    return None


def _target_counts(
    available: Mapping[str, int], ratios: Mapping[str, float]
) -> dict[str, int]:
    if not ratios or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("长度桶 target_ratio 之和必须为 1")
    if any(ratio <= 0 for ratio in ratios.values()):
        raise ValueError("长度桶 target_ratio 必须大于 0")
    total = int(min(available.get(name, 0) / ratio for name, ratio in ratios.items()))
    if total < 1:
        raise ValueError("没有足够数据满足长度配比")
    counts = {name: int(total * ratio) for name, ratio in ratios.items()}
    remainder = total - sum(counts.values())
    order = sorted(
        ratios,
        key=lambda name: (-(total * ratios[name] - counts[name]), name),
    )
    for name in order[:remainder]:
        counts[name] += 1
    return counts


def _select_bucket(
    rows: Sequence[JsonObject],
    *,
    target: int,
    interjection_ratio: float,
    salt: str,
) -> list[JsonObject]:
    interjections = sorted(
        (row for row in rows if _starts_with_interjection(str(row["response"]))),
        key=lambda row: _stable_key(row, salt=f"{salt}:interjection"),
    )
    regular = sorted(
        (row for row in rows if not _starts_with_interjection(str(row["response"]))),
        key=lambda row: _stable_key(row, salt=f"{salt}:regular"),
    )
    interjection_target = min(len(interjections), int(target * interjection_ratio))
    regular_target = min(len(regular), target - interjection_target)
    selected = regular[:regular_target] + interjections[:interjection_target]
    if len(selected) < target:
        used = {str(row["record_id"]) for row in selected}
        remainder = sorted(
            (row for row in rows if str(row["record_id"]) not in used),
            key=lambda row: _stable_key(row, salt=f"{salt}:remainder"),
        )
        selected.extend(remainder[: target - len(selected)])
    return sorted(selected, key=lambda row: str(row["record_id"]))


def _eval_prompts(eval_path: Path) -> set[str]:
    return {
        normalize_text(str(row.get("prompt", "")))
        for row in _load_jsonl(eval_path)
        if normalize_text(str(row.get("prompt", "")))
    }


def build_v2_candidate(
    splits: Mapping[str, Sequence[JsonObject]],
    *,
    recipe: Mapping[str, Any],
    eval_prompts: set[str],
) -> tuple[dict[str, list[JsonObject]], JsonObject]:
    """按确定性质量门禁和长度配比构建 v2；固定评估题只参与泄漏阻断。"""

    minimum_instruction = int(recipe["minimum_instruction_characters"])
    minimum_response = int(recipe["minimum_response_characters"])
    buckets = recipe["length_buckets"]
    if not isinstance(buckets, list) or not buckets:
        raise ValueError("length_buckets 必须是非空列表")
    ratios = {str(bucket["name"]): float(bucket["target_ratio"]) for bucket in buckets}
    interjection_ratio = float(recipe["leading_interjection_ratio"])
    if not 0 <= interjection_ratio <= 1:
        raise ValueError("leading_interjection_ratio 必须位于 0 到 1")
    system_prompt = normalize_text(str(recipe["system_prompt"]))
    if not system_prompt:
        raise ValueError("system_prompt 不能为空")

    output: dict[str, list[JsonObject]] = {}
    split_reports: JsonObject = {}
    all_rejections: Counter[str] = Counter()
    eval_overlap_ids: list[str] = []
    for split in SPLIT_NAMES:
        accepted_by_bucket: dict[str, list[JsonObject]] = {name: [] for name in ratios}
        rejections: Counter[str] = Counter()
        for row in splits[split]:
            reason = _reject_reason(
                row,
                minimum_instruction=minimum_instruction,
                minimum_response=minimum_response,
            )
            instruction = normalize_text(str(row.get("instruction", "")))
            if instruction in eval_prompts:
                eval_overlap_ids.append(str(row.get("record_id", "")))
                reason = "fixed_eval_prompt_overlap"
            if reason is not None:
                rejections[reason] += 1
                continue
            bucket = _bucket_name(str(row["response"]), buckets)
            if bucket not in accepted_by_bucket:
                rejections["outside_length_buckets"] += 1
                continue
            accepted_by_bucket[bucket].append(dict(row))

        available = {name: len(rows) for name, rows in accepted_by_bucket.items()}
        targets = _target_counts(available, ratios)
        selected: list[JsonObject] = []
        for name in ratios:
            selected.extend(
                _select_bucket(
                    accepted_by_bucket[name],
                    target=targets[name],
                    interjection_ratio=interjection_ratio,
                    salt=f"{recipe['iteration_id']}:{split}:{name}",
                )
            )
        for row in selected:
            messages = [dict(message) for message in row["messages"]]
            messages[0] = {"role": "system", "content": system_prompt}
            row["messages"] = messages
            flags = list(row.get("quality_flags", []))
            flags.append("v2_quality_and_length_mix_selected")
            row["quality_flags"] = sorted(set(str(flag) for flag in flags))
            row["iteration_metadata"] = {
                "iteration_id": recipe["iteration_id"],
                "source_dataset": recipe["input_dir"],
                "target_length_bucket": _bucket_name(str(row["response"]), buckets),
                "target_system_prompt_version": "v2",
            }
        output[split] = sorted(selected, key=lambda row: str(row["record_id"]))
        all_rejections.update(rejections)
        split_reports[split] = {
            "input_count": len(splits[split]),
            "available_by_bucket": available,
            "target_by_bucket": targets,
            "output_count": len(output[split]),
            "leading_interjection_count": sum(
                _starts_with_interjection(str(row["response"])) for row in output[split]
            ),
            "rejection_reasons": dict(sorted(rejections.items())),
        }

    if eval_overlap_ids:
        raise ValueError(f"检测到固定评估题泄漏: {sorted(eval_overlap_ids)}")
    leakage = check_leakage(output)
    if not leakage["passed"]:
        raise ValueError("v2 candidate 来源或内容泄漏检查失败")
    report: JsonObject = {
        "schema_version": "2.0",
        "iteration_id": recipe["iteration_id"],
        "input_record_count": sum(len(rows) for rows in splits.values()),
        "output_record_count": sum(len(rows) for rows in output.values()),
        "split_reports": split_reports,
        "rejection_reasons": dict(sorted(all_rejections.items())),
        "fixed_eval_overlap_count": 0,
        "leakage_check": leakage,
        "system_prompt": system_prompt,
    }
    return output, report


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data_recipe_v2.json"))
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report", type=Path, default=Path("reports/data_recipe_v2.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    recipe = _load_json(args.config)
    input_dir = args.input_dir or Path(str(recipe["input_dir"]))
    output_dir = args.output_dir or Path(str(recipe["output_dir"]))
    splits = {split: _load_jsonl(input_dir / f"{split}.jsonl") for split in SPLIT_NAMES}
    output, report = build_v2_candidate(
        splits,
        recipe=recipe,
        eval_prompts=_eval_prompts(Path(str(recipe["eval_set"]))),
    )
    report["config"] = args.config.as_posix()
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    targets = [output_dir / f"{split}.jsonl" for split in SPLIT_NAMES]
    targets.append(args.report)
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    for split in SPLIT_NAMES:
        _write_jsonl(output_dir / f"{split}.jsonl", output[split])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
