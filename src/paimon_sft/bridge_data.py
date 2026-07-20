"""Round 3 开放式角色指令桥接数据的校验与分组划分。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES, check_leakage, normalize_text
from paimon_sft.inspection import JsonObject

_MEANINGFUL = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")
_FILLER_ONLY = re.compile(r"^[\s唉嗯欸诶啊哦哼喂,.!?~…。，！？、]+$")
# 比例尺中的连续 0 和规范省略号都不是退化；只拦截文字片段四次以上重复。
_REPEAT = re.compile(r"([A-Za-z\u3400-\u9fff]{1,8})\1{3,}")
_AI_FIELDS: tuple[str, ...] = (
    "tool",
    "model",
    "prompt_version",
    "annotated_at",
    "human_review_status",
    "content_origin",
)


def _load_json(path: Path) -> JsonObject:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON object")
    return {str(key): item for key, item in value.items()}


def _load_jsonl(path: Path) -> list[JsonObject]:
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


def _ngrams(text: str, size: int) -> set[str]:
    normalized = normalize_text(text)
    if len(normalized) < size:
        return {normalized} if normalized else set()
    return {normalized[index : index + size] for index in range(len(normalized) - size + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def _protected_prompts(paths: Sequence[Path]) -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    for path in paths:
        for row in _load_jsonl(path):
            value = row.get("prompt")
            if isinstance(value, str) and normalize_text(value):
                prompts.append((path.as_posix(), normalize_text(value)))
    return prompts


def _validate_row(
    row: Mapping[str, Any],
    *,
    config: Mapping[str, Any],
    protected: Sequence[tuple[str, str]],
) -> list[str]:
    errors: list[str] = []
    record_id = str(row.get("record_id", "<missing>"))
    required_strings = (
        "record_id",
        "scenario_id",
        "scenario_family",
        "category",
        "instruction",
        "response",
        "source_id",
        "source_url",
        "source_version",
    )
    for field in required_strings:
        if not isinstance(row.get(field), str) or not str(row[field]).strip():
            errors.append(f"{record_id}: {field} 必须是非空字符串")
    if errors:
        return errors

    instruction = normalize_text(str(row["instruction"]))
    response = normalize_text(str(row["response"]))
    minimum_instruction = int(config["minimum_instruction_characters"])
    minimum_response = int(config["minimum_response_characters"])
    maximum_response = int(config["maximum_response_characters"])
    if len(instruction) < minimum_instruction or not _MEANINGFUL.search(instruction):
        errors.append(f"{record_id}: instruction 信息量不足")
    if not minimum_response <= len(response) <= maximum_response:
        errors.append(f"{record_id}: response 长度不在 {minimum_response}..{maximum_response}")
    if _FILLER_ONLY.fullmatch(response):
        errors.append(f"{record_id}: response 仅包含语气词或标点")
    if instruction == response or instruction in response:
        errors.append(f"{record_id}: response 存在问题回声")
    if _REPEAT.search(response):
        errors.append(f"{record_id}: response 存在退化重复")
    if row["category"] not in config["allowed_categories"]:
        errors.append(f"{record_id}: category 不在允许列表")
    if not isinstance(row.get("expected_traits"), list) or not row["expected_traits"]:
        errors.append(f"{record_id}: expected_traits 必须是非空列表")
    if not isinstance(row.get("risk_tags"), list):
        errors.append(f"{record_id}: risk_tags 必须是列表")

    annotation = row.get("ai_annotation")
    required_ai_fields = tuple(config.get("required_ai_annotation_fields", _AI_FIELDS))
    if not isinstance(annotation, dict) or any(
        not isinstance(annotation.get(field), str) or not str(annotation[field]).strip()
        for field in required_ai_fields
    ):
        errors.append(f"{record_id}: AI 生成元数据不完整")

    size = int(config["near_duplicate_ngram_size"])
    threshold = float(config["near_duplicate_threshold"])
    instruction_ngrams = _ngrams(instruction, size)
    for source, prompt in protected:
        normalized_prompt = normalize_text(prompt)
        if instruction == normalized_prompt:
            errors.append(f"{record_id}: 与受保护题精确重合 ({source})")
            break
        if _jaccard(instruction_ngrams, _ngrams(normalized_prompt, size)) >= threshold:
            errors.append(f"{record_id}: 与受保护题近重复 ({source})")
            break
    return errors


def _split_families(
    rows: Sequence[JsonObject], ratios: Mapping[str, Any]
) -> dict[str, str]:
    ratio_values = {split: float(ratios[split]) for split in SPLIT_NAMES}
    if abs(sum(ratio_values.values()) - 1.0) > 1e-9:
        raise ValueError("split_ratios 之和必须为 1")
    families = sorted(
        {str(row["scenario_family"]) for row in rows},
        key=lambda value: hashlib.sha256(f"bridge-v1:{value}".encode()).hexdigest(),
    )
    total = len(families)
    counts = {
        "train": int(total * ratio_values["train"]),
        "validation": int(total * ratio_values["validation"]),
    }
    counts["test"] = total - counts["train"] - counts["validation"]
    # pilot 也必须有完整三划分，便于早期验证泄漏规则。
    if total >= 3:
        for split in ("validation", "test"):
            if counts[split] == 0:
                counts[split] = 1
                counts["train"] -= 1
    result: dict[str, str] = {}
    offset = 0
    for split in SPLIT_NAMES:
        for family in families[offset : offset + counts[split]]:
            result[family] = split
        offset += counts[split]
    return result


def build_bridge_pilot(
    rows: Sequence[JsonObject],
    *,
    config: Mapping[str, Any],
    protected_prompts: Sequence[tuple[str, str]],
) -> tuple[dict[str, list[JsonObject]], JsonObject]:
    """校验 pilot，按场景家族划分，并输出 ms-swift messages 数据。"""

    errors: list[str] = []
    record_ids: set[str] = set()
    scenario_ids: set[str] = set()
    instructions: set[str] = set()
    for row in rows:
        errors.extend(_validate_row(row, config=config, protected=protected_prompts))
        for field, seen in (
            ("record_id", record_ids),
            ("scenario_id", scenario_ids),
        ):
            value = str(row.get(field, ""))
            if value in seen:
                errors.append(f"{value}: {field} 重复")
            seen.add(value)
        instruction = normalize_text(str(row.get("instruction", "")))
        if instruction in instructions:
            errors.append(f"{row.get('record_id')}: instruction 重复")
        instructions.add(instruction)
    if errors:
        raise ValueError("\n".join(errors[:100]))

    family_splits = _split_families(rows, config["split_ratios"])
    output: dict[str, list[JsonObject]] = {split: [] for split in SPLIT_NAMES}
    category_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    system_prompt = normalize_text(str(config["system_prompt"]))
    for row in rows:
        split = family_splits[str(row["scenario_family"])]
        item = dict(row)
        item["instruction"] = normalize_text(str(row["instruction"]))
        item["response"] = normalize_text(str(row["response"]))
        item["split"] = split
        item["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": item["instruction"]},
            {"role": "assistant", "content": item["response"]},
        ]
        item["quality_flags"] = ["round3_bridge_contract_passed"]
        output[split].append(item)
        category_counts[str(row["category"])] += 1
        family_counts[str(row["scenario_family"])] += 1
    for split in SPLIT_NAMES:
        output[split].sort(key=lambda row: str(row["record_id"]))

    leakage = check_leakage(output)
    if not leakage["passed"]:
        raise ValueError("bridge pilot 的 source_id 或内容泄漏检查失败")
    split_families = {
        split: sorted(
            {str(row["scenario_family"]) for row in split_rows}
        )
        for split, split_rows in output.items()
    }
    return output, {
        "schema_version": "1.0",
        "iteration_id": config["iteration_id"],
        "passed": True,
        "input_record_count": len(rows),
        "output_record_count": sum(len(items) for items in output.values()),
        "split_record_counts": {split: len(output[split]) for split in SPLIT_NAMES},
        "split_scenario_families": split_families,
        "category_counts": dict(sorted(category_counts.items())),
        "scenario_family_counts": dict(sorted(family_counts.items())),
        "protected_prompt_count": len(protected_prompts),
        "protected_prompt_overlap_count": 0,
        "leakage_check": leakage,
        "human_review_status_counts": dict(
            sorted(
                Counter(
                    str(row["ai_annotation"]["human_review_status"]) for row in rows
                ).items()
            )
        ),
        "ready_for_scale_up": False,
        "scale_up_blocker": "pilot 需先完成独立 AI 语义审查和人工抽查",
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bridge_data_v1.json"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    config = _load_json(args.config)
    input_path = args.input or Path(str(config["input_path"]))
    output_dir = args.output_dir or Path(str(config["output_dir"]))
    report_path = args.report or Path(str(config["report_path"]))
    protected = _protected_prompts(
        [Path(str(path)) for path in config["protected_prompt_sets"]]
    )
    output, report = build_bridge_pilot(
        _load_jsonl(input_path), config=config, protected_prompts=protected
    )
    report["config"] = args.config.as_posix()
    report["input_path"] = input_path.as_posix()
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    targets = [output_dir / f"{split}.jsonl" for split in SPLIT_NAMES] + [report_path]
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    for split in SPLIT_NAMES:
        _write_jsonl(output_dir / f"{split}.jsonl", output[split])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
