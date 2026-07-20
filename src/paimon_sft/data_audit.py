"""全量审计 processed SFT 数据并生成确定性人工复核样本。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES
from paimon_sft.inspection import JsonObject

EXPECTED_ROLES: tuple[str, ...] = ("system", "user", "assistant")
REQUIRED_STRING_FIELDS: tuple[str, ...] = (
    "record_id",
    "source_id",
    "source_url",
    "source_version",
    "language",
    "scene",
    "speaker",
    "instruction",
    "response",
    "split",
)


def _load_jsonl(path: Path) -> list[JsonObject]:
    if not path.is_file():
        raise FileNotFoundError(f"数据文件不存在: {path}")
    rows: list[JsonObject] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} JSON 无效") from error
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 必须是 JSON object")
            rows.append({str(key): item for key, item in value.items()})
    if not rows:
        raise ValueError(f"数据文件为空: {path}")
    return rows


def _percentile(values: Sequence[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def _length_stats(values: Sequence[str]) -> JsonObject:
    lengths = [len(value) for value in values]
    return {
        "min": min(lengths),
        "p50": _percentile(lengths, 0.50),
        "p95": _percentile(lengths, 0.95),
        "p99": _percentile(lengths, 0.99),
        "max": max(lengths),
        "total_characters": sum(lengths),
    }


def _content_hash(row: Mapping[str, Any]) -> str:
    payload = json.dumps(
        [row.get("instruction"), row.get("response")],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_row(row: Mapping[str, Any], *, expected_split: str, location: str) -> list[str]:
    errors: list[str] = []
    for field in REQUIRED_STRING_FIELDS:
        if not isinstance(row.get(field), str) or not str(row[field]).strip():
            errors.append(f"{location}: {field} 必须是非空字符串")
    if row.get("split") != expected_split:
        errors.append(f"{location}: split 与文件名不一致")
    if row.get("speaker") != "派蒙":
        errors.append(f"{location}: speaker 必须为派蒙")

    context = row.get("context")
    if not isinstance(context, list) or len(context) != 1 or not isinstance(context[0], dict):
        errors.append(f"{location}: context 必须包含一条对象")
    elif (
        not isinstance(context[0].get("speaker"), str)
        or not isinstance(context[0].get("text"), str)
        or context[0].get("text") != row.get("instruction")
    ):
        errors.append(f"{location}: context 与 instruction 不一致")

    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        errors.append(f"{location}: messages 必须包含三条消息")
    else:
        roles = tuple(
            item.get("role") if isinstance(item, dict) else None for item in messages
        )
        if roles != EXPECTED_ROLES:
            errors.append(f"{location}: messages 角色顺序错误")
        elif (
            messages[1].get("content") != row.get("instruction")
            or messages[2].get("content") != row.get("response")
            or not isinstance(messages[0].get("content"), str)
            or not messages[0]["content"].strip()
        ):
            errors.append(f"{location}: messages 内容与标准字段不一致")

    if not isinstance(row.get("quality_flags"), list):
        errors.append(f"{location}: quality_flags 必须是列表")
    if row.get("ai_annotation") is not None and not isinstance(row.get("ai_annotation"), dict):
        errors.append(f"{location}: ai_annotation 必须为 null 或对象")
    locator = row.get("raw_locator")
    if not isinstance(locator, dict) or any(
        key not in locator
        for key in (
            "file",
            "component_anchor",
            "predecessor_dialog_id",
            "response_dialog_ids",
        )
    ):
        errors.append(f"{location}: raw_locator 不完整")
    return errors


def audit_dataset(input_dir: Path) -> tuple[dict[str, list[JsonObject]], JsonObject]:
    """检查全部划分的契约、唯一性、来源隔离与长度分布。"""

    splits = {
        split: _load_jsonl(input_dir / f"{split}.jsonl") for split in SPLIT_NAMES
    }
    errors: list[str] = []
    record_locations: dict[str, str] = {}
    source_sets: dict[str, set[str]] = {}
    content_sets: dict[str, set[str]] = {}
    split_stats: JsonObject = {}
    for split, rows in splits.items():
        for row_number, row in enumerate(rows, start=1):
            location = f"{split}.jsonl:{row_number}"
            errors.extend(_validate_row(row, expected_split=split, location=location))
            record_id = row.get("record_id")
            if isinstance(record_id, str):
                if record_id in record_locations:
                    errors.append(
                        f"{location}: record_id 与 {record_locations[record_id]} 重复"
                    )
                record_locations[record_id] = location
        source_sets[split] = {
            str(row["source_id"]) for row in rows if isinstance(row.get("source_id"), str)
        }
        content_sets[split] = {_content_hash(row) for row in rows}
        message_texts = [
            "".join(
                str(message.get("content", ""))
                for message in row.get("messages", [])
                if isinstance(message, dict)
            )
            for row in rows
        ]
        split_stats[split] = {
            "record_count": len(rows),
            "source_count": len(source_sets[split]),
            "file_bytes": (input_dir / f"{split}.jsonl").stat().st_size,
            "instruction_length": _length_stats(
                [str(row.get("instruction", "")) for row in rows]
            ),
            "response_length": _length_stats(
                [str(row.get("response", "")) for row in rows]
            ),
            "messages_length": _length_stats(message_texts),
        }

    source_overlaps: JsonObject = {}
    content_overlaps: JsonObject = {}
    for index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[index + 1 :]:
            pair = f"{left}__{right}"
            source_overlaps[pair] = len(source_sets[left] & source_sets[right])
            content_overlaps[pair] = len(content_sets[left] & content_sets[right])
            if source_overlaps[pair] or content_overlaps[pair]:
                errors.append(f"{pair}: 检测到跨集合来源或内容泄漏")

    report: JsonObject = {
        "schema_version": "1.0",
        "passed": not errors,
        "input_dir": input_dir.as_posix(),
        "total_record_count": sum(len(rows) for rows in splits.values()),
        "unique_record_id_count": len(record_locations),
        "split_stats": split_stats,
        "source_id_overlap_counts": source_overlaps,
        "exact_content_overlap_counts": content_overlaps,
        "format_error_count": len(errors),
        "format_errors": errors[:100],
        "token_count": None,
        "token_count_note": "未下载或调用 tokenizer；训练前可用固定模型 tokenizer 离线补充精确 token 统计。",
    }
    return splits, report


def _length_bucket(response: str) -> str:
    if len(response) <= 10:
        return "short"
    if len(response) <= 50:
        return "medium"
    return "long"


def build_review_sample(
    splits: Mapping[str, Sequence[JsonObject]], *, sample_size: int = 200
) -> list[JsonObject]:
    """按划分和回复长度系统抽样，覆盖短、中、长回复。"""

    if sample_size < 1:
        raise ValueError("sample_size 必须大于 0")
    total = sum(len(rows) for rows in splits.values())
    target = min(sample_size, total)
    quotas = {
        "train": min(len(splits["train"]), math.floor(target * 0.8)),
        "validation": min(len(splits["validation"]), math.floor(target * 0.1)),
        "test": min(len(splits["test"]), target - math.floor(target * 0.8) - math.floor(target * 0.1)),
    }
    remaining = target - sum(quotas.values())
    for split in SPLIT_NAMES:
        available = len(splits[split]) - quotas[split]
        take = min(remaining, max(0, available))
        quotas[split] += take
        remaining -= take

    selected: list[JsonObject] = []
    for split in SPLIT_NAMES:
        ordered = sorted(
            splits[split], key=lambda row: (len(str(row["response"])), str(row["record_id"]))
        )
        quota = quotas[split]
        if quota == 0:
            continue
        indices = [min(len(ordered) - 1, int((index + 0.5) * len(ordered) / quota)) for index in range(quota)]
        for row_index in indices:
            row = ordered[row_index]
            selected.append(
                {
                    "review_id": f"review_{len(selected) + 1:04d}",
                    "record_id": row["record_id"],
                    "split": split,
                    "response_length_bucket": _length_bucket(str(row["response"])),
                    "previous_speaker": row["context"][0]["speaker"],
                    "instruction": row["instruction"],
                    "response": row["response"],
                    "source_id": row["source_id"],
                    "raw_locator": row["raw_locator"],
                    "human_review": {
                        "context_valid": None,
                        "paimon_style_valid": None,
                        "noise_detected": None,
                        "keep": None,
                        "notes": "",
                    },
                }
            )
    return selected


def estimate_training_scale(report: Mapping[str, Any], config: Mapping[str, Any]) -> JsonObject:
    """根据样本数和训练配置计算 step 规模，不启动 tokenizer 或训练。"""

    training = config.get("training")
    if not isinstance(training, dict):
        raise ValueError("训练配置缺少 training 段")
    split_stats = report.get("split_stats")
    if not isinstance(split_stats, dict) or not isinstance(split_stats.get("train"), dict):
        raise ValueError("审计报告缺少 train 统计")
    train_count = int(split_stats["train"]["record_count"])
    validation_count = int(split_stats["validation"]["record_count"])
    batch_size = int(training["per_device_train_batch_size"])
    accumulation = int(training["gradient_accumulation_steps"])
    epochs = float(training["num_train_epochs"])
    eval_steps = int(training["eval_steps"])
    if min(batch_size, accumulation, eval_steps) < 1 or epochs <= 0:
        raise ValueError("训练规模参数必须大于 0")
    optimizer_steps_per_epoch = math.ceil(train_count / batch_size / accumulation)
    total_optimizer_steps = math.ceil(optimizer_steps_per_epoch * epochs)
    scheduled_evaluations = total_optimizer_steps // eval_steps
    return {
        "train_records_per_epoch": train_count,
        "epochs": epochs,
        "effective_batch_size": batch_size * accumulation,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "estimated_total_optimizer_steps": total_optimizer_steps,
        "eval_steps": eval_steps,
        "estimated_scheduled_evaluations": scheduled_evaluations,
        "validation_records_per_evaluation": validation_count,
        "estimated_validation_record_passes": scheduled_evaluations * validation_count,
        "note": "仅为基于记录数的离线估算，不包含模板 token 数、吞吐和实际墙钟时间。",
    }


def evaluate_length_mix(
    splits: Mapping[str, Sequence[JsonObject]], policy: Mapping[str, Any]
) -> JsonObject:
    """按配置检查短、中、长回复比例，防止重建后分布静默漂移。"""

    buckets = policy.get("buckets")
    if not isinstance(buckets, list) or not buckets:
        raise ValueError("长度比例配置缺少 buckets")
    results: JsonObject = {}
    passed = True
    for split, rows in splits.items():
        split_result: JsonObject = {}
        assigned = 0
        for bucket in buckets:
            if not isinstance(bucket, dict):
                raise ValueError("长度 bucket 必须是对象")
            name = str(bucket["name"])
            minimum = int(bucket["min_length"])
            maximum_value = bucket.get("max_length")
            maximum = int(maximum_value) if maximum_value is not None else None
            count = sum(
                minimum <= len(str(row["response"]))
                and (maximum is None or len(str(row["response"])) <= maximum)
                for row in rows
            )
            ratio = count / len(rows)
            bucket_passed = float(bucket["min_ratio"]) <= ratio <= float(bucket["max_ratio"])
            passed = passed and bucket_passed
            assigned += count
            split_result[name] = {
                "count": count,
                "ratio": round(ratio, 6),
                "allowed_ratio": [bucket["min_ratio"], bucket["max_ratio"]],
                "passed": bucket_passed,
            }
        if assigned != len(rows):
            raise ValueError(f"{split} 有记录未被长度 bucket 覆盖或被重复覆盖")
        results[split] = split_result
    return {
        "passed": passed,
        "metric": policy.get("metric"),
        "strategy": policy.get("strategy"),
        "splits": results,
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/genshin_data_full"))
    parser.add_argument("--report", type=Path, default=Path("reports/genshin_data_quality_audit.json"))
    parser.add_argument("--review-sample", type=Path, default=Path("reports/genshin_data_review_sample.jsonl"))
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--training-config", type=Path, default=Path("configs/qwen3_5_2b_qlora.json"))
    parser.add_argument("--mix-policy", type=Path, default=Path("configs/data_mix_v1.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    splits, report = audit_dataset(args.input_dir)
    with args.training_config.open("r", encoding="utf-8") as stream:
        training_config = json.load(stream)
    if not isinstance(training_config, dict):
        raise ValueError("训练配置必须是 JSON object")
    report["training_scale_estimate"] = estimate_training_scale(report, training_config)
    with args.mix_policy.open("r", encoding="utf-8") as stream:
        mix_policy = json.load(stream)
    if not isinstance(mix_policy, dict):
        raise ValueError("长度比例配置必须是 JSON object")
    report["length_mix"] = evaluate_length_mix(splits, mix_policy)
    report["passed"] = bool(report["passed"] and report["length_mix"]["passed"])
    sample = build_review_sample(splits, sample_size=args.sample_size)
    report["review_sample_count"] = len(sample)
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if not report["passed"]:
        raise ValueError("数据格式审计失败")
    if args.dry_run:
        return 0
    existing = [path for path in (args.report, args.review_sample) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_jsonl(args.review_sample, sample)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
