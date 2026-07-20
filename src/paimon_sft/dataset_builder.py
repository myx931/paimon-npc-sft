"""将原始记录构建为可审计的派蒙 SFT 数据。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paimon_sft.inspection import (
    CONTEXT_FIELDS,
    SOURCE_FIELDS,
    SPEAKER_FIELDS,
    TARGET_SPEAKERS,
    TEXT_FIELDS,
    JsonObject,
    LoadedRecord,
    load_directory,
)

SYSTEM_PROMPT = (
    "你是派蒙，是旅行者的旅伴和向导。你活泼、好奇、喜欢美食和宝藏，"
    "说话直接，偶尔吐槽旅行者，但始终关心同伴。"
)
SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test")
AI_ANNOTATION_FIELDS: tuple[str, ...] = (
    "tool",
    "model",
    "prompt_version",
    "annotated_at",
    "human_review_status",
)


@dataclass(frozen=True, slots=True)
class BuildConfig:
    """确定性数据构建配置。"""

    seed: int = 42
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    language: str = "zh-CN"
    system_prompt: str = SYSTEM_PROMPT

    def validate(self) -> None:
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(ratio < 0 for ratio in ratios):
            raise ValueError("划分比例不能为负数")
        if abs(sum(ratios) - 1.0) > 1e-9:
            raise ValueError("训练、验证和测试比例之和必须为 1")
        if self.train_ratio <= 0:
            raise ValueError("训练集比例必须大于 0")


@dataclass(frozen=True, slots=True)
class RejectedRecord:
    """被拒绝记录及其可审计原因。"""

    file: str
    row: int
    source_id: str | None
    reason: str

    def as_dict(self) -> JsonObject:
        return {
            "file": self.file,
            "row": self.row,
            "source_id": self.source_id,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class BuildResult:
    """构建后的分组数据、拒绝记录和报告。"""

    splits: dict[str, list[JsonObject]]
    rejected: list[RejectedRecord]
    report: JsonObject


def normalize_text(value: str) -> str:
    """统一 Unicode、换行和多余空白，不做语义改写。"""

    normalized = unicodedata.normalize("NFKC", value)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def _first_value(record: Mapping[str, Any], fields: Iterable[str]) -> Any:
    for field in fields:
        value = record.get(field)
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, (list, dict)) and not value:
            continue
        return value
    return None


def _string_value(record: Mapping[str, Any], fields: Iterable[str]) -> str | None:
    value = _first_value(record, fields)
    if value is None:
        return None
    normalized = normalize_text(str(value))
    return normalized or None


def _record_id(source_id: str, instruction: str, response: str) -> str:
    payload = json.dumps(
        [source_id, instruction, response], ensure_ascii=False, separators=(",", ":")
    )
    return f"paimon_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _content_hash(sample: Mapping[str, Any]) -> str:
    payload = json.dumps(
        [sample["instruction"], sample["response"]],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _reject(record: LoadedRecord, reason: str) -> RejectedRecord:
    raw_source_id = record.data.get("source_id")
    source_id = str(raw_source_id).strip() if raw_source_id is not None else None
    return RejectedRecord(record.file, record.row, source_id or None, reason)


def canonicalize_record(
    record: LoadedRecord, *, config: BuildConfig
) -> tuple[JsonObject | None, RejectedRecord | None]:
    """将一条派蒙记录转为统一 schema；非目标角色单独计数。"""

    speaker = _string_value(record.data, SPEAKER_FIELDS)
    if speaker is None:
        return None, _reject(record, "missing_speaker")
    if speaker.casefold() not in TARGET_SPEAKERS:
        return None, _reject(record, "non_target_speaker")

    response = _string_value(record.data, TEXT_FIELDS)
    if response is None:
        return None, _reject(record, "missing_response")
    instruction = _string_value(record.data, CONTEXT_FIELDS)
    if instruction is None:
        return None, _reject(record, "missing_instruction")

    source_values: dict[str, str] = {}
    for field in SOURCE_FIELDS:
        value = _string_value(record.data, (field,))
        if value is None:
            return None, _reject(record, f"missing_{field}")
        source_values[field] = value
    previous_speaker = _string_value(record.data, ("previous_speaker",)) or "旅行者"
    source_id = source_values["source_id"]
    ai_annotation = record.data.get("ai_annotation")
    if ai_annotation is not None:
        if not isinstance(ai_annotation, dict) or any(
            _string_value(ai_annotation, (field,)) is None
            for field in AI_ANNOTATION_FIELDS
        ):
            return None, _reject(record, "invalid_ai_annotation")
    content_origin = _string_value(record.data, ("content_origin",))
    if (
        content_origin is not None
        and "ai" in content_origin.casefold()
        and ai_annotation is None
    ):
        return None, _reject(record, "missing_ai_annotation")
    scene = _string_value(record.data, ("scene", "source_name"))
    quality_flags: list[str] = []
    if "previous_speaker" not in record.data:
        quality_flags.append("previous_speaker_inferred_as_traveler")

    sample: JsonObject = {
        "record_id": _record_id(source_id, instruction, response),
        **source_values,
        "language": config.language,
        "scene": scene,
        "speaker": "派蒙",
        "context": [{"speaker": previous_speaker, "text": instruction}],
        "instruction": instruction,
        "response": response,
        "quality_flags": quality_flags,
        "ai_annotation": ai_annotation,
        "split": None,
        "messages": [
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ],
    }
    raw_locator = record.data.get("raw_locator")
    if isinstance(raw_locator, dict):
        # processed 数据继续保留原始图节点定位，便于逐条回查。
        sample["raw_locator"] = dict(raw_locator)
    return sample, None


def _split_counts(group_count: int, ratios: Sequence[float]) -> list[int]:
    """小数据集也尽量覆盖启用的集合，同时把剩余组按比例分配。"""

    counts = [0] * len(ratios)
    active = [index for index, ratio in enumerate(ratios) if ratio > 0]
    if not active or group_count == 0:
        return counts

    if group_count < len(active):
        priority = sorted(active, key=lambda index: (-ratios[index], index))
        for index in priority[:group_count]:
            counts[index] = 1
        return counts

    quotas = [group_count * ratio / sum(ratios) for ratio in ratios]
    floors = [int(quota) for quota in quotas]
    counts = list(floors)
    leftover = group_count - sum(floors)
    order = sorted(
        active,
        key=lambda index: (-(quotas[index] - floors[index]), -ratios[index], index),
    )
    for index in order[:leftover]:
        counts[index] += 1

    # 当来源组足够时，启用的 validation/test 至少各分到一组；从最富余集合调剂。
    for empty_index in (index for index in active if counts[index] == 0):
        donor = max(
            (index for index in active if counts[index] > 1),
            key=lambda index: (counts[index] - quotas[index], counts[index], -index),
        )
        counts[donor] -= 1
        counts[empty_index] += 1
    return counts


def assign_splits(
    samples: Sequence[JsonObject], *, config: BuildConfig
) -> dict[str, list[JsonObject]]:
    """以 source_id 为不可拆分分组，确定性划分三个集合。"""

    config.validate()
    grouped: dict[str, list[JsonObject]] = {}
    for sample in samples:
        grouped.setdefault(str(sample["source_id"]), []).append(sample)

    source_ids = sorted(grouped)
    random.Random(config.seed).shuffle(source_ids)
    counts = _split_counts(
        len(source_ids),
        (config.train_ratio, config.validation_ratio, config.test_ratio),
    )

    splits: dict[str, list[JsonObject]] = {name: [] for name in SPLIT_NAMES}
    offset = 0
    for split_name, count in zip(SPLIT_NAMES, counts, strict=True):
        for source_id in source_ids[offset : offset + count]:
            for original in grouped[source_id]:
                sample = dict(original)
                sample["split"] = split_name
                splits[split_name].append(sample)
        offset += count
    return splits


def check_leakage(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> JsonObject:
    """检查 source_id 和精确内容哈希是否跨集合。"""

    source_sets = {
        name: {str(sample["source_id"]) for sample in samples}
        for name, samples in splits.items()
    }
    hash_sets = {
        name: {_content_hash(sample) for sample in samples}
        for name, samples in splits.items()
    }
    source_overlaps: dict[str, list[str]] = {}
    content_overlaps: dict[str, list[str]] = {}
    for left_index, left in enumerate(SPLIT_NAMES):
        for right in SPLIT_NAMES[left_index + 1 :]:
            pair = f"{left}__{right}"
            source_overlaps[pair] = sorted(source_sets.get(left, set()) & source_sets.get(right, set()))
            content_overlaps[pair] = sorted(hash_sets.get(left, set()) & hash_sets.get(right, set()))

    passed = not any(source_overlaps.values()) and not any(content_overlaps.values())
    return {
        "passed": passed,
        "source_id_overlaps": source_overlaps,
        "exact_content_hash_overlaps": content_overlaps,
    }


def build_dataset(
    records: Sequence[LoadedRecord], *, config: BuildConfig | None = None
) -> BuildResult:
    """校验、规范化、全局精确去重、分组划分并检查泄漏。"""

    active_config = config or BuildConfig()
    active_config.validate()
    accepted: list[JsonObject] = []
    rejected: list[RejectedRecord] = []
    seen_content: set[str] = set()

    for record in records:
        sample, rejection = canonicalize_record(record, config=active_config)
        if rejection is not None:
            rejected.append(rejection)
            continue
        assert sample is not None
        content_hash = _content_hash(sample)
        if content_hash in seen_content:
            rejected.append(_reject(record, "exact_duplicate"))
            continue
        seen_content.add(content_hash)
        accepted.append(sample)

    splits = assign_splits(accepted, config=active_config)
    leakage = check_leakage(splits)
    if not leakage["passed"]:
        raise ValueError("数据划分泄漏检查失败")

    rejection_counts = Counter(item.reason for item in rejected)
    report: JsonObject = {
        "schema_version": "1.0",
        "parameters": {
            "seed": active_config.seed,
            "ratios": {
                "train": active_config.train_ratio,
                "validation": active_config.validation_ratio,
                "test": active_config.test_ratio,
            },
            "language": active_config.language,
        },
        "input_record_count": len(records),
        "accepted_record_count": len(accepted),
        "rejected_record_count": len(rejected),
        "rejection_reasons": dict(sorted(rejection_counts.items())),
        "split_record_counts": {
            name: len(samples) for name, samples in splits.items()
        },
        "split_source_counts": {
            name: len({sample["source_id"] for sample in samples})
            for name, samples in splits.items()
        },
        "leakage_check": leakage,
        "rejected_records": [item.as_dict() for item in rejected],
    }
    return BuildResult(splits=splits, rejected=rejected, report=report)


def _render_jsonl(records: Sequence[Mapping[str, Any]]) -> str:
    return "".join(
        f"{json.dumps(record, ensure_ascii=False, sort_keys=True)}\n"
        for record in records
    )


def write_result(
    result: BuildResult, *, output_dir: Path, report_path: Path, force: bool = False
) -> None:
    """写入派生数据；默认拒绝覆盖已有产物。"""

    targets = [output_dir / f"{name}.jsonl" for name in SPLIT_NAMES]
    targets.append(report_path)
    existing = [path for path in targets if path.exists()]
    if existing and not force:
        joined = ", ".join(path.as_posix() for path in existing)
        raise FileExistsError(f"目标文件已存在；使用 --force 明确覆盖: {joined}")

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    for split_name in SPLIT_NAMES:
        (output_dir / f"{split_name}.jsonl").write_text(
            _render_jsonl(result.splits[split_name]), encoding="utf-8"
        )
    report_path.write_text(
        f"{json.dumps(result.report, ensure_ascii=False, indent=2, sort_keys=True)}\n",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建派蒙 SFT 数据并检查泄漏")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/data_build_report.json")
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="仅输出统计，不写数据和报告"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = BuildConfig(
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
    )
    records = load_directory(args.input_dir, limit=args.limit)
    result = build_dataset(records, config=config)
    if result.report["accepted_record_count"] == 0:
        raise ValueError("没有通过校验的派蒙样本")

    rendered_report = json.dumps(
        result.report, ensure_ascii=False, indent=2, sort_keys=True
    )
    if args.dry_run:
        print(rendered_report)
        return 0

    input_path = args.input_dir.resolve()
    for target in (args.output_dir.resolve(), args.report.resolve()):
        if target == input_path or input_path in target.parents:
            raise ValueError("派生产物不能写入输入目录")
    write_result(
        result,
        output_dir=args.output_dir,
        report_path=args.report,
        force=args.force,
    )
    print(f"已构建 {result.report['accepted_record_count']} 条样本")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
