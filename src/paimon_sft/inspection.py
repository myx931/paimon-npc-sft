"""原始对话数据的只读可行性检查。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".csv", ".json", ".jsonl"})
SPEAKER_FIELDS: tuple[str, ...] = ("speaker", "role", "npcName")
TEXT_FIELDS: tuple[str, ...] = ("text", "content", "transcription")
CONTEXT_FIELDS: tuple[str, ...] = ("previous_text", "context", "history")
SOURCE_FIELDS: tuple[str, ...] = (
    "source_id",
    "source_url",
    "source_license",
    "source_version",
)
TARGET_SPEAKERS: frozenset[str] = frozenset({"派蒙", "paimon"})

JsonObject = dict[str, Any]


@dataclass(frozen=True, slots=True)
class LoadedRecord:
    """带来源文件定位的原始记录。"""

    file: str
    row: int
    data: JsonObject


def _require_object(value: Any, *, path: Path, row: int) -> JsonObject:
    if not isinstance(value, dict):
        raise ValueError(f"{path}:{row} 记录必须是 JSON object")
    return {str(key): item for key, item in value.items()}


def _records_from_json(payload: Any, *, path: Path) -> list[JsonObject]:
    if isinstance(payload, list):
        return [
            _require_object(value, path=path, row=index)
            for index, value in enumerate(payload, start=1)
        ]
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        return [
            _require_object(value, path=path, row=index)
            for index, value in enumerate(payload["records"], start=1)
        ]
    return [_require_object(payload, path=path, row=1)]


def load_file(path: Path) -> list[LoadedRecord]:
    """读取一个 JSON、JSONL 或 CSV 文件，不修改源文件。"""

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"不支持的文件格式: {path}")

    if suffix == ".json":
        with path.open("r", encoding="utf-8") as stream:
            rows = _records_from_json(json.load(stream), path=path)
    elif suffix == ".jsonl":
        rows = []
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                rows.append(
                    _require_object(json.loads(line), path=path, row=line_number)
                )
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = [dict(row) for row in csv.DictReader(stream)]

    return [
        LoadedRecord(file=path.as_posix(), row=index, data=row)
        for index, row in enumerate(rows, start=1)
    ]


def discover_files(input_dir: Path) -> list[Path]:
    """稳定排序地发现支持的数据文件。"""

    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_directory(input_dir: Path, *, limit: int | None = None) -> list[LoadedRecord]:
    """读取目录内记录；limit 是跨文件的总记录上限。"""

    if limit is not None and limit <= 0:
        raise ValueError("limit 必须大于 0")

    records: list[LoadedRecord] = []
    for path in discover_files(input_dir):
        remaining = None if limit is None else limit - len(records)
        if remaining is not None and remaining <= 0:
            break
        records.extend(load_file(path)[:remaining])
    return records


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (Sequence, Mapping)):
        return len(value) == 0
    return False


def _first_value(record: Mapping[str, Any], fields: Iterable[str]) -> Any:
    for field in fields:
        if field in record and not _is_missing(record[field]):
            return record[field]
    return None


def _speaker(record: Mapping[str, Any]) -> str | None:
    value = _first_value(record, SPEAKER_FIELDS)
    return str(value).strip() if value is not None else None


def _text(record: Mapping[str, Any]) -> str | None:
    value = _first_value(record, TEXT_FIELDS)
    return str(value).strip() if value is not None else None


def _is_target_speaker(value: str | None) -> bool:
    return value is not None and value.casefold() in TARGET_SPEAKERS


def _safe_rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _length_summary(texts: Sequence[str]) -> dict[str, float | int | None]:
    lengths = [len(text) for text in texts]
    if not lengths:
        return {"min": None, "max": None, "mean": None, "median": None}
    return {
        "min": min(lengths),
        "max": max(lengths),
        "mean": round(statistics.fmean(lengths), 3),
        "median": statistics.median(lengths),
    }


def profile_records(
    records: Sequence[LoadedRecord], *, seed: int = 42, sample_size: int = 20
) -> JsonObject:
    """生成确定性的可行性统计，不写入任何文件。"""

    if sample_size <= 0:
        raise ValueError("sample_size 必须大于 0")

    all_fields = sorted({field for record in records for field in record.data})
    null_rates = {
        field: _safe_rate(
            sum(_is_missing(record.data.get(field)) for record in records),
            len(records),
        )
        for field in all_fields
    }
    speaker_counts = Counter(
        speaker if speaker is not None else "<missing>"
        for speaker in (_speaker(record.data) for record in records)
    )
    target_records = [
        record for record in records if _is_target_speaker(_speaker(record.data))
    ]
    target_texts = [
        text
        for record in target_records
        if (text := _text(record.data)) is not None
    ]
    unique_target_texts = len(set(target_texts))
    context_missing = sum(
        _first_value(record.data, CONTEXT_FIELDS) is None for record in target_records
    )
    traceable_records = sum(
        all(not _is_missing(record.data.get(field)) for field in SOURCE_FIELDS)
        for record in records
    )

    rng = random.Random(seed)
    sampled = rng.sample(target_records, min(sample_size, len(target_records)))
    samples = [
        {"file": record.file, "row": record.row, "record": record.data}
        for record in sampled
    ]

    return {
        "schema_version": "1.0",
        "record_count": len(records),
        "field_names": all_fields,
        "null_rate": null_rates,
        "speaker_distribution": dict(sorted(speaker_counts.items())),
        "target_speaker": {
            "aliases": sorted(TARGET_SPEAKERS),
            "record_count": len(target_records),
            "text_count": len(target_texts),
            "text_length": _length_summary(target_texts),
            "exact_duplicate_rate": _safe_rate(
                len(target_texts) - unique_target_texts, len(target_texts)
            ),
            "context_missing_rate": _safe_rate(context_missing, len(target_records)),
            "samples": samples,
        },
        "source_traceability": {
            "required_fields": list(SOURCE_FIELDS),
            "complete_record_rate": _safe_rate(traceable_records, len(records)),
        },
        "parameters": {"seed": seed, "sample_size": sample_size},
    }


def inspect_directory(
    input_dir: Path, *, limit: int | None = None, seed: int = 42
) -> JsonObject:
    """发现、读取并分析目录内的数据文件。"""

    paths = discover_files(input_dir)
    records = load_directory(input_dir, limit=limit)
    profile = profile_records(records, seed=seed)
    profile["input"] = {
        "directory": input_dir.as_posix(),
        "files": [path.as_posix() for path in paths],
        "limit": limit,
    }
    return profile


def build_parser() -> argparse.ArgumentParser:
    """创建 CLI 参数解析器。"""

    parser = argparse.ArgumentParser(description="只读检查原始对话数据")
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/raw_data_profile.json")
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅在标准输出展示报告，不写入文件",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """运行检查命令。"""

    args = build_parser().parse_args(argv)
    profile = inspect_directory(args.input_dir, limit=args.limit, seed=args.seed)
    rendered = json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True)

    if args.dry_run:
        print(rendered)
        return 0

    # 报告不能写回输入目录，避免意外污染 data/raw。
    input_path = args.input_dir.resolve()
    output_path = args.output.resolve()
    if output_path == input_path or input_path in output_path.parents:
        raise ValueError("输出路径不能位于输入目录内")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{rendered}\n", encoding="utf-8")
    print(f"已写入检查报告: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
