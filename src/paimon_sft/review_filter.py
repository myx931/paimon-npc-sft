"""根据独立 AI 审查结果生成可回滚的 reviewed 数据集。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES, check_leakage
from paimon_sft.inspection import JsonObject


def _load_jsonl(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 必须是 JSON object")
            rows.append({str(key): item for key, item in value.items()})
    return rows


def filter_reviewed_dataset(
    splits: Mapping[str, Sequence[JsonObject]],
    review_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[JsonObject]], JsonObject]:
    """仅排除明确标为 keep=false 的记录，并重新检查泄漏。"""

    excluded = {
        str(row["record_id"]): dict(row["ai_review"])
        for row in review_rows
        if isinstance(row.get("ai_review"), dict)
        and row["ai_review"].get("keep") is False
    }
    available = {
        str(row["record_id"]) for rows in splits.values() for row in rows
    }
    missing = sorted(set(excluded) - available)
    if missing:
        raise ValueError(f"AI 排除记录不在输入数据中: {missing}")
    output = {
        split: [dict(row) for row in rows if str(row["record_id"]) not in excluded]
        for split, rows in splits.items()
    }
    leakage = check_leakage(output)
    if not leakage["passed"]:
        raise ValueError("reviewed 数据泄漏检查失败")
    report: JsonObject = {
        "schema_version": "1.0",
        "input_record_count": sum(len(rows) for rows in splits.values()),
        "output_record_count": sum(len(rows) for rows in output.values()),
        "removed_record_count": len(excluded),
        "removed_record_ids": sorted(excluded),
        "removed_reasons": {
            record_id: review.get("reason") for record_id, review in sorted(excluded.items())
        },
        "split_record_counts": {split: len(rows) for split, rows in output.items()},
        "leakage_check": leakage,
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
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/genshin_data_full"))
    parser.add_argument("--ai-review", type=Path, default=Path("reports/genshin_data_ai_review.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/genshin_data_reviewed"))
    parser.add_argument("--report", type=Path, default=Path("reports/genshin_data_review_filter.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    splits = {
        split: _load_jsonl(args.input_dir / f"{split}.jsonl") for split in SPLIT_NAMES
    }
    review_rows = _load_jsonl(args.ai_review)
    output, report = filter_reviewed_dataset(splits, review_rows)
    report["ai_review_source"] = args.ai_review.as_posix()
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    targets = [args.output_dir / f"{split}.jsonl" for split in SPLIT_NAMES]
    targets.append(args.report)
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    for split in SPLIT_NAMES:
        _write_jsonl(args.output_dir / f"{split}.jsonl", output[split])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
