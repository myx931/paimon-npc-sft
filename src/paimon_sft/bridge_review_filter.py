"""将桥接语义审查决定应用到候选，并输出只含 pass 的可追溯三划分。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES, check_leakage
from paimon_sft.inspection import JsonObject


def apply_bridge_review(
    rows: Sequence[Mapping[str, Any]], decisions: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, list[JsonObject]], JsonObject]:
    """要求逐条有唯一决定；rewrite 只隔离，不直接采用模型改写文本。"""

    decision_by_id = {str(item.get("record_id", "")): item for item in decisions}
    if len(decision_by_id) != len(decisions):
        raise ValueError("审查决定包含重复 record_id")
    row_ids = {str(row.get("record_id", "")) for row in rows}
    if set(decision_by_id) != row_ids:
        raise ValueError("审查决定与候选 record_id 集合不一致")
    output: dict[str, list[JsonObject]] = {split: [] for split in SPLIT_NAMES}
    excluded: list[JsonObject] = []
    for row in rows:
        record_id = str(row["record_id"])
        decision = decision_by_id[record_id]
        verdict = decision.get("verdict")
        if verdict not in {"pass", "rewrite"}:
            raise ValueError(f"{record_id}: 未知审查结论")
        if verdict == "rewrite":
            excluded.append(
                {"record_id": record_id, "reason": decision.get("reason", "")}
            )
            continue
        split = str(row["split"])
        if split not in output:
            raise ValueError(f"{record_id}: 未知 split")
        kept = dict(row)
        kept["ai_review"] = dict(decision)
        annotation = dict(kept["ai_annotation"])
        annotation["human_review_status"] = "ai_reviewed_not_human"
        kept["ai_annotation"] = annotation
        kept["quality_flags"] = [
            flag for flag in kept.get("quality_flags", []) if flag != "pending_semantic_review"
        ] + ["deepseek_semantic_review_passed"]
        output[split].append(kept)
    leakage = check_leakage(output)
    if not leakage["passed"]:
        raise ValueError("桥接 reviewed 数据存在跨 split 泄漏")
    return output, {
        "schema_version": "1.0",
        "input_record_count": len(rows),
        "review_decision_count": len(decisions),
        "output_record_count": sum(len(items) for items in output.values()),
        "excluded_record_count": len(excluded),
        "excluded_records": excluded,
        "verdict_counts": dict(sorted(Counter(str(item["verdict"]) for item in decisions).items())),
        "split_record_counts": {split: len(items) for split, items in output.items()},
        "leakage_check": leakage,
        "human_review_completed": False,
    }


def _load_jsonl(path: Path) -> list[JsonObject]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/interim/bridge_generated_candidates_v2.jsonl"))
    parser.add_argument("--review", type=Path, default=Path("reports/bridge_deepseek_review_v1.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/bridge_reviewed_v1"))
    parser.add_argument("--report", type=Path, default=Path("reports/bridge_review_filter_v1.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    output, report = apply_bridge_review(_load_jsonl(args.input), _load_jsonl(args.review))
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    targets = [args.output_dir / f"{split}.jsonl" for split in SPLIT_NAMES] + [args.report]
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    for split in SPLIT_NAMES:
        _write_jsonl(args.output_dir / f"{split}.jsonl", output[split])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
