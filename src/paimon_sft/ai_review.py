"""将本轮 AI 语义审查决定写入独立审计产物。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.inspection import JsonObject

REVIEWER_FIELDS: tuple[str, ...] = (
    "tool",
    "model",
    "prompt_version",
    "reviewed_at",
    "human_review_status",
)


def _load_jsonl(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 必须是 JSON object")
            rows.append({str(key): item for key, item in value.items()})
    return rows


def apply_ai_review(
    rows: Sequence[JsonObject], config: Mapping[str, Any]
) -> tuple[list[JsonObject], JsonObject]:
    """应用当前模型完成的逐条审查决定，不改写原始训练记录。"""

    reviewer = config.get("reviewer")
    default = config.get("default_decision")
    flagged = config.get("flagged_records")
    if not isinstance(reviewer, dict) or any(
        not isinstance(reviewer.get(field), str) or not str(reviewer[field]).strip()
        for field in REVIEWER_FIELDS
    ):
        raise ValueError("AI reviewer 元数据不完整")
    if not isinstance(default, dict) or not isinstance(flagged, dict):
        raise ValueError("AI 审查决定配置不完整")
    prompt_text = config.get("prompt_text")
    prompt_hash = config.get("prompt_sha256")
    if not isinstance(prompt_text, str) or hashlib.sha256(prompt_text.encode("utf-8")).hexdigest() != prompt_hash:
        raise ValueError("AI 审查提示词或哈希无效")
    record_ids = {str(row.get("record_id")) for row in rows}
    unknown = sorted(set(flagged) - record_ids)
    if unknown:
        raise ValueError(f"AI 审查配置包含未知 record_id: {unknown}")

    reviewed: list[JsonObject] = []
    reasons: Counter[str] = Counter()
    verdicts: Counter[str] = Counter()
    for row in rows:
        record_id = str(row["record_id"])
        decision = flagged.get(record_id, default)
        if not isinstance(decision, dict):
            raise ValueError(f"{record_id} 的审查决定必须是对象")
        verdict = str(decision.get("verdict", ""))
        reason = str(decision.get("reason", ""))
        if verdict not in {"pass", "flag"} or not reason:
            raise ValueError(f"{record_id} 的审查决定无效")
        output = dict(row)
        output["ai_review"] = {
            **reviewer,
            "verdict": verdict,
            "keep": decision.get("keep") is True,
            "reason": reason,
            "notes": str(decision.get("notes", "")),
        }
        reviewed.append(output)
        verdicts[verdict] += 1
        reasons[reason] += 1

    total = len(reviewed)
    report: JsonObject = {
        "schema_version": "1.0",
        "reviewer": dict(reviewer),
        "criteria": config.get("criteria"),
        "prompt_text": prompt_text,
        "prompt_sha256": prompt_hash,
        "reviewed_record_count": total,
        "verdict_counts": dict(sorted(verdicts.items())),
        "reason_counts": dict(sorted(reasons.items())),
        "pass_rate": verdicts["pass"] / total if total else 0.0,
        "flagged_record_ids": sorted(
            str(row["record_id"])
            for row in reviewed
            if row["ai_review"]["verdict"] == "flag"
        ),
        "training_data_modified": False,
        "raw_decisions_preserved": True,
    }
    return reviewed, report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("reports/genshin_data_review_sample.jsonl"))
    parser.add_argument("--config", type=Path, default=Path("configs/ai_review_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/genshin_data_ai_review.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("reports/genshin_data_ai_review_summary.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    rows = _load_jsonl(args.input)
    with args.config.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ValueError("AI 审查配置必须是 JSON object")
    reviewed, report = apply_ai_review(rows, config)
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    existing = [path for path in (args.output, args.report) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in reviewed),
        encoding="utf-8",
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
