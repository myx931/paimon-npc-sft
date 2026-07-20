"""合并桥接生成批次，并隔离跨批次精确重复项。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.inspection import JsonObject


def merge_unique_generations(
    batches: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[list[JsonObject], list[JsonObject]]:
    """按输入优先级保留首条；task、instruction、response 任一重复都隔离后续项。"""

    kept: list[JsonObject] = []
    rejected: list[JsonObject] = []
    seen_tasks: set[str] = set()
    seen_instructions: set[str] = set()
    seen_responses: set[str] = set()
    for batch_index, batch in enumerate(batches):
        for row in batch:
            task_id = str(row.get("task_id", ""))
            instruction = str(row.get("instruction", "")).strip()
            response = str(row.get("response", "")).strip()
            reasons: list[str] = []
            if task_id in seen_tasks:
                reasons.append("duplicate_task_id")
            if instruction in seen_instructions:
                reasons.append("duplicate_instruction")
            if response in seen_responses:
                reasons.append("duplicate_response")
            if reasons:
                rejected.append(
                    {
                        "task_id": task_id,
                        "batch_index": batch_index,
                        "reasons": reasons,
                        "record": dict(row),
                    }
                )
                continue
            kept.append(dict(row))
            seen_tasks.add(task_id)
            seen_instructions.add(instruction)
            seen_responses.add(response)
    return kept, rejected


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
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quarantine", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    batches = [_load_jsonl(path) for path in args.input]
    kept, rejected = merge_unique_generations(batches)
    report: JsonObject = {
        "schema_version": "1.0",
        "input_paths": [path.as_posix() for path in args.input],
        "input_count": sum(len(batch) for batch in batches),
        "kept_count": len(kept),
        "quarantined_count": len(rejected),
        "business_outputs_written": not args.dry_run,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    targets = (args.output, args.quarantine, args.report)
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    _write_jsonl(args.output, kept)
    _write_jsonl(args.quarantine, rejected)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
