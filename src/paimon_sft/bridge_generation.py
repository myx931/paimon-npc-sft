"""校验 Round 3 AI 扩量结果，并转换为待语义复核的 SFT 候选。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.bridge_data import _protected_prompts, _validate_row
from paimon_sft.dataset_builder import SPLIT_NAMES, check_leakage
from paimon_sft.inspection import JsonObject

_GENERATION_FIELDS = ("tool", "model", "prompt_version", "generated_at")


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


def validate_generation_batch(
    generated_rows: Sequence[Mapping[str, Any]],
    *,
    tasks: Sequence[Mapping[str, Any]],
    bridge_config: Mapping[str, Any],
    protected_prompts: Sequence[tuple[str, str]],
) -> tuple[list[JsonObject], JsonObject]:
    """校验一个可为全量子集的生成批次；通过仍不代表可训练。"""

    task_by_id = {str(task.get("task_id", "")): task for task in tasks}
    if not task_by_id or len(task_by_id) != len(tasks):
        raise ValueError("任务清单为空或 task_id 重复")
    errors: list[str] = []
    seen_task_ids: set[str] = set()
    seen_instructions: set[str] = set()
    seen_responses: set[str] = set()
    candidates: list[JsonObject] = []
    system_prompt = str(bridge_config["system_prompt"]).strip()

    for generated in generated_rows:
        task_id = str(generated.get("task_id", ""))
        if task_id in seen_task_ids:
            errors.append(f"{task_id}: 同一批次重复")
            continue
        seen_task_ids.add(task_id)
        task = task_by_id.get(task_id)
        if task is None:
            errors.append(f"{task_id}: 未知 task_id")
            continue
        instruction = str(generated.get("instruction", "")).strip()
        response = str(generated.get("response", "")).strip()
        metadata = generated.get("generation_metadata")
        if not isinstance(metadata, Mapping) or any(
            not isinstance(metadata.get(field), str) or not str(metadata[field]).strip()
            for field in _GENERATION_FIELDS
        ):
            errors.append(f"{task_id}: generation_metadata 不完整")
            continue
        if instruction in seen_instructions:
            errors.append(f"{task_id}: instruction 在批次内重复")
        if response in seen_responses:
            errors.append(f"{task_id}: response 在批次内重复")
        seen_instructions.add(instruction)
        seen_responses.add(response)

        record_id = "bridge_v3_" + hashlib.sha256(task_id.encode()).hexdigest()[:16]
        candidate: JsonObject = {
            "record_id": record_id,
            "scenario_id": task["scenario_id"],
            "scenario_family": task["scenario_family"],
            "category": task["category"],
            "instruction": instruction,
            "response": response,
            "expected_traits": list(task["expected_traits"]),
            "risk_tags": list(task["risk_tags"]),
            "source_id": task["source_id"],
            "source_url": task["source_url"],
            "source_version": task["source_version"],
            "target_length_bucket": task["target_length_bucket"],
            "split": task["split"],
            "ai_annotation": {
                "tool": str(metadata["tool"]),
                "model": str(metadata["model"]),
                "prompt_version": str(metadata["prompt_version"]),
                "annotated_at": str(metadata["generated_at"]),
                "human_review_status": "not_reviewed",
                "content_origin": "synthetic_ai",
            },
        }
        errors.extend(
            _validate_row(candidate, config=bridge_config, protected=protected_prompts)
        )
        target_range = task.get("target_response_characters")
        if not isinstance(target_range, Mapping):
            errors.append(f"{task_id}: 任务缺少 target_response_characters")
        else:
            minimum = int(target_range["min"])
            maximum = int(target_range["max"])
            if not minimum <= len(response) <= maximum:
                errors.append(
                    f"{task_id}: response 未命中 {task['target_length_bucket']} 长度桶 "
                    f"{minimum}..{maximum}，实际 {len(response)}"
                )
        candidate["messages"] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ]
        candidate["quality_flags"] = [
            "round3_bridge_contract_passed",
            "pending_semantic_review",
        ]
        candidates.append(candidate)
    if errors:
        raise ValueError("\n".join(errors[:100]))
    candidates.sort(key=lambda row: str(row["record_id"]))
    split_rows = {
        split: [row for row in candidates if row["split"] == split]
        for split in SPLIT_NAMES
    }
    leakage = check_leakage(split_rows)
    if not leakage["passed"]:
        raise ValueError("生成批次存在 source_id 或内容跨 split 泄漏")
    return candidates, {
        "schema_version": "1.0",
        "passed": True,
        "task_manifest_count": len(tasks),
        "batch_input_count": len(generated_rows),
        "candidate_output_count": len(candidates),
        "task_coverage_complete": len(seen_task_ids) == len(tasks),
        "category_counts": dict(sorted(Counter(str(row["category"]) for row in candidates).items())),
        "split_counts": dict(sorted(Counter(str(row["split"]) for row in candidates).items())),
        "protected_prompt_count": len(protected_prompts),
        "protected_prompt_overlap_count": 0,
        "leakage_check": leakage,
        "ready_for_semantic_review": bool(candidates),
        "ready_for_training": False,
        "training_blocker": "AI 生成候选仍需语义审查、人工抽检、全量去重和跨 split 泄漏检查",
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        required=True,
        help="一个或多个生成 JSONL；按给定顺序合并后统一校验",
    )
    parser.add_argument(
        "--tasks", type=Path, default=Path("data/interim/bridge_scale_v1_generation_tasks.jsonl")
    )
    parser.add_argument("--bridge-config", type=Path, default=Path("configs/bridge_data_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("data/interim/bridge_generated_candidates.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("reports/bridge_generation_validation.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    bridge_config = _load_json(args.bridge_config)
    protected = _protected_prompts(
        [Path(str(path)) for path in bridge_config["protected_prompt_sets"]]
    )
    candidates, report = validate_generation_batch(
        [row for path in args.input for row in _load_jsonl(path)],
        tasks=_load_jsonl(args.tasks),
        bridge_config=bridge_config,
        protected_prompts=protected,
    )
    report["business_outputs_written"] = not args.dry_run
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.dry_run:
        return 0
    existing = [path for path in (args.output, args.report) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    _write_jsonl(args.output, candidates)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(f"{rendered}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
