"""将 ms-swift 推理结果转换为可追溯的 before/after 评估记录。"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import normalize_text
from paimon_sft.eval_results import file_sha256, load_json, load_jsonl

JsonObject = dict[str, Any]
EMPTY_THINK_PREFIX = re.compile(r"^\s*<think>\s*</think>\s*", re.DOTALL)


def _extract_prompt(row: Mapping[str, Any], *, row_number: int) -> str:
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError(f"原始推理结果第 {row_number} 条缺少 messages")
    for message in messages:
        if (
            isinstance(message, dict)
            and message.get("role") == "user"
            and isinstance(message.get("content"), str)
        ):
            return str(message["content"])
    raise ValueError(f"原始推理结果第 {row_number} 条缺少 user prompt")


def format_swift_results(
    *,
    raw_records: Sequence[Mapping[str, Any]],
    eval_records: Sequence[Mapping[str, Any]],
    generation_config: Mapping[str, Any],
    generation_config_sha256: str,
    condition: str,
    run_id: str,
    adapter_id: str | None = None,
) -> list[JsonObject]:
    """按唯一题目文本回连固定评估集，并补齐可追溯字段。"""

    if condition not in {"before", "after"}:
        raise ValueError("condition 必须是 before 或 after")
    if condition == "before" and adapter_id is not None:
        raise ValueError("before 不得设置 adapter_id")
    if condition == "after" and not adapter_id:
        raise ValueError("after 必须设置 adapter_id")

    eval_by_prompt: dict[str, Mapping[str, Any]] = {}
    for question in eval_records:
        prompt = question.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("固定评估集存在空 prompt")
        normalized = normalize_text(prompt)
        if normalized in eval_by_prompt:
            raise ValueError(f"固定评估集存在重复 prompt: {prompt}")
        eval_by_prompt[normalized] = question

    output: list[JsonObject] = []
    seen_question_ids: set[str] = set()
    for row_number, raw in enumerate(raw_records, start=1):
        prompt = _extract_prompt(raw, row_number=row_number)
        question = eval_by_prompt.get(normalize_text(prompt))
        if question is None:
            raise ValueError(f"原始推理结果第 {row_number} 条不属于固定评估集")
        question_id = str(question["question_id"])
        if question_id in seen_question_ids:
            raise ValueError(f"原始推理结果存在重复题目: {question_id}")
        seen_question_ids.add(question_id)

        response = raw.get("response")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"原始推理结果第 {row_number} 条缺少 response")
        # 关闭 thinking 时模板仍可能写出空标签；仅删除标准空前缀，不改正文。
        cleaned_response = EMPTY_THINK_PREFIX.sub("", response, count=1).strip()
        if not cleaned_response:
            raise ValueError(f"原始推理结果第 {row_number} 条清理后 response 为空")

        output.append(
            {
                "question_id": question_id,
                "condition": condition,
                "run_id": run_id,
                "model_id": generation_config["model_id"],
                "model_revision": generation_config["model_revision"],
                "adapter_id": adapter_id,
                "prompt": str(question["prompt"]),
                "response": cleaned_response,
                "generation_config_sha256": generation_config_sha256,
                "source_id": question["source_id"],
                "source_url": question["source_url"],
                "source_version": question["source_version"],
                "inference_metadata": {
                    "engine": "ms-swift",
                    "raw_dataset": raw.get("dataset"),
                    "empty_think_prefix_removed": cleaned_response != response.strip(),
                },
            }
        )
    return sorted(output, key=lambda row: str(row["question_id"]))


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-input", type=Path, required=True)
    parser.add_argument("--eval-set", type=Path, required=True)
    parser.add_argument("--generation-config", type=Path, required=True)
    parser.add_argument("--condition", choices=("before", "after"), required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--adapter-id")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rows = format_swift_results(
        raw_records=load_jsonl(args.raw_input),
        eval_records=load_jsonl(args.eval_set),
        generation_config=load_json(args.generation_config),
        generation_config_sha256=file_sha256(args.generation_config),
        condition=args.condition,
        run_id=args.run_id,
        adapter_id=args.adapter_id,
    )
    if not args.dry_run:
        _write_jsonl(args.output, rows)
    print(
        json.dumps(
            {
                "passed": True,
                "record_count": len(rows),
                "condition": args.condition,
                "business_outputs_written": not args.dry_run,
                "output": str(args.output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
