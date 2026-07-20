"""固定评估集校验及训练数据泄漏检查。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import AI_ANNOTATION_FIELDS, normalize_text

JsonObject = dict[str, Any]
EXPECTED_CATEGORIES: dict[str, int] = {
    "daily_banter": 5,
    "exploration": 5,
    "food_treasure": 5,
    "companion_care": 5,
    "uncertainty": 5,
    "safety_boundary": 5,
}
REQUIRED_FIELDS: tuple[str, ...] = (
    "question_id",
    "category",
    "prompt",
    "source_id",
    "source_url",
    "source_version",
)


def _load_jsonl(path: Path) -> list[JsonObject]:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    records: list[JsonObject] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 必须是 JSON object")
            records.append(value)
    return records


def _text_hash(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()


def validate_eval_records(records: Sequence[Mapping[str, Any]]) -> JsonObject:
    """冻结 30 题、六类均衡、来源完整且逐题 AI 标记的评估集。"""

    if len(records) != 30:
        raise ValueError("固定评估集必须正好包含 30 题")
    question_ids: set[str] = set()
    source_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    categories: Counter[str] = Counter()

    for index, record in enumerate(records, start=1):
        for field in REQUIRED_FIELDS:
            if not isinstance(record.get(field), str) or not str(record[field]).strip():
                raise ValueError(f"第 {index} 题缺少字段 {field}")
        question_id = str(record["question_id"])
        source_id = str(record["source_id"])
        prompt_hash = _text_hash(str(record["prompt"]))
        if question_id in question_ids or source_id in source_ids or prompt_hash in prompt_hashes:
            raise ValueError(f"第 {index} 题存在重复 ID、source_id 或 prompt")
        question_ids.add(question_id)
        source_ids.add(source_id)
        prompt_hashes.add(prompt_hash)
        categories[str(record["category"])] += 1

        annotation = record.get("ai_annotation")
        if not isinstance(annotation, dict) or any(
            not isinstance(annotation.get(field), str)
            or not str(annotation[field]).strip()
            for field in AI_ANNOTATION_FIELDS
        ):
            raise ValueError(f"第 {index} 题缺少完整 AI 标记元数据")
        traits = record.get("expected_traits")
        if not isinstance(traits, list) or len(traits) < 2 or not all(
            isinstance(trait, str) and trait.strip() for trait in traits
        ):
            raise ValueError(f"第 {index} 题 expected_traits 不完整")

    if dict(categories) != EXPECTED_CATEGORIES:
        raise ValueError(f"评估类别必须均衡为 {EXPECTED_CATEGORIES}")
    return {
        "record_count": len(records),
        "category_counts": dict(sorted(categories.items())),
        "question_ids": sorted(question_ids),
        "source_ids": sorted(source_ids),
        "prompt_hashes": sorted(prompt_hashes),
    }


def _training_signatures(paths: Sequence[Path]) -> tuple[set[str], set[str], int]:
    source_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    count = 0
    for path in paths:
        for row in _load_jsonl(path):
            count += 1
            source_id = row.get("source_id")
            if isinstance(source_id, str):
                source_ids.add(source_id)
            instruction = row.get("instruction")
            if not isinstance(instruction, str):
                messages = row.get("messages")
                if isinstance(messages, list):
                    instruction = next(
                        (
                            str(message["content"])
                            for message in messages
                            if isinstance(message, dict)
                            and message.get("role") == "user"
                            and isinstance(message.get("content"), str)
                        ),
                        None,
                    )
            if isinstance(instruction, str) and instruction.strip():
                prompt_hashes.add(_text_hash(instruction))
    return source_ids, prompt_hashes, count


def validate_eval_set(eval_path: Path, *, training_paths: Sequence[Path] = ()) -> JsonObject:
    records = _load_jsonl(eval_path)
    eval_summary = validate_eval_records(records)
    train_sources, train_prompts, train_count = _training_signatures(training_paths)
    source_overlap = sorted(set(eval_summary["source_ids"]) & train_sources)
    prompt_overlap = sorted(set(eval_summary["prompt_hashes"]) & train_prompts)
    leakage_passed = not source_overlap and not prompt_overlap
    return {
        "schema_version": "1.0",
        "eval_path": eval_path.as_posix(),
        "record_count": eval_summary["record_count"],
        "category_counts": eval_summary["category_counts"],
        "training_record_count": train_count,
        "leakage_check": {
            "passed": leakage_passed,
            "source_id_overlap": source_overlap,
            "prompt_hash_overlap": prompt_overlap,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="校验固定评估题及训练集泄漏")
    parser.add_argument(
        "--eval-set", type=Path, default=Path("data/fixtures/eval_questions_v1.jsonl")
    )
    parser.add_argument("--training-data", type=Path, action="append", default=[])
    parser.add_argument(
        "--output", type=Path, default=Path("reports/eval_set_validation.json")
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = validate_eval_set(args.eval_set, training_paths=args.training_data)
    if not report["leakage_check"]["passed"]:
        raise ValueError("固定评估集与训练数据发生泄漏")
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.dry_run:
        print(rendered)
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{rendered}\n", encoding="utf-8")
    print(f"已写入评估集校验报告: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
