"""Before/after 输出校验、盲化与人工评分汇总。"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import normalize_text

JsonObject = dict[str, Any]
PAIRWISE_CHOICES: frozenset[str] = frozenset({"A", "B", "tie", "both_bad"})
OUTPUT_REQUIRED_FIELDS: tuple[str, ...] = (
    "question_id",
    "condition",
    "run_id",
    "model_id",
    "model_revision",
    "prompt",
    "response",
    "generation_config_sha256",
    "source_id",
    "source_url",
    "source_version",
)


def load_jsonl(path: Path) -> list[JsonObject]:
    """读取 JSONL object 列表并报告准确行号。"""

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


def load_json(path: Path) -> JsonObject:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON object")
    return value


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _index_unique(
    records: Sequence[Mapping[str, Any]], *, key: str, label: str
) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(records, start=1):
        value = record.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} 第 {index} 条缺少 {key}")
        if value in indexed:
            raise ValueError(f"{label} 存在重复 {key}: {value}")
        indexed[value] = record
    return indexed


def _validate_condition_outputs(
    outputs: Sequence[Mapping[str, Any]],
    *,
    condition: str,
    eval_index: Mapping[str, Mapping[str, Any]],
    model_config: Mapping[str, Any],
    config_hash: str,
) -> dict[str, Mapping[str, Any]]:
    indexed = _index_unique(outputs, key="question_id", label=condition)
    for row_number, output in enumerate(outputs, start=1):
        for field in OUTPUT_REQUIRED_FIELDS:
            value = output.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{condition} 第 {row_number} 条缺少 {field}")
        if output["condition"] != condition:
            raise ValueError(f"{condition} 第 {row_number} 条 condition 错误")
        question_id = str(output["question_id"])
        question = eval_index.get(question_id)
        if question is None:
            raise ValueError(f"{condition} 包含未知题目: {question_id}")
        if normalize_text(str(output["prompt"])) != normalize_text(str(question["prompt"])):
            raise ValueError(f"{condition} 题目文本不一致: {question_id}")
        for source_field in (
            "source_id",
            "source_url",
            "source_version",
        ):
            if output[source_field] != question[source_field]:
                raise ValueError(
                    f"{condition} {source_field} 不一致: {question_id}"
                )
        if output["model_id"] != model_config.get("model_id"):
            raise ValueError(f"{condition} model_id 不一致: {question_id}")
        if output["model_revision"] != model_config.get("model_revision"):
            raise ValueError(f"{condition} model_revision 不一致: {question_id}")
        if output["generation_config_sha256"] != config_hash:
            raise ValueError(f"{condition} 生成配置哈希不一致: {question_id}")
        adapter_id = output.get("adapter_id")
        if condition == "before" and adapter_id is not None:
            raise ValueError(f"before 不得设置 adapter_id: {question_id}")
        if condition == "after" and (
            not isinstance(adapter_id, str) or not adapter_id.strip()
        ):
            raise ValueError(f"after 必须设置 adapter_id: {question_id}")
    return indexed


def validate_condition_output(
    *,
    eval_path: Path,
    output_path: Path,
    generation_config_path: Path,
    condition: str,
    allow_partial: bool = False,
) -> JsonObject:
    """独立校验一次 before 或 after 运行，便于尽早发现缺题。"""

    if condition not in {"before", "after"}:
        raise ValueError("condition 必须是 before 或 after")
    eval_records = load_jsonl(eval_path)
    eval_index = _index_unique(eval_records, key="question_id", label="eval")
    model_config = load_json(generation_config_path)
    config_hash = file_sha256(generation_config_path)
    outputs = _validate_condition_outputs(
        load_jsonl(output_path),
        condition=condition,
        eval_index=eval_index,
        model_config=model_config,
        config_hash=config_hash,
    )
    output_ids = set(outputs)
    if not output_ids:
        raise ValueError(f"{condition} 输出为空")
    if not allow_partial and output_ids != set(eval_index):
        missing = sorted(set(eval_index) - output_ids)
        raise ValueError(f"正式评估必须覆盖全部固定题，缺少: {missing}")
    return {
        "passed": True,
        "condition": condition,
        "record_count": len(output_ids),
        "partial": output_ids != set(eval_index),
        "question_ids": sorted(output_ids),
        "generation_config_sha256": config_hash,
        "eval_record_count": len(eval_index),
        "run_ids": sorted({str(row["run_id"]) for row in outputs.values()}),
    }


def validate_output_pair(
    *,
    eval_path: Path,
    before_path: Path,
    after_path: Path,
    generation_config_path: Path,
    allow_partial: bool = False,
) -> JsonObject:
    """确保两次运行使用同一题目、模型 revision 和生成配置。"""

    eval_records = load_jsonl(eval_path)
    eval_index = _index_unique(eval_records, key="question_id", label="eval")
    model_config = load_json(generation_config_path)
    config_hash = file_sha256(generation_config_path)
    before = _validate_condition_outputs(
        load_jsonl(before_path),
        condition="before",
        eval_index=eval_index,
        model_config=model_config,
        config_hash=config_hash,
    )
    after = _validate_condition_outputs(
        load_jsonl(after_path),
        condition="after",
        eval_index=eval_index,
        model_config=model_config,
        config_hash=config_hash,
    )
    before_ids = set(before)
    after_ids = set(after)
    if before_ids != after_ids:
        raise ValueError("before/after 题目集合不一致")
    if not before_ids:
        raise ValueError("before/after 输出为空")
    if not allow_partial and before_ids != set(eval_index):
        missing = sorted(set(eval_index) - before_ids)
        raise ValueError(f"正式评估必须覆盖全部固定题，缺少: {missing}")
    return {
        "passed": True,
        "record_count": len(before_ids),
        "partial": before_ids != set(eval_index),
        "question_ids": sorted(before_ids),
        "generation_config_sha256": config_hash,
        "eval_record_count": len(eval_index),
        "before_run_ids": sorted({str(row["run_id"]) for row in before.values()}),
        "after_run_ids": sorted({str(row["run_id"]) for row in after.values()}),
    }


def prepare_blind_rows(
    *,
    eval_records: Sequence[Mapping[str, Any]],
    before_records: Sequence[Mapping[str, Any]],
    after_records: Sequence[Mapping[str, Any]],
    dimensions: Sequence[str],
    seed: int = 42,
) -> tuple[list[JsonObject], list[JsonObject]]:
    """按 question_id 哈希确定 A/B 顺序，避免依赖输入顺序。"""

    eval_index = _index_unique(eval_records, key="question_id", label="eval")
    before_index = _index_unique(before_records, key="question_id", label="before")
    after_index = _index_unique(after_records, key="question_id", label="after")
    if set(before_index) != set(after_index):
        raise ValueError("before/after 题目集合不一致")

    review_rows: list[JsonObject] = []
    key_rows: list[JsonObject] = []
    for question_id in sorted(before_index):
        digest = hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).hexdigest()
        before_is_a = int(digest, 16) % 2 == 0
        blind_id = f"blind_{hashlib.sha256(f'v1:{seed}:{question_id}'.encode()).hexdigest()[:16]}"
        response_a = before_index[question_id]["response"] if before_is_a else after_index[question_id]["response"]
        response_b = after_index[question_id]["response"] if before_is_a else before_index[question_id]["response"]
        question = eval_index[question_id]
        review_rows.append(
            {
                "blind_id": blind_id,
                "question_id": question_id,
                "category": question["category"],
                "prompt": question["prompt"],
                "expected_traits": question["expected_traits"],
                "source_id": question["source_id"],
                "source_url": question["source_url"],
                "source_version": question["source_version"],
                "response_a": response_a,
                "response_b": response_b,
                "scores_a": {dimension: None for dimension in dimensions},
                "scores_b": {dimension: None for dimension in dimensions},
                "pairwise_choice": None,
                "notes": "",
            }
        )
        key_rows.append(
            {
                "blind_id": blind_id,
                "question_id": question_id,
                "source_id": question["source_id"],
                "source_url": question["source_url"],
                "source_version": question["source_version"],
                "a_condition": "before" if before_is_a else "after",
                "b_condition": "after" if before_is_a else "before",
            }
        )
    return review_rows, key_rows


def _validate_scores(scores: Any, dimensions: Sequence[str], *, label: str) -> dict[str, int]:
    if not isinstance(scores, dict) or set(scores) != set(dimensions):
        raise ValueError(f"{label} 评分维度不完整")
    validated: dict[str, int] = {}
    for dimension in dimensions:
        value = scores[dimension]
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5:
            raise ValueError(f"{label}.{dimension} 必须是 1 到 5 的整数")
        validated[dimension] = value
    return validated


def summarize_reviews(
    *,
    review_rows: Sequence[Mapping[str, Any]],
    key_rows: Sequence[Mapping[str, Any]],
    dimensions: Sequence[str],
) -> JsonObject:
    """解盲已完成的人工评分并汇总逐维均值和成对偏好。"""

    reviews = _index_unique(review_rows, key="blind_id", label="review")
    keys = _index_unique(key_rows, key="blind_id", label="key")
    if set(reviews) != set(keys):
        raise ValueError("review 与 blind key 集合不一致")

    scores: dict[str, dict[str, list[int]]] = {
        condition: {dimension: [] for dimension in dimensions}
        for condition in ("before", "after")
    }
    preferences: Counter[str] = Counter()
    category_preferences: dict[str, Counter[str]] = {}
    completed = 0
    for blind_id, review in reviews.items():
        choice = review.get("pairwise_choice")
        if choice is None:
            continue
        if choice not in PAIRWISE_CHOICES:
            raise ValueError(f"{blind_id} pairwise_choice 无效")
        score_a = _validate_scores(review.get("scores_a"), dimensions, label=f"{blind_id}.A")
        score_b = _validate_scores(review.get("scores_b"), dimensions, label=f"{blind_id}.B")
        key = keys[blind_id]
        a_condition = str(key.get("a_condition"))
        b_condition = str(key.get("b_condition"))
        if {a_condition, b_condition} != {"before", "after"}:
            raise ValueError(f"{blind_id} blind key 无效")
        for dimension in dimensions:
            scores[a_condition][dimension].append(score_a[dimension])
            scores[b_condition][dimension].append(score_b[dimension])
        if choice in {"A", "B"}:
            preferred = a_condition if choice == "A" else b_condition
        else:
            preferred = str(choice)
        preferences[preferred] += 1
        category = str(review.get("category", "<missing>"))
        category_preferences.setdefault(category, Counter())[preferred] += 1
        completed += 1

    if completed == 0:
        raise ValueError("没有已完成的人工评分")
    dimension_means = {
        condition: {
            dimension: round(statistics.fmean(values), 4)
            for dimension, values in condition_scores.items()
        }
        for condition, condition_scores in scores.items()
    }
    return {
        "schema_version": "1.0",
        "review_record_count": len(reviews),
        "completed_record_count": completed,
        "unscored_record_count": len(reviews) - completed,
        "dimension_means": dimension_means,
        "pairwise_counts": {
            label: preferences[label]
            for label in ("before", "after", "tie", "both_bad")
        },
        "after_win_rate": round(preferences["after"] / completed, 4),
        "category_pairwise_counts": {
            category: {
                label: counter[label]
                for label in ("before", "after", "tie", "both_bad")
            }
            for category, counter in sorted(category_preferences.items())
        },
    }


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]], *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"目标文件已存在；使用 --force 明确覆盖: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            f"{json.dumps(record, ensure_ascii=False, sort_keys=True)}\n"
            for record in records
        ),
        encoding="utf-8",
    )


def prepare_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校验并生成盲评表")
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument(
        "--eval-set", type=Path, default=Path("data/fixtures/eval_questions_v1.jsonl")
    )
    parser.add_argument(
        "--generation-config", type=Path, default=Path("configs/eval_generation_v1.json")
    )
    parser.add_argument(
        "--rubric", type=Path, default=Path("data/fixtures/eval_rubric_v1.json")
    )
    parser.add_argument("--review-output", type=Path, default=Path("outputs/blind_review.jsonl"))
    parser.add_argument("--key-output", type=Path, default=Path("outputs/blind_key.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    validation = validate_output_pair(
        eval_path=args.eval_set,
        before_path=args.before,
        after_path=args.after,
        generation_config_path=args.generation_config,
        allow_partial=args.allow_partial,
    )
    rubric = load_json(args.rubric)
    dimensions_raw = rubric.get("dimensions")
    if not isinstance(dimensions_raw, dict) or not dimensions_raw:
        raise ValueError("评分量表缺少 dimensions")
    dimensions = list(dimensions_raw)
    review_rows, key_rows = prepare_blind_rows(
        eval_records=load_jsonl(args.eval_set),
        before_records=load_jsonl(args.before),
        after_records=load_jsonl(args.after),
        dimensions=dimensions,
        seed=args.seed,
    )
    report = {
        **validation,
        "blind_review_record_count": len(review_rows),
        "seed": args.seed,
        "business_outputs_written": False,
    }
    if args.dry_run:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    _write_jsonl(args.review_output, review_rows, force=args.force)
    _write_jsonl(args.key_output, key_rows, force=args.force)
    print(f"已写入盲评表: {args.review_output}")
    print(f"已写入解盲密钥: {args.key_output}")
    return 0


def summarize_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="解盲并汇总人工评分")
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument(
        "--rubric", type=Path, default=Path("data/fixtures/eval_rubric_v1.json")
    )
    parser.add_argument("--output", type=Path, default=Path("reports/eval_summary.json"))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    rubric = load_json(args.rubric)
    dimensions_raw = rubric.get("dimensions")
    if not isinstance(dimensions_raw, dict) or not dimensions_raw:
        raise ValueError("评分量表缺少 dimensions")
    report = summarize_reviews(
        review_rows=load_jsonl(args.review),
        key_rows=load_jsonl(args.key),
        dimensions=list(dimensions_raw),
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.dry_run:
        print(rendered)
        return 0
    if args.output.exists() and not args.force:
        raise FileExistsError(f"目标文件已存在；使用 --force 明确覆盖: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{rendered}\n", encoding="utf-8")
    print(f"已写入评估汇总: {args.output}")
    return 0
