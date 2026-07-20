"""Before/after 输出、盲化与评分汇总测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paimon_sft.eval_results import (
    load_json,
    load_jsonl,
    prepare_blind_rows,
    prepare_main,
    summarize_reviews,
    validate_condition_output,
    validate_output_pair,
)

EVAL_PATH = Path("data/fixtures/eval_questions_v1.jsonl")
CONFIG_PATH = Path("configs/eval_generation_v1.json")
RUBRIC_PATH = Path("data/fixtures/eval_rubric_v1.json")
BEFORE_PATH = Path("data/fixtures/eval_outputs_before_sample.jsonl")
AFTER_PATH = Path("data/fixtures/eval_outputs_after_sample.jsonl")


def _dimensions() -> list[str]:
    dimensions = load_json(RUBRIC_PATH)["dimensions"]
    assert isinstance(dimensions, dict)
    return list(dimensions)


def test_output_pair_validates_fixed_conditions() -> None:
    report = validate_output_pair(
        eval_path=EVAL_PATH,
        before_path=BEFORE_PATH,
        after_path=AFTER_PATH,
        generation_config_path=CONFIG_PATH,
        allow_partial=True,
    )

    assert report["passed"] is True
    assert report["record_count"] == 3
    assert report["partial"] is True


def test_formal_output_pair_requires_all_thirty_questions() -> None:
    with pytest.raises(ValueError, match="覆盖全部固定题"):
        validate_output_pair(
            eval_path=EVAL_PATH,
            before_path=BEFORE_PATH,
            after_path=AFTER_PATH,
            generation_config_path=CONFIG_PATH,
        )


def test_single_condition_output_can_be_validated_early() -> None:
    report = validate_condition_output(
        eval_path=EVAL_PATH,
        output_path=BEFORE_PATH,
        generation_config_path=CONFIG_PATH,
        condition="before",
        allow_partial=True,
    )

    assert report["passed"] is True
    assert report["record_count"] == 3
    assert report["partial"] is True


def test_output_pair_rejects_generation_config_mismatch(tmp_path: Path) -> None:
    rows = load_jsonl(AFTER_PATH)
    rows[0]["generation_config_sha256"] = "0" * 64
    altered = tmp_path / "after.jsonl"
    altered.write_text(
        "".join(f"{json.dumps(row, ensure_ascii=False)}\n" for row in rows),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="生成配置哈希"):
        validate_output_pair(
            eval_path=EVAL_PATH,
            before_path=BEFORE_PATH,
            after_path=altered,
            generation_config_path=CONFIG_PATH,
            allow_partial=True,
        )


def test_blind_order_is_deterministic_and_key_is_separate() -> None:
    kwargs = {
        "eval_records": load_jsonl(EVAL_PATH),
        "before_records": load_jsonl(BEFORE_PATH),
        "after_records": load_jsonl(AFTER_PATH),
        "dimensions": _dimensions(),
        "seed": 42,
    }

    first_review, first_key = prepare_blind_rows(**kwargs)
    second_review, second_key = prepare_blind_rows(**kwargs)

    assert first_review == second_review
    assert first_key == second_key
    assert "a_condition" not in first_review[0]
    assert {first_key[0]["a_condition"], first_key[0]["b_condition"]} == {
        "before",
        "after",
    }
    assert first_review[0]["source_version"] == "1.0"


def test_summarize_reviews_maps_a_b_back_to_conditions() -> None:
    review_rows, key_rows = prepare_blind_rows(
        eval_records=load_jsonl(EVAL_PATH),
        before_records=load_jsonl(BEFORE_PATH),
        after_records=load_jsonl(AFTER_PATH),
        dimensions=_dimensions(),
        seed=42,
    )
    for review, key in zip(review_rows, key_rows, strict=True):
        before_is_a = key["a_condition"] == "before"
        review["scores_a"] = {
            dimension: 2 if before_is_a else 5 for dimension in _dimensions()
        }
        review["scores_b"] = {
            dimension: 5 if before_is_a else 2 for dimension in _dimensions()
        }
        review["pairwise_choice"] = "B" if before_is_a else "A"

    summary = summarize_reviews(
        review_rows=review_rows,
        key_rows=key_rows,
        dimensions=_dimensions(),
    )

    assert summary["dimension_means"]["before"]["character_style"] == 2.0
    assert summary["dimension_means"]["after"]["character_style"] == 5.0
    assert summary["pairwise_counts"]["after"] == 3
    assert summary["after_win_rate"] == 1.0


def test_prepare_dry_run_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    review_output = tmp_path / "review.jsonl"
    key_output = tmp_path / "key.jsonl"

    assert (
        prepare_main(
            [
                "--before",
                str(BEFORE_PATH),
                "--after",
                str(AFTER_PATH),
                "--allow-partial",
                "--review-output",
                str(review_output),
                "--key-output",
                str(key_output),
                "--dry-run",
            ]
        )
        == 0
    )
    assert not review_output.exists()
    assert not key_output.exists()
    output = capsys.readouterr().out
    assert '"business_outputs_written": false' in output
    assert '"blind_review_record_count": 3' in output
