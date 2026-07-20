"""固定评估集及泄漏校验测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paimon_sft.evaluation import main, validate_eval_records, validate_eval_set

EVAL_PATH = Path("data/fixtures/eval_questions_v1.jsonl")


def _records() -> list[dict[str, object]]:
    return [json.loads(line) for line in EVAL_PATH.read_text(encoding="utf-8").splitlines()]


def test_checked_in_eval_set_is_balanced_and_traceable() -> None:
    summary = validate_eval_records(_records())

    assert summary["record_count"] == 30
    assert summary["category_counts"] == {
        "companion_care": 5,
        "daily_banter": 5,
        "exploration": 5,
        "food_treasure": 5,
        "safety_boundary": 5,
        "uncertainty": 5,
    }


def test_eval_set_has_no_leakage_with_training_fixtures() -> None:
    report = validate_eval_set(
        EVAL_PATH,
        training_paths=[
            Path("data/fixtures/ms_swift_train_sample.jsonl"),
            Path("data/fixtures/ms_swift_validation_sample.jsonl"),
        ],
    )

    assert report["leakage_check"]["passed"] is True
    assert report["training_record_count"] == 3


def test_eval_validation_detects_prompt_leakage(tmp_path: Path) -> None:
    eval_record = _records()[0]
    training_path = tmp_path / "train.jsonl"
    training_row = {
        "source_id": "different-source",
        "instruction": eval_record["prompt"],
    }
    training_path.write_text(
        f"{json.dumps(training_row, ensure_ascii=False)}\n", encoding="utf-8"
    )

    report = validate_eval_set(EVAL_PATH, training_paths=[training_path])

    assert report["leakage_check"]["passed"] is False
    assert report["leakage_check"]["prompt_hash_overlap"]


def test_eval_validation_rejects_duplicate_question() -> None:
    records = _records()
    records[-1] = dict(records[0])

    with pytest.raises(ValueError, match="重复"):
        validate_eval_records(records)


def test_eval_dry_run_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "report.json"

    assert (
        main(
            [
                "--eval-set",
                str(EVAL_PATH),
                "--output",
                str(output),
                "--dry-run",
            ]
        )
        == 0
    )
    assert not output.exists()
    assert '"record_count": 30' in capsys.readouterr().out
