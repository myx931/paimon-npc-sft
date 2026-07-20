"""processed 数据全量审计测试。"""

from __future__ import annotations

import json
from pathlib import Path

from paimon_sft.data_audit import (
    audit_dataset,
    build_review_sample,
    estimate_training_scale,
    evaluate_length_mix,
    main,
)


def _row(split: str, index: int) -> dict[str, object]:
    instruction = f"{split} 问题 {index}"
    response = f"派蒙回答 {split} {index}"
    return {
        "record_id": f"record-{split}-{index}",
        "source_id": f"source-{split}-{index}",
        "source_url": "fixture://dialog",
        "source_version": "fixture-v1",
        "language": "zh-CN",
        "scene": "fixture",
        "speaker": "派蒙",
        "context": [{"speaker": "旅行者", "text": instruction}],
        "instruction": instruction,
        "response": response,
        "quality_flags": [],
        "ai_annotation": None,
        "split": split,
        "messages": [
            {"role": "system", "content": "你是派蒙。"},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ],
        "raw_locator": {
            "file": "dialog.json",
            "component_anchor": index,
            "predecessor_dialog_id": index,
            "response_dialog_ids": [index + 1],
        },
    }


def _write_dataset(root: Path) -> None:
    root.mkdir(exist_ok=True)
    for split, count in (("train", 8), ("validation", 1), ("test", 1)):
        rows = [_row(split, index) for index in range(count)]
        (root / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )


def test_audit_accepts_complete_dataset_and_samples_all_splits(tmp_path: Path) -> None:
    _write_dataset(tmp_path)

    splits, report = audit_dataset(tmp_path)
    sample = build_review_sample(splits, sample_size=10)

    assert report["passed"] is True
    assert report["total_record_count"] == 10
    assert {row["split"] for row in sample} == {"train", "validation", "test"}


def test_estimates_optimizer_and_evaluation_scale(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    _, report = audit_dataset(tmp_path)
    estimate = estimate_training_scale(
        report,
        {
            "training": {
                "per_device_train_batch_size": 1,
                "gradient_accumulation_steps": 4,
                "num_train_epochs": 2,
                "eval_steps": 2,
            }
        },
    )

    assert estimate["optimizer_steps_per_epoch"] == 2
    assert estimate["estimated_total_optimizer_steps"] == 4
    assert estimate["estimated_validation_record_passes"] == 2


def test_length_mix_policy_detects_distribution_drift(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    splits, _ = audit_dataset(tmp_path)
    result = evaluate_length_mix(
        splits,
        {
            "metric": "response_characters",
            "strategy": "test",
            "buckets": [
                {
                    "name": "all",
                    "min_length": 1,
                    "max_length": None,
                    "min_ratio": 0.0,
                    "max_ratio": 0.5,
                }
            ],
        },
    )

    assert result["passed"] is False


def test_audit_reports_message_mismatch(tmp_path: Path) -> None:
    _write_dataset(tmp_path)
    path = tmp_path / "train.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["messages"][2]["content"] = "错误回答"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    _, report = audit_dataset(tmp_path)

    assert report["passed"] is False
    assert report["format_error_count"] == 1


def test_cli_dry_run_writes_nothing(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    _write_dataset(input_dir)
    report = tmp_path / "audit.json"
    sample = tmp_path / "sample.jsonl"
    mix_policy = tmp_path / "mix.json"
    mix_policy.write_text(
        json.dumps(
            {
                "metric": "response_characters",
                "strategy": "fixture",
                "buckets": [
                    {
                        "name": "all",
                        "min_length": 1,
                        "max_length": None,
                        "min_ratio": 1.0,
                        "max_ratio": 1.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert main([
        "--input-dir", str(input_dir),
        "--report", str(report),
        "--review-sample", str(sample),
        "--mix-policy", str(mix_policy),
        "--dry-run",
    ]) == 0
    assert not report.exists()
    assert not sample.exists()
