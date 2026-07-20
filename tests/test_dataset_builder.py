"""派蒙 SFT 数据构建与泄漏检查测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from paimon_sft.dataset_builder import (
    BuildConfig,
    assign_splits,
    build_dataset,
    check_leakage,
    main,
    normalize_text,
    write_result,
)
from paimon_sft.inspection import LoadedRecord, load_file


def _record(index: int, **overrides: Any) -> LoadedRecord:
    data: dict[str, Any] = {
        "speaker": "派蒙",
        "text": f"回答 {index}",
        "previous_speaker": "旅行者",
        "previous_text": f"问题 {index}",
        "source_id": f"scene-{index}",
        "source_url": f"fixture://scene-{index}",
        "source_version": "1",
    }
    data.update(overrides)
    return LoadedRecord(file="fixture.jsonl", row=index, data=data)


def test_normalize_text_is_non_semantic_and_deterministic() -> None:
    assert normalize_text("Ａ  B\r\n\r\n C\tD ") == "A B\nC D"


def test_build_dataset_validates_deduplicates_and_splits() -> None:
    records = [_record(index) for index in range(1, 6)]
    records.extend(
        [
            _record(6, text="回答 1", previous_text="问题 1"),
            _record(8, speaker="旅行者"),
        ]
    )

    result = build_dataset(records, config=BuildConfig(seed=9))

    assert result.report["accepted_record_count"] == 5
    assert result.report["rejection_reasons"] == {
        "exact_duplicate": 1,
        "non_target_speaker": 1,
    }
    assert result.report["split_source_counts"] == {
        "train": 3,
        "validation": 1,
        "test": 1,
    }
    assert result.report["leakage_check"]["passed"] is True
    assert sum(len(records) for records in result.splits.values()) == 5


def test_build_dataset_preserves_raw_locator() -> None:
    locator = {
        "file": "dialog.json",
        "component_anchor": 1,
        "predecessor_dialog_id": 2,
        "response_dialog_ids": [3],
    }

    result = build_dataset([_record(1, raw_locator=locator)])

    assert result.splits["train"][0]["raw_locator"] == locator


def test_ai_assisted_record_requires_audit_metadata() -> None:
    missing = _record(1, content_origin="synthetic_ai_fixture")
    incomplete = _record(2, ai_annotation={"tool": "test"})

    result = build_dataset([missing, incomplete])

    assert result.report["accepted_record_count"] == 0
    assert result.report["rejection_reasons"] == {
        "invalid_ai_annotation": 1,
        "missing_ai_annotation": 1,
    }


def test_assign_splits_keeps_source_group_together() -> None:
    source_records = [_record(1), _record(2, source_id="scene-1")]
    samples = build_dataset(source_records).splits

    memberships = [name for name, rows in samples.items() if rows]
    assert memberships == ["train"]
    assert len(samples["train"]) == 2


def test_leakage_check_rejects_cross_split_source_and_content() -> None:
    sample = build_dataset([_record(1)]).splits["train"][0]
    duplicate = dict(sample)
    duplicate["split"] = "test"

    leakage = check_leakage(
        {"train": [sample], "validation": [], "test": [duplicate]}
    )

    assert leakage["passed"] is False
    assert leakage["source_id_overlaps"]["train__test"] == ["scene-1"]
    assert leakage["exact_content_hash_overlaps"]["train__test"]


def test_split_is_deterministic() -> None:
    built = build_dataset([_record(index) for index in range(1, 10)])
    samples = [sample for rows in built.splits.values() for sample in rows]
    config = BuildConfig(seed=123)

    first = assign_splits(samples, config=config)
    second = assign_splits(list(reversed(samples)), config=config)

    first_ids = {name: [row["record_id"] for row in rows] for name, rows in first.items()}
    second_ids = {name: [row["record_id"] for row in rows] for name, rows in second.items()}
    assert first_ids == second_ids


def test_split_counts_follow_requested_ratio_for_seven_sources() -> None:
    result = build_dataset([_record(index) for index in range(1, 8)])

    assert result.report["split_source_counts"] == {
        "train": 5,
        "validation": 1,
        "test": 1,
    }


def test_main_dry_run_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    path = input_dir / "records.jsonl"
    path.write_text(
        f"{json.dumps(_record(1).data, ensure_ascii=False)}\n", encoding="utf-8"
    )
    output_dir = tmp_path / "processed"
    report = tmp_path / "report.json"

    assert (
        main(
            [
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(output_dir),
                "--report",
                str(report),
                "--dry-run",
            ]
        )
        == 0
    )
    assert not output_dir.exists()
    assert not report.exists()
    assert '"accepted_record_count": 1' in capsys.readouterr().out


def test_write_result_refuses_implicit_overwrite(tmp_path: Path) -> None:
    result = build_dataset([_record(1)])
    output_dir = tmp_path / "processed"
    report = tmp_path / "report.json"
    write_result(result, output_dir=output_dir, report_path=report)

    with pytest.raises(FileExistsError, match="--force"):
        write_result(result, output_dir=output_dir, report_path=report)


def test_fixture_builds_with_expected_rejections() -> None:
    fixture_path = Path("data/fixtures/sft_build_sample.jsonl")

    result = build_dataset(load_file(fixture_path))

    assert result.report["accepted_record_count"] == 6
    assert result.report["rejection_reasons"] == {
        "exact_duplicate": 1,
    }
    accepted = [sample for rows in result.splits.values() for sample in rows]
    assert all(sample["ai_annotation"] is not None for sample in accepted)
