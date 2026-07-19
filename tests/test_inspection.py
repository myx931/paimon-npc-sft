"""原始数据检查模块测试。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from paimon_sft.inspection import (
    inspect_directory,
    load_directory,
    load_file,
    main,
    profile_records,
)


def _source_fields(source_id: str) -> dict[str, str]:
    return {
        "source_id": source_id,
        "source_url": f"fixture://{source_id}",
        "source_license": "synthetic-fixture",
        "source_version": "1",
    }


def test_profile_records_reports_target_quality(tmp_path: Path) -> None:
    path = tmp_path / "sample.jsonl"
    rows = [
        {
            "speaker": "派蒙",
            "text": "找到宝箱啦！",
            "previous_text": "看那边。",
            **_source_fields("scene-1"),
        },
        {
            "speaker": "Paimon",
            "text": "找到宝箱啦！",
            "previous_text": "",
            **_source_fields("scene-2"),
        },
        {
            "speaker": "旅行者",
            "text": "出发吧。",
            "previous_text": None,
            **_source_fields("scene-2"),
        },
    ]
    path.write_text(
        "".join(f"{json.dumps(row, ensure_ascii=False)}\n" for row in rows),
        encoding="utf-8",
    )

    profile = profile_records(load_file(path), seed=7)

    assert profile["record_count"] == 3
    assert profile["target_speaker"]["record_count"] == 2
    assert profile["target_speaker"]["exact_duplicate_rate"] == 0.5
    assert profile["target_speaker"]["context_missing_rate"] == 0.5
    assert profile["source_traceability"]["complete_record_rate"] == 1.0


def test_load_directory_recognizes_json_jsonl_and_csv(tmp_path: Path) -> None:
    (tmp_path / "one.json").write_text(
        json.dumps([{"role": "派蒙", "content": "JSON"}], ensure_ascii=False),
        encoding="utf-8",
    )
    (tmp_path / "two.jsonl").write_text(
        '{"speaker":"派蒙","text":"JSONL"}\n', encoding="utf-8"
    )
    with (tmp_path / "three.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["npcName", "transcription"])
        writer.writeheader()
        writer.writerow({"npcName": "派蒙", "transcription": "CSV"})

    records = load_directory(tmp_path)

    assert len(records) == 3
    assert inspect_directory(tmp_path)["target_speaker"]["record_count"] == 3


def test_load_directory_applies_global_limit(tmp_path: Path) -> None:
    (tmp_path / "records.json").write_text(
        json.dumps([{"speaker": "派蒙"}, {"speaker": "旅行者"}]),
        encoding="utf-8",
    )

    assert len(load_directory(tmp_path, limit=1)) == 1
    with pytest.raises(ValueError, match="limit"):
        load_directory(tmp_path, limit=0)


def test_main_dry_run_does_not_write_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "records.json").write_text(
        json.dumps({"speaker": "派蒙", "text": "测试"}, ensure_ascii=False),
        encoding="utf-8",
    )
    output = tmp_path.parent / "should-not-exist.json"

    result = main(
        [
            "--input-dir",
            str(tmp_path),
            "--output",
            str(output),
            "--dry-run",
        ]
    )

    assert result == 0
    assert not output.exists()
    assert '"record_count": 1' in capsys.readouterr().out


def test_main_rejects_output_inside_input_directory(tmp_path: Path) -> None:
    (tmp_path / "records.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="输出路径"):
        main(
            [
                "--input-dir",
                str(tmp_path),
                "--output",
                str(tmp_path / "profile.json"),
            ]
        )
