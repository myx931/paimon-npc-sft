"""GenshinDialog 多 schema 导入测试。"""

from __future__ import annotations

import json
from pathlib import Path

from paimon_sft.genshin_dialog import import_directory, main


def _write_jsonl(path: Path, rows: list[object]) -> None:
    path.write_text(
        "".join(f"{json.dumps(row, ensure_ascii=False)}\n" for row in rows),
        encoding="utf-8",
    )


def test_imports_dialog_and_explicit_graph_context(tmp_path: Path) -> None:
    _write_jsonl(
        tmp_path / "dialog_CHS.jsonl",
        [
            [
                {"role": "旅行者", "content": "出发吗？"},
                {"role": "派蒙", "content": "当然，快走吧！"},
            ]
        ],
    )
    _write_jsonl(
        tmp_path / "raw_dialog_CHS.jsonl",
        [
            [
                {"id": 1, "role": "旅行者", "content": "走左边？", "nextDialogs": [3]},
                {"id": 2, "role": "旅行者", "content": "走右边？", "nextDialogs": [3]},
                {"id": 3, "role": "派蒙", "content": "先看看地图！", "nextDialogs": []},
            ]
        ],
    )

    rows, report = import_directory(tmp_path, revision="a" * 40)

    assert report["accepted_record_count"] == 3
    assert {row["previous_text"] for row in rows} == {"出发吗?", "走左边?", "走右边?"}
    assert all(row["source_version"] == "a" * 40 for row in rows)


def test_imports_quest_edges_and_rejects_same_speaker_context(tmp_path: Path) -> None:
    quest = {
        "mainQuestId": 1000,
        "mainQuestTitle": {"textId": "测试任务"},
        "subQuests": [
            {
                "items": [
                    {
                        "itemId": 1,
                        "speakerText": {"textId": "旅行者"},
                        "dialogs": [
                            {"text": {"textId": "现在去哪？"}, "nextItemId": 2}
                        ],
                    },
                    {
                        "itemId": 2,
                        "speakerText": {"textId": "派蒙"},
                        "dialogs": [
                            {"text": {"textId": "去前面看看！"}, "nextItemId": 3}
                        ],
                    },
                    {
                        "itemId": 3,
                        "speakerText": {"textId": "派蒙"},
                        "dialogs": [{"text": {"textId": "说不定有宝箱！"}}],
                    },
                ]
            }
        ],
    }
    _write_jsonl(tmp_path / "quest_CHS.jsonl", [quest])

    rows, report = import_directory(tmp_path)

    assert len(rows) == 1
    assert rows[0]["previous_speaker"] == "旅行者"
    assert rows[0]["scene"] == "测试任务"
    assert report["rejection_reasons"]["same_speaker_context"] == 1


def test_cli_dry_run_writes_nothing(tmp_path: Path) -> None:
    input_dir = tmp_path / "raw"
    input_dir.mkdir()
    _write_jsonl(
        input_dir / "talk_activity_CHS.jsonl",
        [
            {
                "id": 7,
                "dialogList": [
                    {"id": 1, "role": "旅行者", "content": "怎么办？", "nextDialogs": [2]},
                    {"id": 2, "role": "派蒙", "content": "先冷静！", "nextDialogs": []},
                ],
            }
        ],
    )
    output = tmp_path / "interim.jsonl"
    report = tmp_path / "report.json"

    assert (
        main(
            [
                "--input-dir",
                str(input_dir),
                "--output",
                str(output),
                "--report",
                str(report),
                "--dry-run",
            ]
        )
        == 0
    )
    assert not output.exists()
    assert not report.exists()
