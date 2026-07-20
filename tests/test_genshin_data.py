"""完整 GenshinData 对话图提取测试。"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from paimon_sft import genshin_data
from paimon_sft.genshin_data import clean_game_text, extract_context_pairs, main


def _write_fixture(root: Path) -> None:
    text_map = {
        "10": "派蒙",
        "11": "安柏",
        "100": "{NICKNAME}，出发吗？",
        "101": "#当然，<color=#fff>旅行者</color>！",
        "102": "我已经准备好啦。",
        "103": "那就走吧。",
        "104": "左边有宝箱！",
        "105": "右边也可以看看！",
        "106": "!",
        "107": "?",
        "108": "尚未发布$UNRELEASED",
        "109": "不要进入训练。",
    }
    npcs = [
        {"id": 1005, "nameTextMapHash": 10},
        {"id": 2000, "nameTextMapHash": 11},
    ]
    dialogs = [
        {
            "GFLDJMJKIKE": 1,
            "nextDialogs": [2],
            "talkRole": {"type": "TALK_ROLE_PLAYER", "id": ""},
            "talkRoleNameTextMapHash": 0,
            "talkContentTextMapHash": 100,
        },
        {
            "GFLDJMJKIKE": 2,
            "nextDialogs": [3],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "1005"},
            "talkRoleNameTextMapHash": 10,
            "talkContentTextMapHash": 101,
        },
        {
            "GFLDJMJKIKE": 3,
            "nextDialogs": [4],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "1005"},
            "talkRoleNameTextMapHash": 10,
            "talkContentTextMapHash": 102,
        },
        {
            "GFLDJMJKIKE": 4,
            "nextDialogs": [],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "2000"},
            "talkRoleNameTextMapHash": 11,
            "talkContentTextMapHash": 103,
        },
        {
            "GFLDJMJKIKE": 5,
            "nextDialogs": [6, 7],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "2000"},
            "talkRoleNameTextMapHash": 11,
            "talkContentTextMapHash": 103,
        },
        {
            "GFLDJMJKIKE": 6,
            "nextDialogs": [],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "1005"},
            "talkRoleNameTextMapHash": 10,
            "talkContentTextMapHash": 104,
        },
        {
            "GFLDJMJKIKE": 7,
            "nextDialogs": [],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "1005"},
            "talkRoleNameTextMapHash": 10,
            "talkContentTextMapHash": 105,
        },
        {
            "GFLDJMJKIKE": 8,
            "nextDialogs": [9],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "2000"},
            "talkRoleNameTextMapHash": 11,
            "talkContentTextMapHash": 106,
        },
        {
            "GFLDJMJKIKE": 9,
            "nextDialogs": [],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "1005"},
            "talkRoleNameTextMapHash": 10,
            "talkContentTextMapHash": 107,
        },
        {
            "GFLDJMJKIKE": 10,
            "nextDialogs": [11],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "2000"},
            "talkRoleNameTextMapHash": 11,
            "talkContentTextMapHash": 108,
        },
        {
            "GFLDJMJKIKE": 11,
            "nextDialogs": [],
            "talkRole": {"type": "TALK_ROLE_NPC", "id": "1005"},
            "talkRoleNameTextMapHash": 10,
            "talkContentTextMapHash": 109,
        },
    ]
    (root / "TextMapCHS.json").write_text(json.dumps(text_map, ensure_ascii=False), encoding="utf-8")
    (root / "NpcExcelConfigData.json").write_text(json.dumps(npcs, ensure_ascii=False), encoding="utf-8")
    (root / "DialogExcelConfigData.json").write_text(json.dumps(dialogs, ensure_ascii=False), encoding="utf-8")


def test_extracts_consecutive_paimon_reply_and_branches(tmp_path: Path) -> None:
    _write_fixture(tmp_path)

    rows, report = extract_context_pairs(tmp_path, revision="fixture", verify_snapshot=False)

    assert len(rows) == 3
    first = next(row for row in rows if row["raw_locator"]["predecessor_dialog_id"] == 1)
    assert first["previous_text"] == "旅行者,出发吗?"
    assert first["text"] == "当然,旅行者!\n我已经准备好啦。"
    assert first["raw_locator"]["response_dialog_ids"] == [2, 3]
    assert len({row["source_id"] for row in rows}) == 2
    assert report["paimon_node_count"] == 6
    assert report["context_start_edge_count"] == 5
    assert report["rejection_reasons"]["low_information_context"] == 1
    assert report["rejection_reasons"]["unreleased_marker"] == 1


def test_clean_game_text_resolves_known_control_tokens() -> None:
    assert clean_game_text("#{NICKNAME}<color=#fff>！</color>{M#他}{F#她}") == "旅行者!他"


def test_cli_dry_run_does_not_write_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_fixture(tmp_path)
    expected = {}
    for name in genshin_data.EXPECTED_FILES:
        content = (tmp_path / name).read_bytes()
        expected[name] = (len(content), hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(genshin_data, "EXPECTED_FILES", expected)
    output = tmp_path / "interim.jsonl"
    assert main(["--input-dir", str(tmp_path), "--interim-output", str(output), "--dry-run"]) == 0
    assert not output.exists()
