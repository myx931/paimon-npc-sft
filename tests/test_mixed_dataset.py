"""桥接与游戏原句混合构建测试。"""

from paimon_sft.mixed_dataset import build_mixed_dataset


def _row(record_id: str, split: str, bucket: str) -> dict[str, object]:
    return {
        "record_id": record_id,
        "split": split,
        "source_id": f"source-{record_id}",
        "instruction": f"问题{record_id}",
        "response": f"回答{record_id}",
        "messages": [
            {"role": "system", "content": "旧提示"},
            {"role": "user", "content": f"问题{record_id}"},
            {"role": "assistant", "content": f"回答{record_id}"},
        ],
        "iteration_metadata": {"target_length_bucket": bucket},
    }


def test_build_mixed_dataset_preserves_splits_and_unifies_prompt() -> None:
    bridge = {"train": [_row("b1", "train", "medium")], "validation": [], "test": []}
    game = {
        "train": [_row("g1", "train", "short"), _row("g2", "train", "medium")],
        "validation": [],
        "test": [],
    }
    config = {
        "iteration_id": "fixture-mix",
        "system_prompt": "统一提示",
        "selection_salt": "fixture",
        "game_target_by_split": {"train": 2, "validation": 0, "test": 0},
        "game_length_ratios": {"short": 0.5, "medium": 0.5},
    }

    output, report = build_mixed_dataset(bridge, game, config)

    assert len(output["train"]) == 3
    assert all(row["messages"][0]["content"] == "统一提示" for row in output["train"])
    assert report["component_counts"] == {"reviewed_bridge": 1, "reviewed_game_dialogue": 2}
    assert report["leakage_check"]["passed"] is True
