"""最终训练 token 汇总测试。"""

from paimon_sft.training_token_audit import summarize_token_lengths


def test_summarize_token_lengths_reports_limit_and_components() -> None:
    report = summarize_token_lengths(
        [("r1", "reviewed_bridge", 120), ("r2", "reviewed_game_dialogue", 260)],
        maximum=256,
    )

    assert report["passed"] is False
    assert report["over_limit_record_ids"] == ["r2"]
    assert report["component_counts"] == {"reviewed_bridge": 1, "reviewed_game_dialogue": 1}
