"""桥接语义审查过滤测试。"""

from paimon_sft.bridge_review_filter import apply_bridge_review


def _row(record_id: str, split: str, source_id: str) -> dict[str, object]:
    return {
        "record_id": record_id,
        "split": split,
        "source_id": source_id,
        "instruction": f"问题{record_id}",
        "response": f"回答{record_id}",
        "ai_annotation": {"human_review_status": "not_reviewed"},
        "quality_flags": ["pending_semantic_review"],
    }


def test_apply_bridge_review_keeps_only_pass_without_using_rewrite() -> None:
    rows = [_row("r1", "train", "s1"), _row("r2", "validation", "s2")]
    decisions = [
        {"record_id": "r1", "verdict": "pass", "reason": "ok"},
        {"record_id": "r2", "verdict": "rewrite", "reason": "invented", "response": "不要采用"},
    ]

    output, report = apply_bridge_review(rows, decisions)

    assert [row["record_id"] for row in output["train"]] == ["r1"]
    assert output["validation"] == []
    assert output["train"][0]["ai_annotation"]["human_review_status"] == "ai_reviewed_not_human"
    assert "deepseek_semantic_review_passed" in output["train"][0]["quality_flags"]
    assert report["excluded_record_count"] == 1
