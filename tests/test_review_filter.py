"""AI 审查排除流程测试。"""

from __future__ import annotations

from paimon_sft.review_filter import filter_reviewed_dataset


def _row(record_id: str, source_id: str, split: str) -> dict[str, object]:
    return {
        "record_id": record_id,
        "source_id": source_id,
        "instruction": f"问题 {record_id}",
        "response": f"回答 {record_id}",
        "split": split,
    }


def test_filters_only_explicit_ai_rejections_and_keeps_leakage_clean() -> None:
    splits = {
        "train": [_row("a", "source-a", "train"), _row("b", "source-b", "train")],
        "validation": [_row("c", "source-c", "validation")],
        "test": [_row("d", "source-d", "test")],
    }
    reviews = [
        {"record_id": "a", "ai_review": {"keep": True, "reason": "ok"}},
        {"record_id": "b", "ai_review": {"keep": False, "reason": "bad"}},
    ]

    output, report = filter_reviewed_dataset(splits, reviews)

    assert [row["record_id"] for row in output["train"]] == ["a"]
    assert report["removed_record_ids"] == ["b"]
    assert report["leakage_check"]["passed"] is True
