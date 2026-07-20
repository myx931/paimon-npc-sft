"""AI 语义审查产物测试。"""

from __future__ import annotations

import hashlib

from paimon_sft.ai_review import apply_ai_review


def test_applies_default_and_flagged_decisions_with_metadata() -> None:
    rows = [
        {"record_id": "a", "instruction": "问题", "response": "回答"},
        {"record_id": "b", "instruction": "问题二", "response": "回答二"},
    ]
    reviewer = {
        "tool": "fixture",
        "model": "fixture",
        "prompt_version": "v1",
        "reviewed_at": "2026-01-01T00:00:00Z",
        "human_review_status": "fixture",
    }
    prompt = "fixture prompt"
    reviewed, report = apply_ai_review(
        rows,
        {
            "reviewer": reviewer,
            "prompt_text": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "criteria": ["test"],
            "default_decision": {
                "verdict": "pass",
                "keep": True,
                "reason": "ok",
                "notes": "",
            },
            "flagged_records": {
                "b": {
                    "verdict": "flag",
                    "keep": False,
                    "reason": "bad",
                    "notes": "fixture",
                }
            },
        },
    )

    assert reviewed[0]["ai_review"]["keep"] is True
    assert reviewed[1]["ai_review"]["keep"] is False
    assert reviewed[1]["ai_review"]["tool"] == "fixture"
    assert report["verdict_counts"] == {"flag": 1, "pass": 1}
    assert report["training_data_modified"] is False
    assert report["raw_decisions_preserved"] is True
