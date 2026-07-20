"""DeepSeek 桥接语义审查的本地契约测试。"""

from paimon_sft.deepseek_review import _build_review_prompt, validate_review_item


def _config() -> dict[str, object]:
    return {
        "model": "fixture-model",
        "prompt_version": "fixture-v1",
        "reviewed_at": "2026-07-20T00:00:00Z",
        "length_ranges": {
            "short": {"min": 25, "max": 50},
            "medium": {"min": 51, "max": 100},
            "long": {"min": 101, "max": 180},
        },
    }


def _row() -> dict[str, object]:
    return {
        "record_id": "r1",
        "category": "planning",
        "instruction": "明天事情很多，该怎么安排？",
        "response": "先按截止时间排序，再留出一点余量呀。",
        "expected_traits": ["步骤明确"],
        "risk_tags": [],
        "target_length_bucket": "short",
    }


def test_review_prompt_contains_semantic_and_capability_checks() -> None:
    prompt = _build_review_prompt([_row()], _config())

    assert '"record_id": "r1"' in prompt
    assert "编造未提供的共同经历" in prompt
    assert "联网、看文件、打电话" in prompt


def test_validate_review_item_accepts_pass() -> None:
    value = {"record_id": "r1", "verdict": "pass", "reason": "ok"}

    decision = validate_review_item(value, row=_row(), config=_config())

    assert decision is not None
    assert decision["verdict"] == "pass"


def test_validate_review_item_rejects_short_rewrite() -> None:
    value = {
        "record_id": "r1",
        "verdict": "rewrite",
        "reason": "style",
        "instruction": "明天事情很多，该怎么安排？",
        "response": "先排序。",
    }

    assert validate_review_item(value, row=_row(), config=_config()) is None
