"""桥接语料 token 与派蒙风格审计测试。"""

from paimon_sft.bridge_quality import audit_bridge_quality, conservative_token_proxy


def _config() -> dict[str, object]:
    return {
        "token_budget": {
            "method": "fixture_proxy",
            "max_response_proxy_tokens": 100,
            "max_sample_proxy_tokens": 200,
            "projected_length_counts": {"short": 1, "medium": 1, "long": 1},
            "projected_bridge_records": 3,
            "exact_tokenizer_path": "fixture/tokenizer",
            "exact_count_required_before_training": True,
        },
        "paimon_style": {
            "natural_markers": ["啦", "别急"],
            "forbidden_phrases": ["作为一个AI"],
            "minimum_marker_coverage": 0.3,
            "maximum_exclamations_per_response": 3,
            "maximum_same_opening_ratio": 1.0,
        },
    }


def _row(index: int, bucket: str, response: str) -> dict[str, object]:
    return {
        "record_id": f"row-{index}",
        "instruction": "请给我一个稳妥的建议",
        "response": response,
        "category": "planning",
        "target_length_bucket": bucket,
        "messages": [{"role": "system", "content": "你是派蒙"}],
    }


def test_conservative_token_proxy_counts_chinese_and_compacts_ascii_runs() -> None:
    assert conservative_token_proxy("派蒙abcde!") == 5


def test_audit_bridge_quality_reports_cost_and_style() -> None:
    rows = [
        _row(1, "short", "别急，先确认目标啦。"),
        _row(2, "medium", "先列出步骤，再逐项检查。"),
        _row(3, "long", "把最重要的事情放前面，最后留出调整时间。"),
    ]

    report = audit_bridge_quality(rows, _config())

    assert report["passed"] is True
    assert report["token_audit"]["is_exact_tokenizer_count"] is False
    assert report["token_audit"]["projected_2000_full_sample_proxy_tokens"] > 0
    assert report["paimon_style_audit"]["marker_coverage"] == 0.3333


def test_audit_bridge_quality_rejects_out_of_character_phrase() -> None:
    rows = [
        _row(1, "short", "作为一个AI，我不能回答啦。"),
        _row(2, "medium", "别急，先核实信息。"),
        _row(3, "long", "别急，先安排优先级。"),
    ]

    report = audit_bridge_quality(rows, _config())

    assert report["passed"] is False
    assert report["paimon_style_audit"]["forbidden_phrase_hits"]


def test_audit_bridge_quality_supports_exact_token_counters() -> None:
    rows = [
        _row(1, "short", "别急，先确认目标啦。"),
        _row(2, "medium", "先列出步骤，再逐项检查。"),
        _row(3, "long", "把重要事情放前面，再留出调整时间。"),
    ]

    report = audit_bridge_quality(
        rows,
        _config(),
        token_counter=lambda text: len(text) // 2,
        sample_counter=lambda messages: 42,
    )

    assert report["token_audit"]["is_exact_tokenizer_count"] is True
    assert report["token_audit"]["full_sample_proxy_tokens"]["max"] == 42
