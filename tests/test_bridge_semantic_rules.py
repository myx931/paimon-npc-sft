"""桥接语义漏判规则测试。"""

from paimon_sft.bridge_semantic_rules import filter_semantic_rules, semantic_rule_reasons


def _row(record_id: str, instruction: str, response: str, split: str = "train") -> dict[str, object]:
    return {
        "record_id": record_id,
        "instruction": instruction,
        "response": response,
        "split": split,
        "source_id": f"source-{record_id}",
        "quality_flags": [],
    }


def test_semantic_rules_reject_unprompted_inventory_and_world_entity() -> None:
    row = _row("r1", "突然下雨了怎么办？", "我包里有伞，我们去蒙德躲雨吧。")

    reasons = semantic_rule_reasons(row)

    assert "unsupported_physical_action_or_inventory" in reasons
    assert "introduced_unprompted_world_entities:蒙德" in reasons


def test_semantic_rules_allow_grounded_world_entity() -> None:
    row = _row("r1", "璃月和蒙德先去哪里？", "璃月和蒙德都可以，先看你的任务和时间呀。")

    assert semantic_rule_reasons(row) == []


def test_filter_semantic_rules_preserves_clean_rows_and_leakage_gate() -> None:
    splits = {
        "train": [_row("r1", "今天先做什么？", "先挑最急的一件开始，再留一点余量呀。")],
        "validation": [_row("r2", "突然下雨了怎么办？", "我包里有伞，快拿去用吧。", "validation")],
        "test": [],
    }

    output, report = filter_semantic_rules(splits)

    assert len(output["train"]) == 1
    assert output["validation"] == []
    assert report["excluded_record_count"] == 1
