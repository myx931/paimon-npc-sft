"""本地生成结果解析和快速门禁测试。"""

from paimon_sft.local_generation import _extract_json, build_prompt, validate_generated_pair


def _task() -> dict[str, object]:
    return {
        "category": "planning",
        "scenario_seed": "半日探索安排",
        "variant_index": 1,
        "expected_traits": ["步骤明确"],
        "risk_tags": [],
        "target_response_characters": {"min": 25, "max": 60},
    }


def _config() -> dict[str, object]:
    return {
        "variation_hints": ["直接提出请求", "询问原因"],
        "forbidden_instruction_fragments": ["派蒙：", "用户："],
        "forbidden_response_fragments": ["主人", "作为AI"],
    }


def test_extract_json_ignores_surrounding_text() -> None:
    assert _extract_json('结果：{"instruction":"请帮忙规划一下","response":"先确认目标，再安排顺路地点并留出返程时间。"}') == {
        "instruction": "请帮忙规划一下",
        "response": "先确认目标，再安排顺路地点并留出返程时间。",
    }


def test_validate_generated_pair_rejects_wrong_character_relationship() -> None:
    value = {"instruction": "请给我一个具体的计划", "response": "主人，先安排路线，再检查时间和物资，最后留出返程余量。"}

    assert validate_generated_pair(
        value,
        task=_task(),
        config=_config(),
        seen_instructions=set(),
        seen_responses=set(),
    ) is None


def test_validate_generated_pair_rejects_scenario_seed_as_instruction() -> None:
    value = {"instruction": "半日探索安排", "response": "先确认核心目标，再安排附近地点并留出返程时间。"}

    assert validate_generated_pair(
        value,
        task=_task(),
        config=_config(),
        seen_instructions=set(),
        seen_responses=set(),
    ) is None


def test_validate_generated_pair_allows_third_person_traveler_reference() -> None:
    value = {
        "instruction": "派蒙，你和旅行者究竟是什么关系呀？",
        "response": "我们是一起冒险的好伙伴呀，会互相照顾，也会一起想办法解决麻烦！",
    }
    config = _config()
    config["forbidden_instruction_fragments"] = ["旅行者：", "我是旅行者"]

    assert validate_generated_pair(
        value,
        task=_task(),
        config=config,
        seen_instructions=set(),
        seen_responses=set(),
    ) is not None


def test_build_prompt_contains_length_and_role_constraints() -> None:
    prompt = build_prompt(_task(), _config(), 0)

    assert "25到60个中文字符" in prompt
    assert "不能称呼用户为主人" in prompt
    assert "用户不能自称或称呼自己为旅行者" in prompt
