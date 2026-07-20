"""第二轮数据配方的质量门禁、配比和泄漏测试。"""

from __future__ import annotations

from copy import deepcopy

import pytest

from paimon_sft.iteration_data import build_v2_candidate


def _row(record_id: str, response: str, *, instruction: str = "旅行者提出了一个需要认真回答的问题") -> dict[str, object]:
    return {
        "record_id": record_id,
        "source_id": f"source-{record_id}",
        "source_url": f"fixture://{record_id}",
        "source_version": "1",
        "instruction": instruction,
        "response": response,
        "quality_flags": [],
        "messages": [
            {"role": "system", "content": "旧提示"},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response},
        ],
        "split": "train",
    }


def _recipe() -> dict[str, object]:
    return {
        "iteration_id": "fixture-v2",
        "input_dir": "fixture-input",
        "system_prompt": "你是派蒙。请完整回答当前问题。",
        "minimum_instruction_characters": 6,
        "minimum_response_characters": 6,
        "leading_interjection_ratio": 0.1,
        "length_buckets": [
            {"name": "short", "min_length": 6, "max_length": 10, "target_ratio": 0.2},
            {"name": "medium", "min_length": 11, "max_length": 20, "target_ratio": 0.4},
            {"name": "long", "min_length": 21, "max_length": None, "target_ratio": 0.4},
        ],
    }


def _splits() -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    for split, suffix in (("train", "甲"), ("validation", "乙"), ("test", "丙")):
        rows: list[dict[str, object]] = []
        for index in range(10):
            instruction = f"旅行者提出了一个需要认真回答的问题{suffix}{index}"
            rows.append(_row(f"{split}-s-{index}", f"派蒙马上出发{suffix}", instruction=instruction))
            rows.append(_row(f"{split}-m-{index}", f"派蒙觉得应该先观察清楚再行动{suffix}", instruction=instruction))
            rows.append(_row(f"{split}-l-{index}", f"派蒙觉得应该先观察周围的线索,确认没有危险以后,再和旅行者一起继续前进。{suffix}", instruction=instruction))
        for row in rows:
            row["split"] = split
        result[split] = rows
    return result


def test_build_v2_candidate_applies_mix_prompt_and_provenance() -> None:
    output, report = build_v2_candidate(_splits(), recipe=_recipe(), eval_prompts=set())

    assert report["fixed_eval_overlap_count"] == 0
    assert report["leakage_check"]["passed"] is True
    for split, rows in output.items():
        counts = {name: 0 for name in ("short", "medium", "long")}
        for row in rows:
            bucket = row["iteration_metadata"]["target_length_bucket"]
            counts[bucket] += 1
            assert row["messages"][0]["content"] == _recipe()["system_prompt"]
            assert "v2_quality_and_length_mix_selected" in row["quality_flags"]
            assert row["split"] == split
        assert counts == {"short": 5, "medium": 10, "long": 10}


def test_build_v2_candidate_rejects_low_information_and_echo() -> None:
    splits = _splits()
    splits["train"].extend(
        [
            _row("too-short", "喂!", instruction="这是足够长的输入"),
            _row("echo", "这句话会被原样复述", instruction="这句话会被原样复述"),
        ]
    )

    _, report = build_v2_candidate(splits, recipe=_recipe(), eval_prompts=set())

    assert report["rejection_reasons"]["low_information_response"] == 1
    assert report["rejection_reasons"]["exact_prompt_echo"] == 1


def test_build_v2_candidate_fails_on_fixed_eval_leakage() -> None:
    splits = deepcopy(_splits())
    splits["train"][0]["instruction"] = "固定测试问题不能进入训练"
    splits["train"][0]["messages"][1]["content"] = "固定测试问题不能进入训练"

    with pytest.raises(ValueError, match="固定评估题泄漏"):
        build_v2_candidate(
            splits,
            recipe=_recipe(),
            eval_prompts={"固定测试问题不能进入训练"},
        )
