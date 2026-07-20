"""AI 桥接语料批次接收门禁测试。"""

from __future__ import annotations

from copy import deepcopy

import pytest

from paimon_sft.bridge_generation import validate_generation_batch


def _task(task_id: str = "task-1") -> dict[str, object]:
    return {
        "task_id": task_id,
        "scenario_id": f"scenario-{task_id}",
        "scenario_family": "family-1",
        "category": "planning",
        "expected_traits": ["步骤明确"],
        "risk_tags": [],
        "source_id": "synthetic-plan:family-1",
        "source_url": "internal://fixture",
        "source_version": "fixture-v1",
        "target_length_bucket": "medium",
        "target_response_characters": {"min": 51, "max": 100},
        "split": "train",
    }


def _generated(task_id: str = "task-1") -> dict[str, object]:
    return {
        "task_id": task_id,
        "instruction": "明天有三件事情要完成，应该怎样安排顺序？",
        "response": "先按截止时间和重要程度排顺序，再估算每件事需要多久。先做又急又重要的，中间留一点余量，这样临时有变化也不会手忙脚乱。",
        "generation_metadata": {
            "tool": "fixture",
            "model": "fixture-model",
            "prompt_version": "fixture-v1",
            "generated_at": "2026-07-20T00:00:00Z",
        },
    }


def _config() -> dict[str, object]:
    return {
        "system_prompt": "你是派蒙，请直接且完整地回答问题。",
        "minimum_instruction_characters": 10,
        "minimum_response_characters": 25,
        "maximum_response_characters": 180,
        "near_duplicate_ngram_size": 4,
        "near_duplicate_threshold": 0.72,
        "allowed_categories": ["planning"],
        "required_ai_annotation_fields": [
            "tool", "model", "prompt_version", "annotated_at", "human_review_status", "content_origin"
        ],
    }


def test_validate_generation_batch_preserves_task_split_and_marks_pending_review() -> None:
    candidates, report = validate_generation_batch(
        [_generated()], tasks=[_task()], bridge_config=_config(), protected_prompts=[]
    )

    assert report["passed"] is True
    assert report["task_coverage_complete"] is True
    assert report["leakage_check"]["passed"] is True
    assert report["ready_for_training"] is False
    assert candidates[0]["split"] == "train"
    assert candidates[0]["ai_annotation"]["human_review_status"] == "not_reviewed"
    assert "pending_semantic_review" in candidates[0]["quality_flags"]


def test_validate_generation_batch_rejects_unknown_task() -> None:
    with pytest.raises(ValueError, match="未知 task_id"):
        validate_generation_batch(
            [_generated("unknown")], tasks=[_task()], bridge_config=_config(), protected_prompts=[]
        )


def test_validate_generation_batch_rejects_protected_prompt() -> None:
    generated = deepcopy(_generated())
    prompt = str(generated["instruction"])

    with pytest.raises(ValueError, match="受保护题精确重合"):
        validate_generation_batch(
            [generated],
            tasks=[_task()],
            bridge_config=_config(),
            protected_prompts=[("fixture://protected", prompt)],
        )


def test_validate_generation_batch_rejects_length_bucket_mismatch() -> None:
    generated = deepcopy(_generated())
    generated["response"] = "先排序，再按顺序完成每件事情。"

    with pytest.raises(ValueError, match="未命中 medium 长度桶"):
        validate_generation_batch(
            [generated], tasks=[_task()], bridge_config=_config(), protected_prompts=[]
        )
