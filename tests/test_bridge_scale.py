"""桥接语料扩量任务规划测试。"""

from __future__ import annotations

from copy import deepcopy

import pytest

from paimon_sft.bridge_scale import build_generation_tasks


def _pilot() -> list[dict[str, object]]:
    return [{"record_id": "pilot-1"}, {"record_id": "pilot-2"}]


def _review() -> dict[str, object]:
    return {
        "review_id": "fixture-review",
        "verdict": "pass",
        "reviewed_record_ids": ["pilot-1", "pilot-2"],
    }


def _config() -> dict[str, object]:
    category = {
        "expected_traits": ["直接回答"],
        "risk_tags": [],
        "scenario_seeds": ["场景甲", "场景乙", "场景丙", "场景丁"],
    }
    return {
        "iteration_id": "fixture-scale",
        "target_task_count": 20,
        "split_ratios": {"train": 0.5, "validation": 0.25, "test": 0.25},
        "length_ratios": {"short": 0.15, "medium": 0.6, "long": 0.25},
        "length_ranges": {
            "short": {"min_characters": 25, "max_characters": 50},
            "medium": {"min_characters": 51, "max_characters": 100},
            "long": {"min_characters": 101, "max_characters": 180},
        },
        "category_targets": {"planning": 20},
        "categories": {"planning": category},
        "generation_requirements": ["生成不同的输入输出"],
    }


def test_build_generation_tasks_has_exact_quotas_and_family_isolation() -> None:
    tasks, report = build_generation_tasks(
        _config(), pilot_rows=_pilot(), pilot_review=_review()
    )

    assert len(tasks) == 20
    assert report["length_counts"] == {"long": 5, "medium": 12, "short": 3}
    assert report["split_family_counts"] == {"test": 1, "train": 2, "validation": 1}
    assert report["ready_for_ai_generation"] is True
    assert report["ready_for_training"] is False
    family_splits: dict[str, set[str]] = {}
    for task in tasks:
        family_splits.setdefault(str(task["scenario_family"]), set()).add(str(task["split"]))
        assert task["content_status"] == "generation_task_only"
        assert task["target_response_characters"]["min"] >= 25
    assert all(len(splits) == 1 for splits in family_splits.values())


def test_build_generation_tasks_requires_complete_pilot_review() -> None:
    review = _review()
    review["reviewed_record_ids"] = ["pilot-1"]

    with pytest.raises(ValueError, match="复核范围不完整"):
        build_generation_tasks(_config(), pilot_rows=_pilot(), pilot_review=review)


def test_build_generation_tasks_rejects_inconsistent_target() -> None:
    config = deepcopy(_config())
    config["target_task_count"] = 21

    with pytest.raises(ValueError, match="target_task_count"):
        build_generation_tasks(config, pilot_rows=_pilot(), pilot_review=_review())
