"""Round 3 桥接数据契约和场景隔离测试。"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest

from paimon_sft.bridge_data import build_bridge_pilot


def _config() -> dict[str, object]:
    return {
        "iteration_id": "fixture-bridge-v1",
        "system_prompt": "你是派蒙。请直接且完整地回答。",
        "minimum_instruction_characters": 10,
        "minimum_response_characters": 25,
        "maximum_response_characters": 180,
        "near_duplicate_ngram_size": 4,
        "near_duplicate_threshold": 0.72,
        "split_ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "allowed_categories": ["planning", "safety_boundary"],
        "required_ai_annotation_fields": [
            "tool",
            "model",
            "prompt_version",
            "annotated_at",
            "human_review_status",
            "content_origin",
        ],
    }


def _row(index: int, family: str, *, category: str = "planning") -> dict[str, object]:
    instruction = f"请帮我制定一个清晰又稳妥的行动计划，这是场景{index}"
    response = f"先确认目标和时间，再把任务拆成几个小步骤。每完成一步就检查结果，还要为意外情况留出余量。这是建议{index}。"
    return {
        "record_id": f"bridge-{index}",
        "scenario_id": f"scenario-{index}",
        "scenario_family": family,
        "category": category,
        "instruction": instruction,
        "response": response,
        "expected_traits": ["直接回答", "可执行"],
        "risk_tags": [],
        "source_id": f"bridge-family-{family}",
        "source_url": f"fixture://bridge/{index}",
        "source_version": "1.0",
        "ai_annotation": {
            "tool": "fixture",
            "model": "fixture-model",
            "prompt_version": "fixture-v1",
            "annotated_at": "2026-07-20T00:00:00Z",
            "human_review_status": "not_reviewed",
            "content_origin": "synthetic_ai",
        },
    }


def _rows() -> list[dict[str, object]]:
    return [_row(index, f"family-{index // 2}") for index in range(10)]


def test_build_bridge_pilot_groups_families_and_preserves_metadata() -> None:
    output, report = build_bridge_pilot(
        _rows(), config=_config(), protected_prompts=[]
    )

    assert report["passed"] is True
    assert report["output_record_count"] == 10
    assert report["leakage_check"]["passed"] is True
    family_splits: dict[str, set[str]] = {}
    for split, rows in output.items():
        for row in rows:
            family_splits.setdefault(str(row["scenario_family"]), set()).add(split)
            assert row["messages"][0]["content"] == _config()["system_prompt"]
            assert row["ai_annotation"]["content_origin"] == "synthetic_ai"
    assert all(len(splits) == 1 for splits in family_splits.values())


def test_build_bridge_pilot_rejects_short_or_filler_response() -> None:
    rows = _rows()
    rows[0]["response"] = "唉..."

    with pytest.raises(ValueError, match="response 长度"):
        build_bridge_pilot(rows, config=_config(), protected_prompts=[])


def test_build_bridge_pilot_does_not_treat_scale_zeros_as_repetition() -> None:
    rows = _rows()
    rows[0]["response"] = "比例尺1:50000表示图上一厘米对应实地五百米，换算后再规划路线就好。"

    output, report = build_bridge_pilot(rows, config=_config(), protected_prompts=[])

    assert report["passed"] is True
    assert sum(len(split_rows) for split_rows in output.values()) == 10


def test_build_bridge_pilot_rejects_protected_prompt_overlap() -> None:
    rows = _rows()
    protected = str(rows[0]["instruction"])

    with pytest.raises(ValueError, match="受保护题精确重合"):
        build_bridge_pilot(
            rows,
            config=_config(),
            protected_prompts=[("fixture://protected", protected)],
        )


def test_build_bridge_pilot_requires_complete_ai_provenance() -> None:
    rows = deepcopy(_rows())
    del rows[0]["ai_annotation"]["prompt_version"]

    with pytest.raises(ValueError, match="AI 生成元数据不完整"):
        build_bridge_pilot(rows, config=_config(), protected_prompts=[])


def test_bridge_pilot_script_dry_run_works_without_editable_install() -> None:
    project_root = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, "scripts/build_bridge_pilot.py", "--dry-run"],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert '"business_outputs_written": false' in result.stdout
