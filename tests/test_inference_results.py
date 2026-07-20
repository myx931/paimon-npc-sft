"""推理结果转换测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paimon_sft.eval_results import file_sha256, load_json, load_jsonl
from paimon_sft.inference_results import format_swift_results, main

EVAL_PATH = Path("data/fixtures/eval_questions_v1.jsonl")
CONFIG_PATH = Path("configs/eval_generation_v1.json")


def _raw_record(prompt: str, response: str = "<think>\n\n</think>\n\n派蒙来啦！") -> dict[str, object]:
    return {
        "response": response,
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        "dataset": "data/fixtures/eval_questions_v1.jsonl",
    }


def test_format_swift_results_reconnects_provenance_and_strips_empty_think() -> None:
    question = load_jsonl(EVAL_PATH)[0]
    rows = format_swift_results(
        raw_records=[_raw_record(str(question["prompt"]))],
        eval_records=load_jsonl(EVAL_PATH),
        generation_config=load_json(CONFIG_PATH),
        generation_config_sha256=file_sha256(CONFIG_PATH),
        condition="before",
        run_id="before-test",
    )

    assert rows[0]["question_id"] == question["question_id"]
    assert rows[0]["response"] == "派蒙来啦！"
    assert rows[0]["source_id"] == question["source_id"]
    assert rows[0]["adapter_id"] is None
    assert rows[0]["inference_metadata"]["empty_think_prefix_removed"] is True


def test_format_swift_results_rejects_unknown_prompt() -> None:
    with pytest.raises(ValueError, match="不属于固定评估集"):
        format_swift_results(
            raw_records=[_raw_record("未知题目")],
            eval_records=load_jsonl(EVAL_PATH),
            generation_config=load_json(CONFIG_PATH),
            generation_config_sha256=file_sha256(CONFIG_PATH),
            condition="before",
            run_id="before-test",
        )


def test_format_cli_dry_run_writes_nothing(tmp_path: Path) -> None:
    question = load_jsonl(EVAL_PATH)[0]
    raw_path = tmp_path / "raw.jsonl"
    raw_path.write_text(
        json.dumps(_raw_record(str(question["prompt"])), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "before.jsonl"

    assert (
        main(
            [
                "--raw-input",
                str(raw_path),
                "--eval-set",
                str(EVAL_PATH),
                "--generation-config",
                str(CONFIG_PATH),
                "--condition",
                "before",
                "--run-id",
                "before-test",
                "--output",
                str(output_path),
                "--dry-run",
            ]
        )
        == 0
    )
    assert not output_path.exists()
