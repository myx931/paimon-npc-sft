"""DeepSeek 批量生成请求构造测试；不访问网络。"""

from pathlib import Path

from paimon_sft.deepseek_generation import _build_batch_prompt, _load_env_key, _ordered_tasks


def _task(task_id: str, category: str, variant: int) -> dict[str, object]:
    return {
        "task_id": task_id,
        "category": category,
        "scenario_family": f"r3_{category}_01",
        "scenario_seed": "测试场景",
        "variant_index": variant,
        "target_response_characters": {"min": 25, "max": 50},
        "expected_traits": ["直接回答"],
        "risk_tags": [],
    }


def test_ordered_tasks_interleaves_by_variant_before_category() -> None:
    tasks = [_task("b2", "planning", 2), _task("a1", "clarification", 1), _task("b1", "planning", 1)]

    assert [row["task_id"] for row in _ordered_tasks(tasks)] == ["a1", "b1", "b2"]


def test_batch_prompt_contains_exact_ids_and_character_limits() -> None:
    task = _task("task-1", "planning", 1)
    prompt = _build_batch_prompt([task], {})

    assert '"task_id": "task-1"' in prompt
    assert '"min": 25' in prompt
    assert "不能称呼用户为主人" in prompt
    assert '"variation_hint": "直接提出请求"' in prompt
    assert "严禁原样复制scenario_seed" in prompt


def test_batch_prompt_rotates_variation_hint_between_attempts() -> None:
    task = _task("task-1", "planning", 1)

    first = _build_batch_prompt([task], {}, attempt=0)
    retry = _build_batch_prompt([task], {}, attempt=1)

    assert '"variation_hint": "直接提出请求"' in first
    assert '"variation_hint": "希望得到简短结论"' in retry


def test_load_env_key_injects_only_requested_key(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("IGNORED=value\nDEEPSEEK_API_KEY='fixture-secret'\n", encoding="utf-8")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("IGNORED", raising=False)

    assert _load_env_key(env_file, "DEEPSEEK_API_KEY") is True
    import os

    assert os.environ["DEEPSEEK_API_KEY"] == "fixture-secret"
    assert "IGNORED" not in os.environ
