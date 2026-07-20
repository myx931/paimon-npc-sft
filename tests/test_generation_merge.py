"""桥接生成合并与去重测试。"""

from paimon_sft.generation_merge import merge_unique_generations


def _row(task_id: str, instruction: str, response: str) -> dict[str, str]:
    return {"task_id": task_id, "instruction": instruction, "response": response}


def test_merge_unique_generations_prefers_earlier_batch() -> None:
    first = [_row("manual", "同一个问题", "人工回答")]
    second = [
        _row("generated-1", "同一个问题", "生成回答"),
        _row("generated-2", "另一个问题", "人工回答"),
        _row("generated-3", "第三个问题", "第三个回答"),
    ]

    kept, rejected = merge_unique_generations([first, second])

    assert [row["task_id"] for row in kept] == ["manual", "generated-3"]
    assert [row["task_id"] for row in rejected] == ["generated-1", "generated-2"]
    assert rejected[0]["reasons"] == ["duplicate_instruction"]
