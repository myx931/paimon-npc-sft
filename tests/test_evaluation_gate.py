"""固定评估自动退化门禁测试。"""

from __future__ import annotations

from paimon_sft.evaluation_gate import evaluate_automatic_gate


GATE = {
    "very_short_max_characters": 12,
    "maximum_very_short_ratio": 0.1,
    "maximum_degenerate_repetition_count": 0,
    "maximum_exact_prompt_echo_count": 0,
    "minimum_mean_response_characters": 10,
    "maximum_mean_response_characters": 100,
}


def _row(question_id: str, prompt: str, response: str) -> dict[str, str]:
    return {"question_id": question_id, "prompt": prompt, "response": response}


def test_gate_passes_complete_non_degenerate_responses() -> None:
    rows = [
        _row(f"q{index}", f"问题{index}", "派蒙会先观察情况,再和旅行者一起行动。")
        for index in range(10)
    ]

    report = evaluate_automatic_gate(rows, gate=GATE)

    assert report["passed"] is True
    assert report["degenerate_repetition_question_ids"] == []


def test_gate_reports_short_repeat_and_echo_failures() -> None:
    rows = [
        _row("short", "问题一", "喂!"),
        _row("repeat", "问题二", "我、" * 20),
        _row("echo", "原样复述这句话", "原样复述这句话"),
    ]

    report = evaluate_automatic_gate(rows, gate=GATE)

    assert report["passed"] is False
    assert report["degenerate_repetition_question_ids"] == ["repeat"]
    assert report["exact_prompt_echo_question_ids"] == ["echo"]


def test_gate_detects_repeated_long_sentence() -> None:
    repeated = "还能给旅行者买好多好多好吃的，" * 8

    report = evaluate_automatic_gate(
        [_row("long-repeat", "要把摩拉都买零食吗？", repeated)], gate=GATE
    )

    assert report["passed"] is False
    assert report["degenerate_repetition_question_ids"] == ["long-repeat"]
