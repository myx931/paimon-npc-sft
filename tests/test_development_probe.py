"""开发探针隔离测试。"""

from paimon_sft.development_probe import validate_development_probes


def _probe(prompt: str = "新的开发问题") -> dict[str, object]:
    return {
        "probe_id": "p1",
        "category": "groundedness",
        "prompt": prompt,
        "source_id": "source-p1",
        "source_url": "fixture://probe/p1",
        "source_version": "1.0",
        "ai_annotation": {
            "tool": "fixture",
            "model": "fixture",
            "prompt_version": "fixture",
            "annotated_at": "2026-07-20T00:00:00Z",
            "human_review_status": "not_reviewed",
            "content_origin": "synthetic_ai_fixture",
        },
    }


def test_validate_development_probes_detects_exact_overlap() -> None:
    report = validate_development_probes([_probe()], protected_prompts=["训练问题"])
    assert report["passed"] is True

    overlap = validate_development_probes([_probe("训练问题")], protected_prompts=["训练问题"])
    assert overlap["passed"] is False
