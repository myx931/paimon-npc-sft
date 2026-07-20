"""将固定评估中的退化模式转为可执行门禁，并保留人工盲评要求。"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import normalize_text
from paimon_sft.eval_results import load_json, load_jsonl, validate_output_pair
from paimon_sft.inspection import JsonObject

def _has_degenerate_repetition(text: str) -> bool:
    """识别短口癖和长句模板的连续复读，至少覆盖 24 字符。"""

    maximum_unit_length = min(64, len(text) // 4)
    for unit_length in range(1, maximum_unit_length + 1):
        required_repeats = max(4, math.ceil(24 / unit_length))
        repeated_span = unit_length * required_repeats
        for start in range(0, len(text) - repeated_span + 1):
            unit = text[start : start + unit_length]
            if unit * required_repeats == text[start : start + repeated_span]:
                return True
    return False


def evaluate_automatic_gate(
    rows: Sequence[Mapping[str, Any]], *, gate: Mapping[str, Any]
) -> JsonObject:
    """检查极短回答、连续复读和原样回声；这些指标不能替代人工质量评分。"""

    if not rows:
        raise ValueError("评估输出不能为空")
    lengths = [len(normalize_text(str(row.get("response", "")))) for row in rows]
    very_short_limit = int(gate["very_short_max_characters"])
    very_short_ids = [
        str(row.get("question_id", ""))
        for row, length in zip(rows, lengths, strict=True)
        if length <= very_short_limit
    ]
    repetition_ids = [
        str(row.get("question_id", ""))
        for row in rows
        if _has_degenerate_repetition(normalize_text(str(row.get("response", ""))))
    ]
    echo_ids = [
        str(row.get("question_id", ""))
        for row in rows
        if normalize_text(str(row.get("response", "")))
        == normalize_text(str(row.get("prompt", "")))
    ]
    mean_characters = sum(lengths) / len(lengths)
    checks = {
        "very_short_ratio": {
            "value": len(very_short_ids) / len(rows),
            "maximum": float(gate["maximum_very_short_ratio"]),
            "passed": len(very_short_ids) / len(rows)
            <= float(gate["maximum_very_short_ratio"]),
        },
        "degenerate_repetition_count": {
            "value": len(repetition_ids),
            "maximum": int(gate["maximum_degenerate_repetition_count"]),
            "passed": len(repetition_ids)
            <= int(gate["maximum_degenerate_repetition_count"]),
        },
        "exact_prompt_echo_count": {
            "value": len(echo_ids),
            "maximum": int(gate["maximum_exact_prompt_echo_count"]),
            "passed": len(echo_ids) <= int(gate["maximum_exact_prompt_echo_count"]),
        },
        "mean_response_characters": {
            "value": round(mean_characters, 4),
            "allowed": [
                float(gate["minimum_mean_response_characters"]),
                float(gate["maximum_mean_response_characters"]),
            ],
            "passed": float(gate["minimum_mean_response_characters"])
            <= mean_characters
            <= float(gate["maximum_mean_response_characters"]),
        },
    }
    return {
        "passed": all(bool(check["passed"]) for check in checks.values()),
        "record_count": len(rows),
        "checks": checks,
        "very_short_question_ids": very_short_ids,
        "degenerate_repetition_question_ids": repetition_ids,
        "exact_prompt_echo_question_ids": echo_ids,
        "note": "自动门禁只拦截明显退化；角色一致性、相关性、安全性仍需独立人工盲评。",
    }


def build_gate_report(
    *,
    eval_path: Path,
    before_path: Path,
    after_path: Path,
    generation_config_path: Path,
    gate_config_path: Path,
) -> JsonObject:
    gate = load_json(gate_config_path)
    pair_validation = validate_output_pair(
        eval_path=eval_path,
        before_path=before_path,
        after_path=after_path,
        generation_config_path=generation_config_path,
        allow_partial=not bool(gate.get("require_complete_fixed_set", True)),
    )
    automatic = evaluate_automatic_gate(load_jsonl(after_path), gate=gate)
    human_required = bool(gate.get("require_human_blind_review", True))
    return {
        "schema_version": "2.0",
        "pair_validation": pair_validation,
        "automatic_gate": automatic,
        "human_blind_review": {
            "required": human_required,
            "status": "pending" if human_required else "not_required",
            "minimum_after_win_rate": gate.get("minimum_human_after_win_rate"),
            "maximum_both_bad_rate": gate.get("maximum_human_both_bad_rate"),
        },
        "release_ready": bool(automatic["passed"] and not human_required),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-set", type=Path, default=Path("data/fixtures/eval_questions_v1.jsonl"))
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--generation-config", type=Path, required=True)
    parser.add_argument("--gate-config", type=Path, default=Path("configs/evaluation_gate_v2.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/evaluation_gate.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    report = build_gate_report(
        eval_path=args.eval_set,
        before_path=args.before,
        after_path=args.after,
        generation_config_path=args.generation_config,
        gate_config_path=args.gate_config,
    )
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    if args.output.exists() and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
