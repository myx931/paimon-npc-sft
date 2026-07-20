"""审计桥接语料的 token 成本代理和派蒙风格信号。"""

from __future__ import annotations

import argparse
import json
import math
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.inspection import JsonObject


def conservative_token_proxy(text: str) -> int:
    """无 tokenizer 依赖的保守代理；不能冒充真实 Qwen token 数。"""

    count = 0
    latin_run = 0
    for char in text:
        if char.isspace():
            if latin_run:
                count += math.ceil(latin_run / 4)
                latin_run = 0
            continue
        if char.isascii() and char.isalnum():
            latin_run += 1
            continue
        if latin_run:
            count += math.ceil(latin_run / 4)
            latin_run = 0
        category = unicodedata.category(char)
        count += 1 if category[0] in {"L", "M", "N", "P", "S"} else 0
    if latin_run:
        count += math.ceil(latin_run / 4)
    return count


def _stats(values: Sequence[int]) -> JsonObject:
    if not values:
        return {"count": 0, "total": 0, "min": 0, "mean": 0.0, "max": 0}
    return {
        "count": len(values),
        "total": sum(values),
        "min": min(values),
        "mean": round(sum(values) / len(values), 3),
        "max": max(values),
    }


def audit_bridge_quality(
    rows: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    *,
    token_counter: Callable[[str], int] | None = None,
    sample_counter: Callable[[Sequence[Mapping[str, str]]], int] | None = None,
) -> JsonObject:
    """输出成本和风格审计；低口癖不等价于角色失败，只进入抽检队列。"""

    token_config = config["token_budget"]
    style_config = config["paimon_style"]
    markers = [str(item) for item in style_config["natural_markers"]]
    forbidden = [str(item) for item in style_config["forbidden_phrases"]]
    response_tokens: list[int] = []
    sample_tokens: list[int] = []
    response_chars: list[int] = []
    marker_rows = 0
    low_style_ids: list[str] = []
    forbidden_hits: list[JsonObject] = []
    exclamation_violations: list[str] = []
    openings: Counter[str] = Counter()
    bucket_response_tokens: dict[str, list[int]] = defaultdict(list)
    category_marker_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()

    for row in rows:
        record_id = str(row["record_id"])
        instruction = str(row["instruction"])
        response = str(row["response"])
        messages = row.get("messages")
        system = ""
        if isinstance(messages, list) and messages and isinstance(messages[0], Mapping):
            system = str(messages[0].get("content", ""))
        response_count = (
            token_counter(response) if token_counter is not None else conservative_token_proxy(response)
        )
        if sample_counter is not None and isinstance(messages, list):
            total_count = sample_counter(messages)
        else:
            total_count = conservative_token_proxy(system) + conservative_token_proxy(instruction) + response_count + 12
        response_tokens.append(response_count)
        sample_tokens.append(total_count)
        response_chars.append(len(response))
        bucket_response_tokens[str(row["target_length_bucket"])].append(response_count)
        category = str(row["category"])
        category_counts[category] += 1
        found_markers = [marker for marker in markers if marker in response]
        if found_markers:
            marker_rows += 1
            category_marker_counts[category] += 1
        else:
            low_style_ids.append(record_id)
        for phrase in forbidden:
            if phrase in response:
                forbidden_hits.append({"record_id": record_id, "phrase": phrase})
        if response.count("!") + response.count("！") > int(style_config["maximum_exclamations_per_response"]):
            exclamation_violations.append(record_id)
        openings[response[:6]] += 1

    marker_coverage = marker_rows / len(rows) if rows else 0.0
    maximum_opening_count = max(openings.values(), default=0)
    maximum_opening_ratio = maximum_opening_count / len(rows) if rows else 0.0
    projected_counts = token_config["projected_length_counts"]
    projected_response_tokens = 0
    missing_buckets: list[str] = []
    for bucket, target in projected_counts.items():
        values = bucket_response_tokens.get(str(bucket), [])
        if not values:
            missing_buckets.append(str(bucket))
            continue
        projected_response_tokens += round(sum(values) / len(values) * int(target))
    mean_non_response_tokens = (
        sum(sample - response for sample, response in zip(sample_tokens, response_tokens, strict=True))
        / len(rows)
        if rows
        else 0.0
    )
    projected_full_sample_tokens = projected_response_tokens + round(
        mean_non_response_tokens * int(token_config["projected_bridge_records"])
    )

    token_passed = (
        max(response_tokens, default=0) <= int(token_config["max_response_proxy_tokens"])
        and max(sample_tokens, default=0) <= int(token_config["max_sample_proxy_tokens"])
        and not missing_buckets
    )
    style_passed = (
        marker_coverage >= float(style_config["minimum_marker_coverage"])
        and not forbidden_hits
        and not exclamation_violations
        and maximum_opening_ratio <= float(style_config["maximum_same_opening_ratio"])
    )
    return {
        "schema_version": "1.0",
        "record_count": len(rows),
        "passed": token_passed and style_passed,
        "token_audit": {
            "method": "qwen_chat_template_exact" if token_counter is not None else token_config["method"],
            "is_exact_tokenizer_count": token_counter is not None,
            "exact_tokenizer_path": token_config["exact_tokenizer_path"],
            "exact_count_required_before_training": token_config["exact_count_required_before_training"],
            "response_characters": _stats(response_chars),
            "response_proxy_tokens": _stats(response_tokens),
            "full_sample_proxy_tokens": _stats(sample_tokens),
            "projected_2000_response_proxy_tokens": projected_response_tokens,
            "projected_2000_full_sample_proxy_tokens": projected_full_sample_tokens,
            "missing_length_buckets": missing_buckets,
            "passed": token_passed,
        },
        "paimon_style_audit": {
            "marker_coverage": round(marker_coverage, 4),
            "minimum_marker_coverage": style_config["minimum_marker_coverage"],
            "low_style_signal_record_ids": sorted(low_style_ids),
            "category_marker_coverage": {
                category: round(category_marker_counts[category] / count, 4)
                for category, count in sorted(category_counts.items())
            },
            "forbidden_phrase_hits": forbidden_hits,
            "exclamation_violations": sorted(exclamation_violations),
            "maximum_same_opening_ratio": round(maximum_opening_ratio, 4),
            "passed": style_passed,
            "interpretation": "口语标记只用于发现公文腔，不以强塞口癖替代语义角色审查",
        },
        "ready_for_training": False,
    }


def _load_json(path: Path) -> JsonObject:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON object")
    return value


def _load_jsonl(path: Path) -> list[JsonObject]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        nargs="+",
        default=[Path("data/interim/bridge_generated_candidates_batch_001.jsonl")],
    )
    parser.add_argument("--config", type=Path, default=Path("configs/bridge_quality_v1.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/bridge_batch_001_quality.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--exact-tokenizer", action="store_true")
    args = parser.parse_args(argv)
    config = _load_json(args.config)
    token_counter: Callable[[str], int] | None = None
    sample_counter: Callable[[Sequence[Mapping[str, str]]], int] | None = None
    if args.exact_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            Path(str(config["token_budget"]["exact_tokenizer_path"])), local_files_only=True
        )

        def count_text(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        def count_sample(messages: Sequence[Mapping[str, str]]) -> int:
            tokens = tokenizer.apply_chat_template(
                list(messages), tokenize=True, add_generation_prompt=False, enable_thinking=False
            )
            # Qwen tokenizer 返回 BatchEncoding；长度应取 input_ids，而不是字段数量。
            if isinstance(tokens, Mapping):
                input_ids = tokens.get("input_ids")
                if not isinstance(input_ids, Sequence):
                    raise TypeError("chat template 缺少 input_ids")
                return len(input_ids)
            return len(tokens)

        token_counter = count_text
        sample_counter = count_sample
    report = audit_bridge_quality(
        [row for path in args.input for row in _load_jsonl(path)],
        config,
        token_counter=token_counter,
        sample_counter=sample_counter,
    )
    report["business_outputs_written"] = not args.dry_run
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if not report["passed"]:
        raise ValueError("bridge token/派蒙风格质量门禁失败")
    if args.dry_run:
        return 0
    if args.output.exists() and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(f"{rendered}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
