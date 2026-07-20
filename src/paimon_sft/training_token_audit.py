"""使用本地 tokenizer 审计最终训练数据的 chat-template 精确长度。"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES
from paimon_sft.inspection import JsonObject


def summarize_token_lengths(
    items: Sequence[tuple[str, str, int]], *, maximum: int
) -> JsonObject:
    """汇总 split、component 和超限 ID；输入长度由真实 tokenizer 计算。"""

    values = [length for _, _, length in items]
    over = [record_id for record_id, _, length in items if length > maximum]
    return {
        "schema_version": "1.0",
        "method": "qwen_chat_template_exact",
        "record_count": len(items),
        "maximum_allowed_tokens": maximum,
        "token_stats": {
            "min": min(values, default=0),
            "mean": round(sum(values) / len(values), 3) if values else 0.0,
            "max": max(values, default=0),
            "total": sum(values),
        },
        "component_counts": dict(sorted(Counter(component for _, component, _ in items).items())),
        "over_limit_count": len(over),
        "over_limit_record_ids": sorted(over),
        "passed": bool(items) and not over,
    }


def _load_jsonl(path: Path) -> list[JsonObject]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/paimon_mixed_v3"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(".cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc"),
    )
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("reports/paimon_mixed_v3_token_audit.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    items: list[tuple[str, str, int]] = []
    split_counts: Counter[str] = Counter()
    for split in SPLIT_NAMES:
        for row in _load_jsonl(args.input_dir / f"{split}.jsonl"):
            encoded = tokenizer.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=False, enable_thinking=False
            )
            input_ids = encoded.get("input_ids") if isinstance(encoded, Mapping) else encoded
            if not isinstance(input_ids, Sequence):
                raise TypeError(f"{row.get('record_id')}: tokenizer 未返回 input_ids")
            metadata = row.get("mix_metadata")
            component = str(metadata.get("component", "unknown")) if isinstance(metadata, Mapping) else "unknown"
            items.append((str(row["record_id"]), component, len(input_ids)))
            split_counts[split] += 1
    report = summarize_token_lengths(items, maximum=args.max_length)
    report["split_record_counts"] = dict(sorted(split_counts.items()))
    report["tokenizer_path"] = args.tokenizer.as_posix()
    report["business_outputs_written"] = not args.dry_run
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if not report["passed"]:
        raise ValueError("最终混合数据存在 token 超限")
    if args.dry_run:
        return 0
    if args.output.exists() and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
