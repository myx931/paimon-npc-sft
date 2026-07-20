"""校验新开发探针与固定评估集、最终训练数据之间的隔离。"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import normalize_text
from paimon_sft.inspection import JsonObject


def validate_development_probes(
    probes: Sequence[Mapping[str, Any]], *, protected_prompts: Sequence[str]
) -> JsonObject:
    """开发探针必须唯一且与训练/固定测试 prompt 精确隔离。"""

    if not probes:
        raise ValueError("开发探针不能为空")
    ids: set[str] = set()
    sources: set[str] = set()
    prompts: set[str] = set()
    protected = {normalize_text(prompt) for prompt in protected_prompts}
    overlaps: list[str] = []
    for index, row in enumerate(probes, start=1):
        for field in ("probe_id", "category", "prompt", "source_id", "source_url", "source_version"):
            if not isinstance(row.get(field), str) or not str(row[field]).strip():
                raise ValueError(f"开发探针第 {index} 条缺少 {field}")
        probe_id = str(row["probe_id"])
        source_id = str(row["source_id"])
        prompt = normalize_text(str(row["prompt"]))
        if probe_id in ids or source_id in sources or prompt in prompts:
            raise ValueError("开发探针 ID、source_id 或 prompt 重复")
        ids.add(probe_id)
        sources.add(source_id)
        prompts.add(prompt)
        if prompt in protected:
            overlaps.append(probe_id)
        annotation = row.get("ai_annotation")
        if not isinstance(annotation, Mapping) or not all(
            isinstance(annotation.get(field), str) and str(annotation[field]).strip()
            for field in ("tool", "model", "prompt_version", "annotated_at", "human_review_status", "content_origin")
        ):
            raise ValueError(f"{probe_id}: AI 标记元数据不完整")
    return {
        "schema_version": "1.0",
        "probe_count": len(probes),
        "exact_prompt_overlap_count": len(overlaps),
        "overlap_probe_ids": overlaps,
        "passed": not overlaps,
    }


def _load_jsonl(path: Path) -> list[JsonObject]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-set", type=Path, default=Path("data/fixtures/development_probes_v2.jsonl"))
    parser.add_argument("--eval-set", type=Path, default=Path("data/fixtures/eval_questions_v1.jsonl"))
    parser.add_argument("--training-data", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("reports/development_probe_v2_validation.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    protected = [str(row["prompt"]) for row in _load_jsonl(args.eval_set)]
    for path in args.training_data:
        protected.extend(str(row["instruction"]) for row in _load_jsonl(path))
    report = validate_development_probes(_load_jsonl(args.probe_set), protected_prompts=protected)
    report["business_outputs_written"] = not args.dry_run
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if not report["passed"]:
        raise ValueError("开发探针与训练或固定评估题重合")
    if args.dry_run:
        return 0
    if args.output.exists() and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
