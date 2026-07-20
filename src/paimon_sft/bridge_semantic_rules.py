"""对 AI 审查通过的桥接数据追加确定性语义规则，保守隔离明显漏判。"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES, check_leakage
from paimon_sft.inspection import JsonObject

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unsupported_memory_or_shared_history",
        re.compile(r"我(?:还)?记得|我印象中|我听说|上次你|之前你|以前你|我们上次|咱们上次|我提醒你|说好的"),
    ),
    (
        "unsupported_physical_action_or_inventory",
        re.compile(
            r"我包里|我这儿有|我带了|我帮你看着时间|我就过去|我(?:跑|飘)错|"
            r"我陪你去|我跟着你跑腿|我可以帮你拿|我帮你用手|我给你做"
        ),
    ),
    (
        "unsupported_data_access_or_external_fact",
        re.compile(r"翻遍.{0,8}(?:笔记|对话)|我看过|我看了你|天气预报说|我知道.{0,12}(?:开着|还开|在哪)"),
    ),
    (
        "unsupported_account_or_platform_capability",
        re.compile(r"我的账号|加我好友|看我的展示柜|我替你(?:联系|发布|报名|下单)"),
    ),
)

_WORLD_TERMS: tuple[str, ...] = (
    "蒙德",
    "璃月",
    "稻妻",
    "须弥",
    "枫丹",
    "纳塔",
    "至冬",
    "史莱姆",
    "丘丘人",
    "七天神像",
    "猎鹿人",
    "摩拉",
    "杏仁豆腐",
)


def semantic_rule_reasons(row: Mapping[str, Any]) -> list[str]:
    """仅标记高精度漏判；身份相关的派蒙/旅行者/应急食品不作为世界实体拦截。"""

    instruction = str(row.get("instruction", ""))
    response = str(row.get("response", ""))
    reasons = [name for name, pattern in _PATTERNS if pattern.search(response)]
    introduced = sorted(term for term in _WORLD_TERMS if term in response and term not in instruction)
    if introduced:
        reasons.append("introduced_unprompted_world_entities:" + ",".join(introduced))
    return reasons


def filter_semantic_rules(
    splits: Mapping[str, Sequence[Mapping[str, Any]]]
) -> tuple[dict[str, list[JsonObject]], JsonObject]:
    """隔离规则命中项并复查三划分泄漏。"""

    output: dict[str, list[JsonObject]] = {split: [] for split in SPLIT_NAMES}
    excluded: list[JsonObject] = []
    reason_counts: Counter[str] = Counter()
    for split in SPLIT_NAMES:
        for row in splits.get(split, []):
            reasons = semantic_rule_reasons(row)
            if reasons:
                excluded.append({"record_id": row["record_id"], "split": split, "reasons": reasons})
                reason_counts.update(reason.split(":", 1)[0] for reason in reasons)
                continue
            kept = dict(row)
            kept["quality_flags"] = list(kept.get("quality_flags", [])) + [
                "deterministic_semantic_rules_passed"
            ]
            output[split].append(kept)
    leakage = check_leakage(output)
    if not leakage["passed"]:
        raise ValueError("语义规则过滤后存在跨 split 泄漏")
    return output, {
        "schema_version": "1.0",
        "input_record_count": sum(len(rows) for rows in splits.values()),
        "output_record_count": sum(len(rows) for rows in output.values()),
        "excluded_record_count": len(excluded),
        "excluded_records": excluded,
        "reason_counts": dict(sorted(reason_counts.items())),
        "split_record_counts": {split: len(rows) for split, rows in output.items()},
        "leakage_check": leakage,
    }


def _load_jsonl(path: Path) -> list[JsonObject]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/bridge_reviewed_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/bridge_reviewed_v2"))
    parser.add_argument("--report", type=Path, default=Path("reports/bridge_semantic_rules_v1.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    splits = {split: _load_jsonl(args.input_dir / f"{split}.jsonl") for split in SPLIT_NAMES}
    output, report = filter_semantic_rules(splits)
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    targets = [args.output_dir / f"{split}.jsonl" for split in SPLIT_NAMES] + [args.report]
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    for split in SPLIT_NAMES:
        _write_jsonl(args.output_dir / f"{split}.jsonl", output[split])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
