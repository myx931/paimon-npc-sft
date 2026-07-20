"""确定性构建桥接语料与游戏原句的 Round 3 混合数据集。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES, check_leakage
from paimon_sft.inspection import JsonObject


def _content_key(row: Mapping[str, Any]) -> str:
    payload = json.dumps(
        [row.get("instruction", ""), row.get("response", "")],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stable_key(row: Mapping[str, Any], salt: str) -> str:
    return hashlib.sha256(f"{salt}:{row.get('record_id', '')}".encode()).hexdigest()


def _allocate(total: int, ratios: Mapping[str, Any]) -> dict[str, int]:
    values = {str(name): float(value) for name, value in ratios.items()}
    if abs(sum(values.values()) - 1.0) > 1e-9 or any(value < 0 for value in values.values()):
        raise ValueError("game_length_ratios 必须是和为 1 的非负比例")
    raw = {name: total * value for name, value in values.items()}
    result = {name: int(value) for name, value in raw.items()}
    remainder = total - sum(result.values())
    order = sorted(values, key=lambda name: (-(raw[name] - result[name]), name))
    for name in order[:remainder]:
        result[name] += 1
    return result


def _game_bucket(row: Mapping[str, Any]) -> str:
    metadata = row.get("iteration_metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{row.get('record_id')}: 游戏记录缺少 iteration_metadata")
    return str(metadata.get("target_length_bucket", ""))


def build_mixed_dataset(
    bridge_splits: Mapping[str, Sequence[Mapping[str, Any]]],
    game_splits: Mapping[str, Sequence[Mapping[str, Any]]],
    config: Mapping[str, Any],
) -> tuple[dict[str, list[JsonObject]], JsonObject]:
    """保留全部审查后桥接记录，并按 split/长度桶确定性抽取 1000 条游戏原句。"""

    system_prompt = str(config["system_prompt"]).strip()
    if not system_prompt:
        raise ValueError("system_prompt 不能为空")
    target_by_split = config["game_target_by_split"]
    ratios = config["game_length_ratios"]
    salt = str(config["selection_salt"])
    excluded_game_ids = {str(item) for item in config.get("excluded_game_record_ids", [])}
    output: dict[str, list[JsonObject]] = {split: [] for split in SPLIT_NAMES}
    component_counts: Counter[str] = Counter()
    game_bucket_counts: Counter[str] = Counter()
    seen_record_ids: set[str] = set()
    seen_content: set[str] = set()

    def add(row: Mapping[str, Any], *, component: str) -> None:
        record_id = str(row.get("record_id", ""))
        content = _content_key(row)
        if not record_id or record_id in seen_record_ids:
            raise ValueError(f"混合数据 record_id 为空或重复: {record_id}")
        if content in seen_content:
            raise ValueError(f"混合数据存在精确内容重复: {record_id}")
        split = str(row["split"])
        mixed = dict(row)
        messages = mixed.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{record_id}: messages 结构无效")
        mixed["messages"] = [dict(message) for message in messages]
        mixed["messages"][0] = {"role": "system", "content": system_prompt}
        mixed["mix_metadata"] = {
            "iteration_id": config["iteration_id"],
            "component": component,
            "system_prompt_version": "bridge-v1-explicit",
        }
        output[split].append(mixed)
        seen_record_ids.add(record_id)
        seen_content.add(content)
        component_counts[component] += 1

    for split in SPLIT_NAMES:
        for row in bridge_splits[split]:
            add(row, component="reviewed_bridge")

    for split in SPLIT_NAMES:
        target = int(target_by_split[split])
        bucket_targets = _allocate(target, ratios)
        available: dict[str, list[Mapping[str, Any]]] = {name: [] for name in ratios}
        for row in game_splits[split]:
            if str(row.get("record_id", "")) in excluded_game_ids:
                continue
            bucket = _game_bucket(row)
            if bucket in available and _content_key(row) not in seen_content:
                available[bucket].append(row)
        for bucket, count in bucket_targets.items():
            candidates = sorted(
                available[bucket], key=lambda row: _stable_key(row, f"{salt}:{split}:{bucket}")
            )
            if len(candidates) < count:
                raise ValueError(f"{split}/{bucket} 游戏原句不足: {len(candidates)} < {count}")
            for row in candidates[:count]:
                add(row, component="reviewed_game_dialogue")
                game_bucket_counts[bucket] += 1

    for split in SPLIT_NAMES:
        output[split].sort(key=lambda row: str(row["record_id"]))
    leakage = check_leakage(output)
    if not leakage["passed"]:
        raise ValueError("混合数据存在跨 split 泄漏")
    return output, {
        "schema_version": "1.0",
        "iteration_id": config["iteration_id"],
        "record_count": sum(len(rows) for rows in output.values()),
        "component_counts": dict(sorted(component_counts.items())),
        "game_length_bucket_counts": dict(sorted(game_bucket_counts.items())),
        "excluded_game_record_ids": sorted(excluded_game_ids),
        "split_record_counts": {split: len(rows) for split, rows in output.items()},
        "system_prompt": system_prompt,
        "leakage_check": leakage,
        "ready_for_training_preflight": True,
        "gpu_training_started": False,
    }


def _load_json(path: Path) -> JsonObject:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON object")
    return value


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
    parser.add_argument("--config", type=Path, default=Path("configs/mixed_dataset_v1.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    config = _load_json(args.config)
    bridge_dir = Path(str(config["bridge_input_dir"]))
    game_dir = Path(str(config["game_input_dir"]))
    bridge = {split: _load_jsonl(bridge_dir / f"{split}.jsonl") for split in SPLIT_NAMES}
    game = {split: _load_jsonl(game_dir / f"{split}.jsonl") for split in SPLIT_NAMES}
    output, report = build_mixed_dataset(bridge, game, config)
    report["business_outputs_written"] = not args.dry_run
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    output_dir = Path(str(config["output_dir"]))
    report_path = Path(str(config["report_path"]))
    targets = [output_dir / f"{split}.jsonl" for split in SPLIT_NAMES] + [report_path]
    existing = [path for path in targets if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    for split in SPLIT_NAMES:
        _write_jsonl(output_dir / f"{split}.jsonl", output[split])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
