"""Round 3 桥接语料扩量任务规划；只生成任务，不生成训练回答。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import SPLIT_NAMES
from paimon_sft.inspection import JsonObject


def _load_json(path: Path) -> JsonObject:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON object")
    return {str(key): item for key, item in value.items()}


def _load_jsonl(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 必须是 JSON object")
            rows.append({str(key): item for key, item in value.items()})
    return rows


def _allocate(total: int, ratios: Mapping[str, Any], names: Sequence[str]) -> dict[str, int]:
    values = {name: float(ratios[name]) for name in names}
    if total <= 0 or any(value < 0 for value in values.values()):
        raise ValueError("配额和比例必须为正数")
    if abs(sum(values.values()) - 1.0) > 1e-9:
        raise ValueError("比例之和必须为 1")
    raw = {name: total * values[name] for name in names}
    result = {name: int(raw[name]) for name in names}
    remainder = total - sum(result.values())
    order = sorted(names, key=lambda name: (-(raw[name] - result[name]), name))
    for name in order[:remainder]:
        result[name] += 1
    return result


def _balanced_family_counts(total: int, families: Sequence[str]) -> dict[str, int]:
    if not families:
        raise ValueError("每个类别至少需要一个 scenario seed")
    base, remainder = divmod(total, len(families))
    if base == 0:
        raise ValueError("类别目标数不得小于场景族数量")
    return {
        family: base + (1 if index < remainder else 0)
        for index, family in enumerate(families)
    }


def _split_families(families: Sequence[str], ratios: Mapping[str, Any]) -> dict[str, str]:
    counts = _allocate(len(families), ratios, SPLIT_NAMES)
    ordered = sorted(
        families,
        key=lambda family: hashlib.sha256(f"bridge-scale-v1:{family}".encode()).hexdigest(),
    )
    result: dict[str, str] = {}
    offset = 0
    for split in SPLIT_NAMES:
        for family in ordered[offset : offset + counts[split]]:
            result[family] = split
        offset += counts[split]
    return result


def _validate_pilot_review(
    pilot_rows: Sequence[Mapping[str, Any]], review: Mapping[str, Any]
) -> None:
    pilot_ids = {str(row.get("record_id", "")) for row in pilot_rows}
    reviewed_ids_value = review.get("reviewed_record_ids")
    if not isinstance(reviewed_ids_value, list):
        raise ValueError("pilot 人工复核缺少 reviewed_record_ids")
    reviewed_ids = {str(item) for item in reviewed_ids_value}
    if review.get("verdict") != "pass":
        raise ValueError("pilot 人工复核尚未通过")
    if not pilot_ids or reviewed_ids != pilot_ids:
        missing = sorted(pilot_ids - reviewed_ids)
        unknown = sorted(reviewed_ids - pilot_ids)
        raise ValueError(f"pilot 人工复核范围不完整: missing={missing}, unknown={unknown}")


def build_generation_tasks(
    config: Mapping[str, Any],
    *,
    pilot_rows: Sequence[Mapping[str, Any]],
    pilot_review: Mapping[str, Any],
) -> tuple[list[JsonObject], JsonObject]:
    """构建确定性 AI 生成任务清单，任务本身不可直接用于训练。"""

    _validate_pilot_review(pilot_rows, pilot_review)
    category_targets_value = config.get("category_targets")
    categories_value = config.get("categories")
    if not isinstance(category_targets_value, Mapping) or not isinstance(categories_value, Mapping):
        raise ValueError("类别配额或场景配置无效")
    category_targets = {str(key): int(value) for key, value in category_targets_value.items()}
    categories = {str(key): value for key, value in categories_value.items()}
    if set(category_targets) != set(categories):
        raise ValueError("category_targets 与 categories 必须完全一致")
    target_total = int(config["target_task_count"])
    if sum(category_targets.values()) != target_total:
        raise ValueError("category_targets 之和与 target_task_count 不一致")

    family_specs: list[tuple[str, str, str, Mapping[str, Any]]] = []
    for category in sorted(categories):
        spec = categories[category]
        if not isinstance(spec, Mapping):
            raise ValueError(f"{category} 配置必须是对象")
        seeds = spec.get("scenario_seeds")
        traits = spec.get("expected_traits")
        risk_tags = spec.get("risk_tags")
        if (
            not isinstance(seeds, list)
            or len(seeds) != len(set(str(seed) for seed in seeds))
            or not isinstance(traits, list)
            or not traits
            or not isinstance(risk_tags, list)
        ):
            raise ValueError(f"{category} 的场景、特征或风险配置无效")
        for index, seed in enumerate(seeds, start=1):
            if not isinstance(seed, str) or not seed.strip():
                raise ValueError(f"{category} 包含空 scenario seed")
            family = f"r3_{category}_{index:02d}"
            family_specs.append((family, category, seed.strip(), spec))

    family_splits = _split_families(
        [family for family, _, _, _ in family_specs], config["split_ratios"]
    )
    requirements = config.get("generation_requirements")
    if not isinstance(requirements, list) or not requirements:
        raise ValueError("generation_requirements 必须是非空列表")
    length_ranges = config.get("length_ranges")
    if not isinstance(length_ranges, Mapping) or set(length_ranges) != {"short", "medium", "long"}:
        raise ValueError("length_ranges 必须完整定义 short/medium/long")

    tasks: list[JsonObject] = []
    for category in sorted(categories):
        selected = [item for item in family_specs if item[1] == category]
        family_counts = _balanced_family_counts(
            category_targets[category], [item[0] for item in selected]
        )
        for family, _, seed, spec in selected:
            for variant in range(1, family_counts[family] + 1):
                split = family_splits[family]
                task_id = f"bridge_task_{category}_{int(family[-2:]):02d}_{variant:03d}"
                tasks.append(
                    {
                        "task_id": task_id,
                        "scenario_id": f"{family}_variant_{variant:03d}",
                        "scenario_family": family,
                        "category": category,
                        "scenario_seed": seed,
                        "variant_index": variant,
                        "expected_traits": list(spec["expected_traits"]),
                        "risk_tags": list(spec["risk_tags"]),
                        "generation_requirements": list(requirements),
                        "source_id": f"synthetic-plan:round3:{family}",
                        "source_url": "internal://round3/bridge-scale-v1/task-manifest",
                        "source_version": "bridge-scale-v1",
                        "split": split,
                        "content_status": "generation_task_only",
                    }
                )
    tasks.sort(key=lambda row: str(row["task_id"]))

    # 长度配额在全局分配，避免各类别分别取整造成总比例漂移。
    length_counts = _allocate(
        target_total, config["length_ratios"], ("short", "medium", "long")
    )
    length_labels = [
        bucket
        for bucket in ("short", "medium", "long")
        for _ in range(length_counts[bucket])
    ]
    length_order = sorted(
        tasks,
        key=lambda task: hashlib.sha256(f"length:{task['task_id']}".encode()).hexdigest(),
    )
    for task, bucket in zip(length_order, length_labels, strict=True):
        task["target_length_bucket"] = bucket
        length_range = length_ranges[bucket]
        if not isinstance(length_range, Mapping):
            raise ValueError(f"{bucket} 长度区间必须是对象")
        minimum = int(length_range["min_characters"])
        maximum = int(length_range["max_characters"])
        if minimum <= 0 or minimum > maximum:
            raise ValueError(f"{bucket} 长度区间无效")
        task["target_response_characters"] = {"min": minimum, "max": maximum}

    task_ids = [str(task["task_id"]) for task in tasks]
    if len(tasks) != target_total or len(set(task_ids)) != len(task_ids):
        raise ValueError("生成任务数量或 task_id 唯一性检查失败")
    family_split_sets: dict[str, set[str]] = {}
    for task in tasks:
        family_split_sets.setdefault(str(task["scenario_family"]), set()).add(str(task["split"]))
    if any(len(splits) != 1 for splits in family_split_sets.values()):
        raise ValueError("scenario_family 跨 split 泄漏")

    return tasks, {
        "schema_version": "1.0",
        "iteration_id": config["iteration_id"],
        "passed": True,
        "pilot_review_id": pilot_review.get("review_id"),
        "pilot_review_verdict": pilot_review.get("verdict"),
        "pilot_reviewed_record_count": len(pilot_rows),
        "task_count": len(tasks),
        "scenario_family_count": len(family_split_sets),
        "category_counts": dict(sorted(Counter(str(task["category"]) for task in tasks).items())),
        "length_counts": dict(sorted(Counter(str(task["target_length_bucket"]) for task in tasks).items())),
        "split_task_counts": dict(sorted(Counter(str(task["split"]) for task in tasks).items())),
        "split_family_counts": dict(sorted(Counter(family_splits.values()).items())),
        "scenario_family_leakage_count": 0,
        "ready_for_ai_generation": True,
        "ready_for_training": False,
        "training_blocker": "任务清单尚未生成 instruction/response，也未经过成品语义复核",
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bridge_scale_v1.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    config = _load_json(args.config)
    output_path = args.output or Path(str(config["output_path"]))
    report_path = args.report or Path(str(config["report_path"]))
    tasks, report = build_generation_tasks(
        config,
        pilot_rows=_load_jsonl(Path(str(config["pilot_path"]))),
        pilot_review=_load_json(Path(str(config["pilot_review_path"]))),
    )
    report["config"] = args.config.as_posix()
    report["business_outputs_written"] = not args.dry_run
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.dry_run:
        return 0
    existing = [path for path in (output_path, report_path) if path.exists()]
    if existing and not args.force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    _write_jsonl(output_path, tasks)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(f"{rendered}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
