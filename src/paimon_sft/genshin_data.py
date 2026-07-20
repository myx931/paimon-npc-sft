"""从固定版本 GenshinData 对话图提取派蒙上下文对。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import (
    BuildConfig,
    BuildResult,
    build_dataset,
    normalize_text,
    write_result,
)
from paimon_sft.inspection import JsonObject, LoadedRecord

DEFAULT_REVISION = "7ad6457973f718484ef8b36569b5f76fab628084"
REPOSITORY_URL = "https://gitlab.com/badewen/GenshinData"
DIALOG_RELATIVE_PATH = "ExcelBinOutput/DialogExcelConfigData.json"
EXPECTED_FILES: Mapping[str, tuple[int, str]] = {
    "TextMapCHS.json": (
        30_765_578,
        "333943640ef3dd431c42df72a263687b0e94ef7305f1c0250d79593f213dfa8c",
    ),
    "NpcExcelConfigData.json": (
        3_018_696,
        "68c172fabb23ef508f4db07f97b476310be455787fe2381f79ca50deb2899869",
    ),
    "DialogExcelConfigData.json": (
        93_248_673,
        "7bcea88c89e87ce67c38e551383fad50afcd7d76268c896f3099dbaa4c601007",
    ),
}

_RICH_TEXT = re.compile(r"<[^>]*>")
_PLAYER_SEX_PRO = re.compile(r"\{PLAYERAVATAR#SEXPRO\[[^{}]*\]\}")
_MATE_SEX_PRO = re.compile(r"\{MATEAVATAR#SEXPRO\[[^{}]*\]\}")
_MALE_VARIANT = re.compile(r"\{M#([^{}]*)\}")
_FEMALE_VARIANT = re.compile(r"\{F#[^{}]*\}")
_RUBY = re.compile(r"\{RUBY#(?:\[[^]]*\])?([^{}]*)\}")
_UNRESOLVED_VARIABLE = re.compile(r"\{[^{}]*\}")
_UNRELEASED_MARKER = re.compile(r"\$UNRELEASED\b", re.IGNORECASE)
_MEANINGFUL_CONTENT = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")


@dataclass(frozen=True, slots=True)
class DialogNode:
    """对话图中的最小节点。"""

    dialog_id: int
    next_ids: tuple[int, ...]
    speaker: str
    text: str


class _DisjointSet:
    """按弱连通分量分组，确保同一对话图不会跨数据集。"""

    def __init__(self, values: Sequence[int]) -> None:
        self.parent = {value: value for value in values}
        self.size = {value: 1 for value in values}

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]


def _load_json(path: Path, expected_type: type[list[Any]] | type[dict[str, Any]]) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"缺少输入文件: {path}")
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, expected_type):
        raise ValueError(f"{path} 顶层必须是 {expected_type.__name__}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_fixed_snapshot(input_dir: Path) -> list[JsonObject]:
    """校验固定快照，避免静默使用错版本或不完整文件。"""

    files: list[JsonObject] = []
    for name, (expected_size, expected_hash) in EXPECTED_FILES.items():
        path = input_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"缺少固定快照文件: {path}")
        actual_size = path.stat().st_size
        actual_hash = _sha256(path)
        if actual_size != expected_size or actual_hash != expected_hash:
            raise ValueError(f"固定快照校验失败: {path}")
        files.append({"name": name, "bytes": actual_size, "sha256": actual_hash})
    return files


def clean_game_text(value: str) -> str:
    """移除显示控制符，并对常见运行时变量做保守替换。"""

    text = _RICH_TEXT.sub("", value)
    text = text.replace("{NICKNAME}", "旅行者")
    text = _PLAYER_SEX_PRO.sub("旅行者", text)
    text = _MATE_SEX_PRO.sub("血亲", text)
    text = _MALE_VARIANT.sub(r"\1", text)
    text = _FEMALE_VARIANT.sub("", text)
    text = _RUBY.sub(r"\1", text)
    text = text.replace("#", "").replace("\\n", "\n")
    return normalize_text(text)


def _resolve_speaker(
    row: Mapping[str, Any],
    *,
    text_map: Mapping[str, str],
    npc_names: Mapping[str, str],
) -> str:
    role = row.get("talkRole")
    role_data = role if isinstance(role, dict) else {}
    if role_data.get("type") == "TALK_ROLE_PLAYER":
        return "旅行者"
    npc_id = str(role_data.get("id", ""))
    npc_name = npc_names.get(npc_id, "")
    if npc_name:
        return npc_name
    return text_map.get(str(row.get("talkRoleNameTextMapHash", "")), "") or "unknown"


def _parse_nodes(
    rows: Sequence[Any],
    *,
    text_map: Mapping[str, str],
    npc_names: Mapping[str, str],
) -> tuple[dict[int, DialogNode], Counter[str]]:
    nodes: dict[int, DialogNode] = {}
    rejected: Counter[str] = Counter()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("GFLDJMJKIKE"), int):
            rejected["invalid_dialog_node"] += 1
            continue
        dialog_id = row["GFLDJMJKIKE"]
        if dialog_id in nodes:
            raise ValueError(f"重复 dialog id: {dialog_id}")
        raw_next = row.get("nextDialogs")
        next_ids = tuple(value for value in raw_next if isinstance(value, int)) if isinstance(raw_next, list) else ()
        raw_text = text_map.get(str(row.get("talkContentTextMapHash", "")), "")
        nodes[dialog_id] = DialogNode(
            dialog_id=dialog_id,
            next_ids=next_ids,
            speaker=_resolve_speaker(row, text_map=text_map, npc_names=npc_names),
            text=clean_game_text(raw_text),
        )
        if not raw_text:
            rejected["unresolved_text_hash"] += 1
    return nodes, rejected


def _component_anchors(nodes: Mapping[int, DialogNode]) -> tuple[dict[int, int], int, int]:
    disjoint = _DisjointSet(list(nodes))
    valid_edges = 0
    missing_edges = 0
    for node in nodes.values():
        for target_id in node.next_ids:
            if target_id in nodes:
                disjoint.union(node.dialog_id, target_id)
                valid_edges += 1
            else:
                missing_edges += 1
    members: dict[int, list[int]] = defaultdict(list)
    for dialog_id in nodes:
        members[disjoint.find(dialog_id)].append(dialog_id)
    root_to_anchor = {root: min(values) for root, values in members.items()}
    anchors = {dialog_id: root_to_anchor[disjoint.find(dialog_id)] for dialog_id in nodes}
    return anchors, valid_edges, missing_edges


def _paimon_response_paths(
    start_id: int,
    *,
    nodes: Mapping[int, DialogNode],
    max_turns: int,
    max_paths: int,
    counters: Counter[str],
) -> list[tuple[int, ...]]:
    """枚举连续派蒙回复分支；遇到非派蒙节点即结束当前回复。"""

    output: list[tuple[int, ...]] = []

    def visit(path: tuple[int, ...]) -> None:
        if len(output) >= max_paths:
            counters["response_path_limit_reached"] += 1
            return
        current = nodes[path[-1]]
        paimon_next = [
            target_id
            for target_id in current.next_ids
            if target_id in nodes and nodes[target_id].speaker == "派蒙"
        ]
        has_non_paimon_next = any(
            target_id in nodes and nodes[target_id].speaker != "派蒙"
            for target_id in current.next_ids
        )
        if has_non_paimon_next or not paimon_next:
            output.append(path)
        if len(path) >= max_turns:
            if paimon_next:
                counters["response_turn_limit_reached"] += 1
                if not output or output[-1] != path:
                    output.append(path)
            return
        for target_id in paimon_next:
            if target_id in path:
                counters["paimon_cycle_detected"] += 1
                continue
            visit((*path, target_id))

    visit((start_id,))
    return output


def extract_context_pairs(
    input_dir: Path,
    *,
    revision: str = DEFAULT_REVISION,
    verify_snapshot: bool = True,
    max_response_turns: int = 16,
    max_response_paths: int = 32,
) -> tuple[list[JsonObject], JsonObject]:
    """读取对话图，提取非派蒙上下文到连续派蒙回复的样本。"""

    if max_response_turns < 1 or max_response_paths < 1:
        raise ValueError("回复轮数与分支上限必须大于 0")
    verified_files = verify_fixed_snapshot(input_dir) if verify_snapshot else []
    text_map_raw = _load_json(input_dir / "TextMapCHS.json", dict)
    npc_rows = _load_json(input_dir / "NpcExcelConfigData.json", list)
    dialog_rows = _load_json(input_dir / "DialogExcelConfigData.json", list)
    text_map = {str(key): str(value) for key, value in text_map_raw.items() if isinstance(value, str)}
    npc_names = {
        str(row["id"]): text_map.get(str(row.get("nameTextMapHash", "")), "")
        for row in npc_rows
        if isinstance(row, dict) and "id" in row
    }
    nodes, counters = _parse_nodes(dialog_rows, text_map=text_map, npc_names=npc_names)
    anchors, valid_edges, missing_edges = _component_anchors(nodes)
    records: list[JsonObject] = []
    start_edge_count = 0
    response_turn_counts: Counter[int] = Counter()
    source_url = f"{REPOSITORY_URL}/-/blob/{revision}/{DIALOG_RELATIVE_PATH}"

    for predecessor_id in sorted(nodes):
        predecessor = nodes[predecessor_id]
        if predecessor.speaker == "派蒙":
            continue
        for target_id in predecessor.next_ids:
            target = nodes.get(target_id)
            if target is None or target.speaker != "派蒙":
                continue
            start_edge_count += 1
            if predecessor.speaker == "unknown":
                counters["unknown_context_speaker"] += 1
                continue
            if not predecessor.text:
                counters["empty_context"] += 1
                continue
            if not _MEANINGFUL_CONTENT.search(predecessor.text):
                counters["low_information_context"] += 1
                continue
            if _UNRELEASED_MARKER.search(predecessor.text):
                counters["unreleased_marker"] += 1
                continue
            paths = _paimon_response_paths(
                target_id,
                nodes=nodes,
                max_turns=max_response_turns,
                max_paths=max_response_paths,
                counters=counters,
            )
            for path in paths:
                response_parts = [nodes[dialog_id].text for dialog_id in path]
                if any(not part for part in response_parts):
                    counters["empty_response"] += 1
                    continue
                response = "\n".join(response_parts)
                if not _MEANINGFUL_CONTENT.search(response):
                    counters["low_information_response"] += 1
                    continue
                if _UNRELEASED_MARKER.search(response):
                    counters["unreleased_marker"] += 1
                    continue
                if _UNRESOLVED_VARIABLE.search(predecessor.text) or _UNRESOLVED_VARIABLE.search(response):
                    counters["unresolved_runtime_variable"] += 1
                    continue
                anchor = anchors[target_id]
                response_turn_counts[len(path)] += 1
                records.append(
                    {
                        "speaker": "派蒙",
                        "text": response,
                        "previous_speaker": predecessor.speaker,
                        "previous_text": predecessor.text,
                        "source_id": f"genshin-data:{revision}:dialog-component:{anchor}",
                        "source_url": source_url,
                        "source_version": revision,
                        "scene": f"dialog-component-{anchor}",
                        "raw_locator": {
                            "file": DIALOG_RELATIVE_PATH,
                            "component_anchor": anchor,
                            "predecessor_dialog_id": predecessor_id,
                            "response_dialog_ids": list(path),
                        },
                    }
                )

    report: JsonObject = {
        "schema_version": "1.0",
        "repository": REPOSITORY_URL,
        "source_version": revision,
        "verified_files": verified_files,
        "raw_dialog_node_count": len(nodes),
        "valid_edge_count": valid_edges,
        "missing_target_edge_count": missing_edges,
        "dialog_component_count": len(set(anchors.values())),
        "paimon_node_count": sum(node.speaker == "派蒙" for node in nodes.values()),
        "context_start_edge_count": start_edge_count,
        "accepted_record_count": len(records),
        "source_group_count": len({str(record["source_id"]) for record in records}),
        "response_turn_counts": {str(key): value for key, value in sorted(response_turn_counts.items())},
        "rejection_reasons": dict(sorted(counters.items())),
        "parameters": {
            "max_response_turns": max_response_turns,
            "max_response_paths": max_response_paths,
        },
    }
    return records, report


def _render_jsonl(rows: Sequence[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def _write_pipeline_outputs(
    records: Sequence[JsonObject],
    extraction_report: JsonObject,
    build_result: BuildResult,
    *,
    interim_path: Path,
    extraction_report_path: Path,
    processed_dir: Path,
    build_report_path: Path,
    force: bool,
) -> None:
    targets = [interim_path, extraction_report_path, build_report_path]
    targets.extend(processed_dir / f"{name}.jsonl" for name in ("train", "validation", "test"))
    existing = [path for path in targets if path.exists()]
    if existing and not force:
        raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
    interim_path.parent.mkdir(parents=True, exist_ok=True)
    extraction_report_path.parent.mkdir(parents=True, exist_ok=True)
    interim_path.write_text(_render_jsonl(records), encoding="utf-8")
    extraction_report_path.write_text(
        json.dumps(extraction_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_result(
        build_result,
        output_dir=processed_dir,
        report_path=build_report_path,
        force=force,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--interim-output", type=Path, default=Path("data/interim/genshin_data_paimon.jsonl"))
    parser.add_argument("--extraction-report", type=Path, default=Path("reports/genshin_data_extract.json"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/genshin_data_full"))
    parser.add_argument("--build-report", type=Path, default=Path("reports/genshin_data_build.json"))
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-response-turns", type=int, default=16)
    parser.add_argument("--max-response-paths", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.revision != DEFAULT_REVISION:
        raise ValueError("当前 pipeline 只接受已校验的固定 revision")
    records, extraction_report = extract_context_pairs(
        args.input_dir,
        revision=args.revision,
        verify_snapshot=True,
        max_response_turns=args.max_response_turns,
        max_response_paths=args.max_response_paths,
    )
    loaded = [
        LoadedRecord(file=args.interim_output.as_posix(), row=index, data=record)
        for index, record in enumerate(records, start=1)
    ]
    build_result = build_dataset(loaded, config=BuildConfig(seed=args.seed))
    # dry-run 只展示聚合统计，避免把数千条逐行拒绝记录刷到终端。
    build_summary = {
        key: value
        for key, value in build_result.report.items()
        if key != "rejected_records"
    }
    summary = {
        "extraction": extraction_report,
        "build": build_summary,
        "business_outputs_written": not args.dry_run,
    }
    if not args.dry_run:
        _write_pipeline_outputs(
            records,
            extraction_report,
            build_result,
            interim_path=args.interim_output,
            extraction_report_path=args.extraction_report,
            processed_dir=args.processed_dir,
            build_report_path=args.build_report,
            force=args.force,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
