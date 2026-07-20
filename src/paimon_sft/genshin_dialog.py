"""将 GenshinDialog CHS 样本转换为项目的可追溯中间格式。"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.dataset_builder import normalize_text

JsonObject = dict[str, Any]
DEFAULT_REVISION = "c06fa26faf00ad5923d6b9b897d6b021255f675d"
REPOSITORY_URL = "https://github.com/mrzjy/GenshinDialog"


def _load_jsonl(path: Path) -> list[Any]:
    rows: list[Any] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} JSON 无效") from error
    return rows


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = normalize_text(value)
    return normalized or None


def _source_url(revision: str, relative_path: str) -> str:
    return f"{REPOSITORY_URL}/blob/{revision}/{relative_path}"


def _record(
    *,
    response: str,
    previous_speaker: str,
    previous_text: str,
    source_id: str,
    source_url: str,
    source_version: str,
    scene: str,
    raw_locator: Mapping[str, Any],
) -> JsonObject:
    return {
        "speaker": "派蒙",
        "text": response,
        "previous_speaker": previous_speaker,
        "previous_text": previous_text,
        "source_id": source_id,
        "source_url": source_url,
        "source_version": source_version,
        "scene": scene,
        "raw_locator": dict(raw_locator),
    }


def _append_pair(
    output: list[JsonObject],
    rejected: Counter[str],
    *,
    response: Any,
    previous_speaker: Any,
    previous_text: Any,
    source_id: str,
    source_url: str,
    source_version: str,
    scene: str,
    raw_locator: Mapping[str, Any],
) -> None:
    response_text = _text(response)
    context_text = _text(previous_text)
    context_speaker = _text(previous_speaker)
    if response_text is None:
        rejected["empty_response"] += 1
    elif context_text is None or context_speaker is None:
        rejected["missing_context"] += 1
    elif context_speaker.casefold() in {"派蒙", "paimon"}:
        rejected["same_speaker_context"] += 1
    else:
        output.append(
            _record(
                response=response_text,
                previous_speaker=context_speaker,
                previous_text=context_text,
                source_id=source_id,
                source_url=source_url,
                source_version=source_version,
                scene=scene,
                raw_locator=raw_locator,
            )
        )


def _parse_dialogs(
    rows: Sequence[Any], *, relative_path: str, revision: str
) -> tuple[list[JsonObject], Counter[str]]:
    output: list[JsonObject] = []
    rejected: Counter[str] = Counter()
    url = _source_url(revision, relative_path)
    for conversation_index, conversation in enumerate(rows, start=1):
        if not isinstance(conversation, list):
            rejected["invalid_conversation"] += 1
            continue
        source_id = f"genshin-dialog:{revision}:dialog:{conversation_index}"
        for turn_index, turn in enumerate(conversation):
            if not isinstance(turn, dict) or _text(turn.get("role")) != "派蒙":
                continue
            if turn_index == 0 or not isinstance(conversation[turn_index - 1], dict):
                rejected["missing_context"] += 1
                continue
            previous = conversation[turn_index - 1]
            _append_pair(
                output,
                rejected,
                response=turn.get("content"),
                previous_speaker=previous.get("role"),
                previous_text=previous.get("content"),
                source_id=source_id,
                source_url=url,
                source_version=revision,
                scene="dialog",
                raw_locator={
                    "file": relative_path,
                    "conversation_index": conversation_index,
                    "turn_index": turn_index,
                },
            )
    return output, rejected


def _incoming_dialogs(nodes: Sequence[Any], target_id: Any) -> Iterable[tuple[JsonObject, JsonObject]]:
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_dialogs = node.get("dialogs")
        if isinstance(node_dialogs, list):
            for dialog in node_dialogs:
                if isinstance(dialog, dict) and dialog.get("nextItemId") == target_id:
                    yield node, dialog
        elif node.get("nextItemId") == target_id:
            yield node, node


def _parse_quests(
    rows: Sequence[Any], *, relative_path: str, revision: str
) -> tuple[list[JsonObject], Counter[str]]:
    output: list[JsonObject] = []
    rejected: Counter[str] = Counter()
    url = _source_url(revision, relative_path)
    for quest in rows:
        if not isinstance(quest, dict):
            rejected["invalid_quest"] += 1
            continue
        quest_id = quest.get("mainQuestId")
        quest_title = _text((quest.get("mainQuestTitle") or {}).get("textId")) or "quest"
        source_id = f"genshin-dialog:{revision}:quest:{quest_id}"
        for subquest_index, subquest in enumerate(quest.get("subQuests") or []):
            if not isinstance(subquest, dict):
                continue
            items = subquest.get("items") or []
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                speaker = _text((item.get("speakerText") or {}).get("textId"))
                if speaker != "派蒙":
                    continue
                item_id = item.get("itemId")
                predecessors = list(_incoming_dialogs(items, item_id))
                if not predecessors:
                    rejected["missing_context"] += 1
                    continue
                target_dialogs = item.get("dialogs") or []
                for predecessor, predecessor_dialog in predecessors:
                    predecessor_speaker = (predecessor.get("speakerText") or {}).get("textId")
                    predecessor_text = (predecessor_dialog.get("text") or {}).get("textId")
                    for dialog_index, dialog in enumerate(target_dialogs):
                        if not isinstance(dialog, dict):
                            continue
                        _append_pair(
                            output,
                            rejected,
                            response=(dialog.get("text") or {}).get("textId"),
                            previous_speaker=predecessor_speaker,
                            previous_text=predecessor_text,
                            source_id=source_id,
                            source_url=url,
                            source_version=revision,
                            scene=quest_title,
                            raw_locator={
                                "file": relative_path,
                                "main_quest_id": quest_id,
                                "subquest_index": subquest_index,
                                "item_id": item_id,
                                "dialog_index": dialog_index,
                            },
                        )
    return output, rejected


def _parse_graph_groups(
    rows: Sequence[Any], *, relative_path: str, revision: str, raw_dialog: bool
) -> tuple[list[JsonObject], Counter[str]]:
    output: list[JsonObject] = []
    rejected: Counter[str] = Counter()
    url = _source_url(revision, relative_path)
    kind = "raw-dialog" if raw_dialog else "talk"
    for group_index, group in enumerate(rows, start=1):
        if raw_dialog:
            nodes = group if isinstance(group, list) else []
            group_id: Any = group_index
        else:
            nodes = group.get("dialogList") if isinstance(group, dict) else []
            group_id = group.get("id") if isinstance(group, dict) else group_index
        if not isinstance(nodes, list):
            rejected["invalid_conversation"] += 1
            continue
        source_id = f"genshin-dialog:{revision}:{kind}:{relative_path}:{group_id}"
        for target in nodes:
            if not isinstance(target, dict) or _text(target.get("role")) != "派蒙":
                continue
            target_id = target.get("id")
            predecessors = [
                node
                for node in nodes
                if isinstance(node, dict)
                and target_id in (node.get("nextDialogs") or [])
            ]
            if not predecessors:
                rejected["missing_context"] += 1
                continue
            for predecessor in predecessors:
                _append_pair(
                    output,
                    rejected,
                    response=target.get("content"),
                    previous_speaker=predecessor.get("role") or "旅行者",
                    previous_text=predecessor.get("content"),
                    source_id=source_id,
                    source_url=url,
                    source_version=revision,
                    scene=kind,
                    raw_locator={
                        "file": relative_path,
                        "group_id": group_id,
                        "dialog_id": target_id,
                        "predecessor_id": predecessor.get("id"),
                    },
                )
    return output, rejected


def import_directory(input_dir: Path, *, revision: str = DEFAULT_REVISION) -> tuple[list[JsonObject], JsonObject]:
    """解析已下载的 CHS 样本；不修改输入文件。"""

    if not input_dir.is_dir():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    records: list[JsonObject] = []
    rejection_counts: Counter[str] = Counter()
    files: list[JsonObject] = []
    for path in sorted(input_dir.glob("*.jsonl")):
        relative_path = (
            f"extracted_dialog/{path.name}"
            if path.name in {"dialog_CHS.jsonl", "raw_dialog_CHS.jsonl"}
            else f"extracted_quest/{path.name}"
            if path.name == "quest_CHS.jsonl"
            else f"extracted_talk/{path.name}"
        )
        rows = _load_jsonl(path)
        if path.name == "dialog_CHS.jsonl":
            parsed, rejected = _parse_dialogs(rows, relative_path=relative_path, revision=revision)
        elif path.name == "raw_dialog_CHS.jsonl":
            parsed, rejected = _parse_graph_groups(
                rows, relative_path=relative_path, revision=revision, raw_dialog=True
            )
        elif path.name == "quest_CHS.jsonl":
            parsed, rejected = _parse_quests(rows, relative_path=relative_path, revision=revision)
        elif path.name.startswith("talk_"):
            parsed, rejected = _parse_graph_groups(
                rows, relative_path=relative_path, revision=revision, raw_dialog=False
            )
        else:
            rejection_counts["unsupported_file"] += 1
            continue
        records.extend(parsed)
        rejection_counts.update(rejected)
        files.append(
            {
                "path": path.as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "top_level_record_count": len(rows),
                "accepted_record_count": len(parsed),
            }
        )
    report: JsonObject = {
        "schema_version": "1.0",
        "repository": REPOSITORY_URL,
        "source_version": revision,
        "file_count": len(files),
        "files": files,
        "accepted_record_count": len(records),
        "rejection_reasons": dict(sorted(rejection_counts.items())),
        "source_group_count": len({str(row["source_id"]) for row in records}),
    }
    return records, report


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/interim/genshin_dialog_paimon.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("reports/genshin_dialog_import.json"))
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    records, report = import_directory(args.input_dir, revision=args.revision)
    report["business_outputs_written"] = not args.dry_run
    if not args.dry_run:
        existing = [path for path in (args.output, args.report) if path.exists()]
        if existing and not args.force:
            raise FileExistsError(f"输出已存在，使用 --force 明确覆盖: {existing}")
        _write_jsonl(args.output, records)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
