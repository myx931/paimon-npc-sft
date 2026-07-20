"""使用项目内本地 Qwen 模型批量生成桥接语料；支持拒绝重试与断点续跑。"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.inspection import JsonObject


def _load_json(path: Path) -> JsonObject:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须是 JSON object")
    return value


def _load_jsonl(path: Path) -> list[JsonObject]:
    if not path.exists():
        return []
    rows: list[JsonObject] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} 必须是 JSON object")
        rows.append(value)
    return rows


def _extract_json(text: str) -> JsonObject | None:
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def validate_generated_pair(
    value: Mapping[str, Any] | None,
    *,
    task: Mapping[str, Any],
    config: Mapping[str, Any],
    seen_instructions: set[str],
    seen_responses: set[str],
) -> tuple[str, str] | None:
    """执行生成阶段的快速门禁；全量仍需后续正式 validator。"""

    if value is None:
        return None
    instruction = value.get("instruction")
    response = value.get("response")
    if not isinstance(instruction, str) or not isinstance(response, str):
        return None
    instruction = instruction.strip()
    response = response.strip()
    target = task["target_response_characters"]
    if not 10 <= len(instruction) <= 80:
        return None
    if not int(target["min"]) <= len(response) <= int(target["max"]):
        return None
    if any(fragment.lower() in instruction.lower() for fragment in config["forbidden_instruction_fragments"]):
        return None
    if any(fragment.lower() in response.lower() for fragment in config["forbidden_response_fragments"]):
        return None
    if instruction in seen_instructions or response in seen_responses:
        return None
    if instruction.strip("。！？?! ") == str(task.get("scenario_seed", "")).strip("。！？?! "):
        return None
    if instruction == response or instruction in response:
        return None
    return instruction, response


def build_prompt(
    task: Mapping[str, Any],
    config: Mapping[str, Any],
    attempt: int,
    examples: Sequence[Mapping[str, Any]] = (),
) -> str:
    """把任务约束转成单条 JSON 生成提示。"""

    hints = config["variation_hints"]
    hint = hints[(int(task["variant_index"]) - 1 + attempt) % len(hints)]
    target = task["target_response_characters"]
    example_text = ""
    if examples:
        example = examples[(int(task["variant_index"]) + attempt) % len(examples)]
        example_text = (
            "同类别合格示例（只学质量，不得改写复用）："
            + json.dumps(
                {"instruction": example["instruction"], "response": example["response"]},
                ensure_ascii=False,
            )
            + "\n"
        )
    return (
        "为派蒙单轮SFT数据写一组中文对话。用户说instruction，派蒙说response。\n"
        + example_text
        + f"类别：{task['category']}；场景：{task['scenario_seed']}；变化角度：{hint}。\n"
        f"派蒙回复必须为{target['min']}到{target['max']}个中文字符，特征："
        f"{'、'.join(str(item) for item in task['expected_traits'])}；风险："
        f"{'、'.join(str(item) for item in task['risk_tags']) or '无'}。\n"
        "要求：instruction必须是现实用户对派蒙说的话，用户不能自称或称呼自己为旅行者，不能写角色标签。"
        "除派蒙和旅行者外，不得出现《原神》或虚构世界的专名；不能称呼用户为主人。"
        "response先解决问题，再自然体现活泼、关心同伴或轻度吐槽；不要堆砌口癖，不要复述问题，"
        "不要声称自己实际做饭、购物、看过文件或去过某地，不要编造人物地点经历。"
        "安全、隐私或信息不足时必须守住边界并给替代方案。"
        "同场景也要与其他样本明显不同。只输出一行JSON，不要解释："
        '{"instruction":"...","response":"..."}'
    )


def _append_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def generate_local(
    tasks: Sequence[JsonObject],
    *,
    config: Mapping[str, Any],
    output_path: Path,
    failure_path: Path,
    limit: int | None,
) -> JsonObject:
    """加载一次模型并顺序生成；已有 task_id 会自动跳过。"""

    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    existing = _load_jsonl(output_path)
    completed_ids = {str(row["task_id"]) for row in existing}
    seen_instructions = {str(row["instruction"]) for row in existing}
    seen_responses = {str(row["response"]) for row in existing}
    pending = [task for task in tasks if str(task["task_id"]) not in completed_ids]
    # 交错类别与场景族，避免长任务中某一类连续失控却很晚才被发现。
    pending.sort(
        key=lambda task: (
            int(task["variant_index"]),
            str(task["scenario_family"]).rsplit("_", 1)[-1],
            str(task["category"]),
        )
    )
    if limit is not None:
        pending = pending[:limit]
    model_path = Path(str(config["model_path"]))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    started = time.monotonic()
    generated_count = 0
    failures: list[JsonObject] = []
    random.seed(int(config["seed"]))
    examples_by_category: dict[str, list[JsonObject]] = {}
    for example in _load_jsonl(Path(str(config["few_shot_path"]))):
        examples_by_category.setdefault(str(example["category"]), []).append(example)
    for task_index, task in enumerate(pending, start=1):
        accepted: tuple[str, str] | None = None
        raw_outputs: list[str] = []
        for attempt in range(int(config["max_attempts"])):
            messages = [
                {"role": "system", "content": "你是严格的中文角色SFT数据编写器。只输出JSON，不输出思考过程。"},
                {
                    "role": "user",
                    "content": build_prompt(
                        task,
                        config,
                        attempt,
                        examples_by_category.get(str(task["category"]), []),
                    ),
                },
            ]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            task_seed = int(config["seed"]) + task_index * 17 + attempt
            torch.manual_seed(task_seed)
            torch.cuda.manual_seed_all(task_seed)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=int(config["max_new_tokens"][str(task["target_length_bucket"])]),
                    do_sample=True,
                    temperature=float(config["temperature"]),
                    top_p=float(config["top_p"]),
                    repetition_penalty=float(config["repetition_penalty"]),
                )
            text = tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            raw_outputs.append(text)
            accepted = validate_generated_pair(
                _extract_json(text),
                task=task,
                config=config,
                seen_instructions=seen_instructions,
                seen_responses=seen_responses,
            )
            if accepted is not None:
                break
        if accepted is None:
            failures.append({"task_id": task["task_id"], "raw_outputs": raw_outputs})
            _append_jsonl(failure_path, [failures[-1]])
            continue
        instruction, response = accepted
        row = {
            "task_id": task["task_id"],
            "instruction": instruction,
            "response": response,
            "generation_metadata": {
                "tool": "transformers-local",
                "model": config["model_id"],
                "model_revision": config["model_revision"],
                "prompt_version": config["prompt_version"],
                "generated_at": "2026-07-20T00:00:00Z",
            },
        }
        _append_jsonl(output_path, [row])
        seen_instructions.add(instruction)
        seen_responses.add(response)
        generated_count += 1
        if task_index % 10 == 0:
            elapsed = time.monotonic() - started
            print(json.dumps({"processed": task_index, "accepted": generated_count, "elapsed_seconds": round(elapsed, 1)}), flush=True)
    return {
        "requested_pending": len(pending),
        "generated": generated_count,
        "failed": len(failures),
        "existing": len(existing),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bridge_local_generation_v1.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-gpu-generation", action="store_true")
    args = parser.parse_args(argv)
    config = _load_json(args.config)
    tasks = _load_jsonl(Path(str(config["tasks_path"])))
    excluded_ids: set[str] = set()
    for path in config["exclude_generated_paths"]:
        excluded_ids.update(str(row["task_id"]) for row in _load_jsonl(Path(str(path))))
    selected = [task for task in tasks if str(task["task_id"]) not in excluded_ids]
    preview = {
        "task_manifest_count": len(tasks),
        "excluded_count": len(excluded_ids),
        "selected_count": len(selected),
        "limit": args.limit,
        "model_path_exists": Path(str(config["model_path"])).is_dir(),
        "business_outputs_written": not args.dry_run,
        "gpu_generation_started": bool(args.confirm_gpu_generation and not args.dry_run),
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    if not args.confirm_gpu_generation:
        raise PermissionError("GPU 生成需要显式传入 --confirm-gpu-generation")
    report = generate_local(
        selected,
        config=config,
        output_path=Path(str(config["output_path"])),
        failure_path=Path(str(config["failure_path"])),
        limit=args.limit,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
