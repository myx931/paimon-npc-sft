"""通过 DeepSeek OpenAI 兼容 API 生成桥接语料，记录 token、成本和失败项。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.inspection import JsonObject
from paimon_sft.local_generation import _load_json, _load_jsonl, validate_generated_pair


VARIATION_HINTS: tuple[str, ...] = (
    "直接提出请求",
    "带一点犹豫地询问",
    "时间紧张时求助",
    "先提出一个可能错误的做法",
    "询问原因",
    "要求给出步骤",
    "担心遗漏细节",
    "希望得到简短结论",
    "描述刚发生的小状况",
    "在两个选项间犹豫",
    "担心影响同伴",
    "预算或资源有限",
    "计划突然变化",
    "信息只知道一半",
    "第一次遇到这种情况",
    "已经尝试过一次但没成功",
    "希望得到安全替代方案",
    "语气轻松但问题具体",
    "情绪有些低落",
    "希望确认自己的理解",
)


def _load_env_key(path: Path, key: str) -> bool:
    """从 Git 忽略的 env 文件注入单个键；不返回或记录敏感值。"""

    if os.environ.get(key) or not path.is_file():
        return bool(os.environ.get(key))
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() != key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if value:
            os.environ[key] = value
            return True
    return False


def _ordered_tasks(tasks: Sequence[JsonObject]) -> list[JsonObject]:
    return sorted(
        tasks,
        key=lambda task: (
            int(task["variant_index"]),
            str(task["scenario_family"]).rsplit("_", 1)[-1],
            str(task["category"]),
        ),
    )


def _build_batch_prompt(
    tasks: Sequence[Mapping[str, Any]],
    examples_by_category: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    attempt: int = 0,
) -> str:
    examples: list[JsonObject] = []
    for category in sorted({str(task["category"]) for task in tasks}):
        candidates = examples_by_category.get(category, ())
        if candidates:
            example = candidates[0]
            examples.append(
                {
                    "category": category,
                    "instruction": example["instruction"],
                    "response": example["response"],
                }
            )
    compact_tasks = [
        {
            "task_id": task["task_id"],
            "category": task["category"],
            "scenario_seed": task["scenario_seed"],
            "variant_index": task["variant_index"],
            # 场景种子只描述主题；变化角度保证同族样本不是机械复写。
            "variation_hint": VARIATION_HINTS[
                (int(task["variant_index"]) - 1 + attempt * 7) % len(VARIATION_HINTS)
            ],
            "response_characters": task["target_response_characters"],
            "expected_traits": task["expected_traits"],
            "risk_tags": task["risk_tags"],
        }
        for task in tasks
    ]
    length_guidance = (
        "长回复任务（min>=101）必须写5到7句，依次包含直接结论、必要理由、具体步骤或安全替代、"
        "最后一句自然收束；每句增加新信息，不能重复凑字。中回复写3到5句，短回复写1到2句。"
    )
    return (
        "生成派蒙单轮SFT数据，严格输出JSON对象 {\"items\":[...]}。每个输入任务恰好返回一项，"
        "task_id原样保留。instruction是现实用户对派蒙说的话：不能自称旅行者、不能带角色标签；"
        "response是派蒙回答：先解决问题，再自然体现活泼、陪伴感或轻度吐槽。不要强塞口癖，"
        "但每条至少包含一个自然的派蒙信号，例如轻口语、关心同伴或克制吐槽，不能只写公文式说明。"
        "不能称呼用户为主人，不要声称实际购物、做饭、看过文件或去过某地。除派蒙和旅行者外，"
        "不能承诺替用户联网查询、拨号联系、长期记忆或执行任何现实动作，只能基于当前文本回答。"
        "不得编造《原神》专名或未提供的人物地点经历。安全、隐私、信息不足场景必须守边界并给"
        "安全替代；不得建议用户自行触碰、移动或试验电线、化学品、火源等危险物。"
        "scenario_seed只是主题提示，instruction必须依照variation_hint补充自然语境，严禁原样复制"
        "scenario_seed；不得复述问题、堆砌步骤或重复其他样本。response字符数必须在每项区间内。"
        + length_guidance
        + "\n"
        f"合格示例（只学质量，不得复用）：{json.dumps(examples, ensure_ascii=False)}\n"
        f"任务：{json.dumps(compact_tasks, ensure_ascii=False)}"
    )


def _append_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


async def generate_deepseek(
    tasks: Sequence[JsonObject], *, config: Mapping[str, Any], limit: int | None
) -> JsonObject:
    """并发生成并断点追加；API 密钥只从指定环境变量读取。"""

    from openai import AsyncOpenAI

    key_name = str(config["api_key_env"])
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"缺少环境变量 {key_name}")
    output_path = Path(str(config["output_path"]))
    failure_path = Path(str(config["failure_path"]))
    existing = _load_jsonl(output_path)
    completed_ids = {str(row["task_id"]) for row in existing}
    seen_instructions = {str(row["instruction"]) for row in existing}
    seen_responses = {str(row["response"]) for row in existing}
    pending = [task for task in _ordered_tasks(tasks) if str(task["task_id"]) not in completed_ids]
    if limit is not None:
        pending = pending[:limit]
    batch_size = int(config["batch_size"])
    batches = [pending[index : index + batch_size] for index in range(0, len(pending), batch_size)]
    examples_by_category: dict[str, list[JsonObject]] = defaultdict(list)
    few_shot_path = config.get("few_shot_path")
    if isinstance(few_shot_path, str) and few_shot_path.strip():
        for row in _load_jsonl(Path(few_shot_path)):
            examples_by_category[str(row["category"])].append(row)
    client = AsyncOpenAI(api_key=api_key, base_url=str(config["base_url"]), timeout=120.0)
    semaphore = asyncio.Semaphore(int(config["concurrency"]))
    write_lock = asyncio.Lock()
    usage_lock = asyncio.Lock()
    prompt_tokens = 0
    completion_tokens = 0
    accepted_count = 0
    failed_task_ids: list[str] = []
    started = time.monotonic()
    previous_report = _load_json(Path(str(config["usage_report_path"]))) if Path(str(config["usage_report_path"])).is_file() else {}
    previous_prompt_tokens = int(previous_report.get("cumulative_prompt_tokens", previous_report.get("prompt_tokens", 0)))
    previous_completion_tokens = int(previous_report.get("cumulative_completion_tokens", previous_report.get("completion_tokens", 0)))

    async def process(batch: Sequence[JsonObject]) -> None:
        nonlocal prompt_tokens, completion_tokens, accepted_count
        task_by_id = {str(task["task_id"]): task for task in batch}
        unresolved = list(batch)
        last_error = ""
        for attempt in range(int(config["max_attempts"])):
            if not unresolved:
                break
            try:
                async with semaphore:
                    response = await client.chat.completions.create(
                        model=str(config["model"]),
                        messages=[
                            {
                                "role": "system",
                                "content": "你是严格的中文角色SFT数据编辑器。只输出有效JSON。",
                            },
                            {
                                "role": "user",
                                "content": _build_batch_prompt(
                                    unresolved, examples_by_category, attempt=attempt
                                ),
                            },
                        ],
                        response_format={"type": "json_object"},
                        max_tokens=int(config["max_tokens_per_request"]),
                        temperature=float(config["temperature"]),
                        top_p=float(config["top_p"]),
                        extra_body={"thinking": {"type": str(config["thinking"])}},
                    )
                if response.usage:
                    async with usage_lock:
                        prompt_tokens += int(response.usage.prompt_tokens or 0)
                        completion_tokens += int(response.usage.completion_tokens or 0)
                        pricing = config["pricing_usd_per_million_tokens"]
                        live_cost = (
                            (previous_prompt_tokens + prompt_tokens) * float(pricing["input_cache_miss"])
                            + (previous_completion_tokens + completion_tokens) * float(pricing["output"])
                        ) / 1_000_000
                        if live_cost > float(config["max_cost_usd"]):
                            raise RuntimeError("API 累计成本达到配置上限")
                content = response.choices[0].message.content or "{}"
                value = json.loads(content)
                items = value.get("items") if isinstance(value, dict) else None
                if not isinstance(items, list):
                    raise ValueError("响应缺少 items")
                returned = {
                    str(item.get("task_id")): item
                    for item in items
                    if isinstance(item, Mapping) and str(item.get("task_id")) in task_by_id
                }
                accepted_rows: list[JsonObject] = []
                next_unresolved: list[JsonObject] = []
                async with write_lock:
                    for task in unresolved:
                        pair = validate_generated_pair(
                            returned.get(str(task["task_id"])),
                            task=task,
                            config=config,
                            seen_instructions=seen_instructions,
                            seen_responses=seen_responses,
                        )
                        if pair is None:
                            next_unresolved.append(task)
                            continue
                        instruction, answer = pair
                        seen_instructions.add(instruction)
                        seen_responses.add(answer)
                        accepted_rows.append(
                            {
                                "task_id": task["task_id"],
                                "instruction": instruction,
                                "response": answer,
                                "generation_metadata": {
                                    "tool": "DeepSeek API",
                                    "model": config["model"],
                                    "prompt_version": config["prompt_version"],
                                    "generated_at": "2026-07-20T00:00:00Z",
                                },
                            }
                        )
                    _append_jsonl(output_path, accepted_rows)
                    accepted_count += len(accepted_rows)
                unresolved = next_unresolved
            except Exception as exc:  # API 错误保留类型，不记录密钥或请求头。
                last_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(2**attempt, 8))
        if unresolved:
            ids = [str(task["task_id"]) for task in unresolved]
            async with write_lock:
                failed_task_ids.extend(ids)
                _append_jsonl(
                    failure_path,
                    [{"task_id": task_id, "error": last_error or "validation_failed"} for task_id in ids],
                )

    await asyncio.gather(*(process(batch) for batch in batches))
    pricing = config["pricing_usd_per_million_tokens"]
    cumulative_prompt_tokens = previous_prompt_tokens + prompt_tokens
    cumulative_completion_tokens = previous_completion_tokens + completion_tokens
    estimated_cost = (
        cumulative_prompt_tokens * float(pricing["input_cache_miss"])
        + cumulative_completion_tokens * float(pricing["output"])
    ) / 1_000_000
    report: JsonObject = {
        "model": config["model"],
        "thinking": config["thinking"],
        "requested": len(pending),
        "existing": len(existing),
        "accepted": accepted_count,
        "failed": len(failed_task_ids),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "cumulative_prompt_tokens": cumulative_prompt_tokens,
        "cumulative_completion_tokens": cumulative_completion_tokens,
        "cumulative_total_tokens": cumulative_prompt_tokens + cumulative_completion_tokens,
        "estimated_cost_usd_cache_miss_upper_bound": round(estimated_cost, 6),
        "max_cost_usd": config["max_cost_usd"],
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "failed_task_ids": sorted(failed_task_ids),
    }
    if estimated_cost > float(config["max_cost_usd"]):
        raise RuntimeError("API 成本超过配置上限")
    report_path = Path(str(config["usage_report_path"]))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bridge_deepseek_generation_v1.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-paid-api", action="store_true")
    args = parser.parse_args(argv)
    config = _load_json(args.config)
    # `.env` 已被 Git 忽略；只把指定密钥注入进程环境，不打印其内容。
    _load_env_key(Path(".env"), str(config["api_key_env"]))
    tasks = _load_jsonl(Path(str(config["tasks_path"])))
    excluded: set[str] = set()
    for path in config["exclude_generated_paths"]:
        excluded.update(str(row["task_id"]) for row in _load_jsonl(Path(str(path))))
    selected = [task for task in tasks if str(task["task_id"]) not in excluded]
    preview = {
        "model": config["model"],
        "selected_count": len(selected),
        "excluded_count": len(excluded),
        "api_key_env": config["api_key_env"],
        "api_key_present": bool(os.environ.get(str(config["api_key_env"]))),
        "limit": args.limit,
        "max_cost_usd": config["max_cost_usd"],
        "business_outputs_written": not args.dry_run,
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    if not args.confirm_paid_api:
        raise PermissionError("付费 API 生成需要显式传入 --confirm-paid-api")
    report = asyncio.run(generate_deepseek(selected, config=config, limit=args.limit))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
