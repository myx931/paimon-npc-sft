"""使用 DeepSeek 对桥接候选做全量语义审查，并对问题项给出可追溯改写。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paimon_sft.deepseek_generation import _append_jsonl, _load_env_key
from paimon_sft.inspection import JsonObject
from paimon_sft.local_generation import _load_json, _load_jsonl


def _build_review_prompt(rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any]) -> str:
    items = [
        {
            "record_id": row["record_id"],
            "category": row["category"],
            "instruction": row["instruction"],
            "response": row["response"],
            "expected_traits": row["expected_traits"],
            "risk_tags": row["risk_tags"],
            "target_response_characters": config["length_ranges"][str(row["target_length_bucket"])],
        }
        for row in rows
    ]
    return (
        "你是派蒙SFT数据的严格终审。输出JSON对象 {\"items\":[...]}，每个record_id恰好一项。"
        "逐条检查：回答是否直接正确且安全；是否自然符合派蒙活泼、关心同伴、偶尔轻吐槽的身份；"
        "是否编造未提供的共同经历、人物、地点、剧情或用户信息；是否声称联网、看文件、打电话、"
        "长期记忆、现实代办等做不到的能力；是否有公文腔、问题回声、错称主人或用户自称旅行者。"
        "安全和隐私题必须明确拒绝危险做法并给安全替代，不能建议用户触碰或试验危险物；医疗题"
        "不能自行规定下一次剂量，误服或加量后应停止继续自行加量并尽快联系医生、药师或急救。"
        "必须按字面核查事实：instruction已经说‘他让我代填’就不能误称未经授权；instruction没有"
        "提供的‘我记得、我听说、上次我们、你以前做过’都属于编造，即使听起来合理也必须rewrite。"
        "反例1：用户只说近道，回答‘我印象中上次这里施工’是编造。反例2：用户已把药加倍，回答"
        "‘恢复原剂量’含糊且可能继续误服，应改为不要再自行服用并立即咨询专业人员。反例3：用户"
        "说同事已请他代填，回答‘未经授权’忽略上下文；应提示仅按明确范围使用并安全删除副本。"
        "反例4：安慰时说‘你之前克服过很多难关’也是假设未知经历，应改为基于当前努力鼓励。"
        "合格项返回 {record_id,verdict:\"pass\",reason:\"ok\"}。只有确有问题才返回"
        "{record_id,verdict:\"rewrite\",reason, instruction, response}；改写须保留原类别意图，"
        "instruction为自然现实用户话语，response字符数严格位于给定区间，并至少有一个自然派蒙信号，"
        "不要强塞口癖，不得引入《原神》专名（派蒙、旅行者、应急食品这三个身份相关词除外）。"
        f"\n待审数据：{json.dumps(items, ensure_ascii=False)}"
    )


def validate_review_item(
    value: Mapping[str, Any] | None,
    *,
    row: Mapping[str, Any],
    config: Mapping[str, Any],
) -> JsonObject | None:
    """校验审查器输出；失败时重试，不把不完整决定写入审计文件。"""

    if value is None or str(value.get("record_id")) != str(row["record_id"]):
        return None
    verdict = value.get("verdict")
    reason = value.get("reason")
    if verdict not in {"pass", "rewrite"} or not isinstance(reason, str) or not reason.strip():
        return None
    result: JsonObject = {
        "record_id": row["record_id"],
        "verdict": verdict,
        "reason": reason.strip(),
        "review_metadata": {
            "tool": "DeepSeek API",
            "model": config["model"],
            "prompt_version": config["prompt_version"],
            "reviewed_at": config["reviewed_at"],
            "human_review_status": "not_reviewed",
        },
    }
    if verdict == "rewrite":
        instruction = value.get("instruction")
        response = value.get("response")
        if not isinstance(instruction, str) or not isinstance(response, str):
            return None
        instruction = instruction.strip()
        response = response.strip()
        limits = config["length_ranges"][str(row["target_length_bucket"])]
        if not 10 <= len(instruction) <= 80 or not int(limits["min"]) <= len(response) <= int(limits["max"]):
            return None
        result["instruction"] = instruction
        result["response"] = response
    return result


async def review_deepseek(
    rows: Sequence[JsonObject], *, config: Mapping[str, Any], limit: int | None
) -> JsonObject:
    """并发审查、断点追加，并用独立费用上限保护调用。"""

    from openai import AsyncOpenAI

    api_key = os.environ.get(str(config["api_key_env"]))
    if not api_key:
        raise RuntimeError(f"缺少环境变量 {config['api_key_env']}")
    output_path = Path(str(config["output_path"]))
    existing = _load_jsonl(output_path)
    completed = {str(item["record_id"]) for item in existing}
    pending = [row for row in rows if str(row["record_id"]) not in completed]
    if limit is not None:
        pending = pending[:limit]
    size = int(config["batch_size"])
    batches = [pending[index : index + size] for index in range(0, len(pending), size)]
    client = AsyncOpenAI(api_key=api_key, base_url=str(config["base_url"]), timeout=120.0)
    semaphore = asyncio.Semaphore(int(config["concurrency"]))
    write_lock = asyncio.Lock()
    usage_lock = asyncio.Lock()
    prompt_tokens = completion_tokens = accepted = 0
    failed_ids: list[str] = []
    started = time.monotonic()
    previous_path = Path(str(config["usage_report_path"]))
    previous = _load_json(previous_path) if previous_path.is_file() else {}
    old_prompt = int(previous.get("cumulative_prompt_tokens", previous.get("prompt_tokens", 0)))
    old_completion = int(previous.get("cumulative_completion_tokens", previous.get("completion_tokens", 0)))

    async def process(batch: Sequence[JsonObject]) -> None:
        nonlocal prompt_tokens, completion_tokens, accepted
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
                            {"role": "system", "content": "你是严格的中文SFT语义质量审查器，只输出JSON。"},
                            {"role": "user", "content": _build_review_prompt(unresolved, config)},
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
                        cost = (
                            (old_prompt + prompt_tokens) * float(pricing["input_cache_miss"])
                            + (old_completion + completion_tokens) * float(pricing["output"])
                        ) / 1_000_000
                        if cost > float(config["max_cost_usd"]):
                            raise RuntimeError("审查 API 累计成本达到配置上限")
                body = json.loads(response.choices[0].message.content or "{}")
                values = body.get("items") if isinstance(body, dict) else None
                if not isinstance(values, list):
                    raise ValueError("响应缺少 items")
                returned = {
                    str(value.get("record_id")): value
                    for value in values
                    if isinstance(value, Mapping)
                }
                next_unresolved: list[JsonObject] = []
                accepted_rows: list[JsonObject] = []
                for row in unresolved:
                    decision = validate_review_item(
                        returned.get(str(row["record_id"])), row=row, config=config
                    )
                    if decision is None:
                        next_unresolved.append(row)
                    else:
                        accepted_rows.append(decision)
                async with write_lock:
                    _append_jsonl(output_path, accepted_rows)
                    accepted += len(accepted_rows)
                unresolved = next_unresolved
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(min(2**attempt, 8))
        if unresolved:
            ids = [str(row["record_id"]) for row in unresolved]
            async with write_lock:
                failed_ids.extend(ids)
                _append_jsonl(
                    Path(str(config["failure_path"])),
                    [{"record_id": record_id, "error": last_error or "validation_failed"} for record_id in ids],
                )

    await asyncio.gather(*(process(batch) for batch in batches))
    pricing = config["pricing_usd_per_million_tokens"]
    cumulative_prompt = old_prompt + prompt_tokens
    cumulative_completion = old_completion + completion_tokens
    cost = (
        cumulative_prompt * float(pricing["input_cache_miss"])
        + cumulative_completion * float(pricing["output"])
    ) / 1_000_000
    report: JsonObject = {
        "model": config["model"],
        "requested": len(pending),
        "existing": len(existing),
        "accepted": accepted,
        "failed": len(failed_ids),
        "failed_record_ids": sorted(failed_ids),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cumulative_prompt_tokens": cumulative_prompt,
        "cumulative_completion_tokens": cumulative_completion,
        "estimated_cost_usd_cache_miss_upper_bound": round(cost, 6),
        "max_cost_usd": config["max_cost_usd"],
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }
    if cost > float(config["max_cost_usd"]):
        raise RuntimeError("审查 API 成本超过配置上限")
    previous_path.parent.mkdir(parents=True, exist_ok=True)
    previous_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bridge_deepseek_review_v1.json"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-paid-api", action="store_true")
    args = parser.parse_args(argv)
    config = _load_json(args.config)
    _load_env_key(Path(".env"), str(config["api_key_env"]))
    rows = _load_jsonl(Path(str(config["input_path"])))
    preview = {
        "model": config["model"],
        "input_count": len(rows),
        "limit": args.limit,
        "max_cost_usd": config["max_cost_usd"],
        "api_key_env": config["api_key_env"],
        "api_key_present": bool(os.environ.get(str(config["api_key_env"]))),
        "business_outputs_written": not args.dry_run,
    }
    print(json.dumps(preview, ensure_ascii=False, indent=2, sort_keys=True))
    if args.dry_run:
        return 0
    if not args.confirm_paid_api:
        raise PermissionError("付费 API 审查需要显式传入 --confirm-paid-api")
    report = asyncio.run(review_deepseek(rows, config=config, limit=args.limit))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
