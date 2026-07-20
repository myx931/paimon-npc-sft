"""QLoRA 配置预检与安全命令构建，不负责隐式下载或训练。"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
EXPECTED_ROLES: tuple[str, ...] = ("system", "user", "assistant")
ALLOWED_LORA_TARGET_MODULES: frozenset[str] = frozenset(
    {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
)


def swift_executable_path() -> Path | None:
    """优先使用 PATH，其次使用项目虚拟环境，避免依赖交互式 shell 激活。"""

    discovered = shutil.which("swift")
    if discovered:
        return Path(discovered)
    local = Path(".venv/bin/swift")
    return local if local.is_file() else None


def load_config(path: Path) -> JsonObject:
    """读取 JSON 配置。JSON 用于避免初始化阶段引入 YAML 依赖。"""

    with path.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("训练配置必须是 JSON object")
    return payload


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"缺少配置段: {name}")
    return value


def _relative_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} 必须是非空相对路径")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{field} 不得使用绝对路径或上级目录")
    return path


def validate_config(config: Mapping[str, Any]) -> None:
    """验证项目已决定的 Qwen3.5-2B 4-bit QLoRA 安全约束。"""

    model = _section(config, "model")
    data = _section(config, "data")
    quantization = _section(config, "quantization")
    lora = _section(config, "lora")
    training = _section(config, "training")

    if config.get("framework") != "ms-swift" or config.get("task") != "sft":
        raise ValueError("framework/task 必须为 ms-swift/sft")
    if model.get("id") != "Qwen/Qwen3.5-2B":
        raise ValueError("基础模型必须为 Qwen/Qwen3.5-2B")
    revision = model.get("revision")
    if not isinstance(revision, str) or not REVISION_PATTERN.fullmatch(revision):
        raise ValueError("model.revision 必须固定为 40 位提交哈希")
    if model.get("template") != "qwen3_5":
        raise ValueError("Qwen3.5 必须使用 qwen3_5 模板")
    if model.get("torch_dtype") != "bfloat16":
        raise ValueError("第一版计算类型固定为 bfloat16")
    _relative_path(model.get("cache_dir"), field="model.cache_dir")
    if model.get("local_files_only") is not True:
        raise ValueError("正式训练必须优先使用已校验的本地模型缓存")

    _relative_path(data.get("train_path"), field="data.train_path")
    _relative_path(data.get("validation_path"), field="data.validation_path")
    _relative_path(config.get("output_dir"), field="output_dir")
    if data.get("strict") is not True:
        raise ValueError("数据预处理必须开启 strict")
    if data.get("max_length") not in {256, 1024}:
        raise ValueError("max_length 仅允许使用已审计的 256 或兼容旧配置的 1024")

    if quantization.get("method") != "bnb" or quantization.get("bits") != 4:
        raise ValueError("量化必须为 4-bit BNB")
    if quantization.get("quant_type") != "nf4":
        raise ValueError("4-bit 量化类型必须为 NF4")
    if quantization.get("compute_dtype") != "bfloat16":
        raise ValueError("BNB 计算类型必须为 bfloat16")
    if quantization.get("use_double_quant") is not True:
        raise ValueError("必须启用 BNB double quant")

    target_modules = lora.get("target_modules")
    if target_modules != "all-linear" and not (
        isinstance(target_modules, list)
        and target_modules
        and all(
            isinstance(module, str) and module in ALLOWED_LORA_TARGET_MODULES
            for module in target_modules
        )
        and len(target_modules) == len(set(target_modules))
    ):
        raise ValueError("LoRA target_modules 必须为 all-linear 或无重复的受支持模块列表")
    if not isinstance(lora.get("rank"), int) or int(lora["rank"]) <= 0:
        raise ValueError("LoRA rank 必须为正整数")
    if not isinstance(lora.get("alpha"), int) or int(lora["alpha"]) <= 0:
        raise ValueError("LoRA alpha 必须为正整数")

    if training.get("packing") is not False or training.get("padding_free") is not False:
        raise ValueError("Qwen3.5 第一版必须关闭 packing 和 padding_free")
    if training.get("seed") != 42:
        raise ValueError("第一版训练随机种子固定为 42")
    if training.get("add_non_thinking_prefix") is not True:
        raise ValueError("角色对话训练必须固定为 non-thinking 模式")


def _load_jsonl(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} 必须是 JSON object")
            rows.append(value)
    return rows


def validate_messages_dataset(path: Path) -> JsonObject:
    """离线检查 ms-swift messages JSONL 的最小结构和来源字段。"""

    if not path.is_file():
        raise FileNotFoundError(f"数据文件不存在: {path}")
    rows = _load_jsonl(path)
    if not rows:
        raise ValueError(f"数据文件为空: {path}")

    source_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=1):
        for field in ("source_id", "source_url", "source_version"):
            if not isinstance(row.get(field), str) or not str(row[field]).strip():
                raise ValueError(f"{path}:{row_number} 缺少来源字段 {field}")
        source_ids.add(str(row["source_id"]))
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{path}:{row_number} messages 必须正好包含三条消息")
        roles = tuple(
            message.get("role") if isinstance(message, dict) else None
            for message in messages
        )
        if roles != EXPECTED_ROLES:
            raise ValueError(f"{path}:{row_number} 消息角色顺序必须为 {EXPECTED_ROLES}")
        if any(
            not isinstance(message.get("content"), str)
            or not str(message["content"]).strip()
            for message in messages
            if isinstance(message, dict)
        ):
            raise ValueError(f"{path}:{row_number} 消息内容不能为空")
    return {"record_count": len(rows), "source_ids": sorted(source_ids)}


def preflight(
    config: Mapping[str, Any], *, train_path: Path, validation_path: Path
) -> JsonObject:
    """运行不依赖 ms-swift、模型或 GPU 的离线预检。"""

    validate_config(config)
    train = validate_messages_dataset(train_path)
    validation = validate_messages_dataset(validation_path)
    overlap = sorted(set(train["source_ids"]) & set(validation["source_ids"]))
    if overlap:
        raise ValueError(f"训练集和验证集 source_id 泄漏: {overlap}")
    return {
        "passed": True,
        "train": {
            "record_count": train["record_count"],
            "source_id_count": len(train["source_ids"]),
        },
        "validation": {
            "record_count": validation["record_count"],
            "source_id_count": len(validation["source_ids"]),
        },
        "source_id_overlap": overlap,
        "swift_executable_available": swift_executable_path() is not None,
        "model_download_attempted": False,
        "gpu_training_started": False,
    }


def local_model_snapshot(config: Mapping[str, Any]) -> Path:
    """解析并验证固定 revision 的项目本地模型快照。"""

    model = _section(config, "model")
    cache_dir = _relative_path(model.get("cache_dir"), field="model.cache_dir")
    model_id = str(model["id"]).replace("/", "--")
    snapshot = cache_dir / "hub" / f"models--{model_id}" / "snapshots" / str(model["revision"])
    required = (
        snapshot / "config.json",
        snapshot / "tokenizer.json",
        snapshot / "model.safetensors-00001-of-00001.safetensors",
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"本地模型快照不完整: {missing}")
    return snapshot


def _bool(value: Any) -> str:
    return "true" if value is True else "false"


def _target_module_args(value: Any) -> list[str]:
    """ms-swift 的 target_modules 使用 nargs，列表配置需展开为多个 CLI 参数。"""

    if isinstance(value, list):
        return [str(module) for module in value]
    return [str(value)]


def build_command(
    config: Mapping[str, Any],
    *,
    train_path: Path,
    validation_path: Path,
    output_dir: Path,
    local_model_path: Path | None = None,
    swift_path: Path | None = None,
) -> list[str]:
    """将已验证配置映射为 ms-swift CLI 参数。"""

    validate_config(config)
    model = _section(config, "model")
    data = _section(config, "data")
    quantization = _section(config, "quantization")
    lora = _section(config, "lora")
    training = _section(config, "training")
    model_args = ["--model", local_model_path.as_posix()] if local_model_path else [
        "--model", str(model["id"]), "--model_revision", str(model["revision"])
    ]
    return [
        (swift_path.as_posix() if swift_path is not None else "swift"), "sft",
        *model_args,
        "--template", str(model["template"]),
        "--dataset", train_path.as_posix(),
        "--val_dataset", validation_path.as_posix(),
        "--split_dataset_ratio", "0",
        "--strict", _bool(data["strict"]),
        "--tuner_type", "lora",
        "--torch_dtype", str(model["torch_dtype"]),
        "--quant_method", str(quantization["method"]),
        "--quant_bits", str(quantization["bits"]),
        "--bnb_4bit_compute_dtype", str(quantization["compute_dtype"]),
        "--bnb_4bit_quant_type", str(quantization["quant_type"]),
        "--bnb_4bit_use_double_quant", _bool(quantization["use_double_quant"]),
        "--lora_rank", str(lora["rank"]),
        "--lora_alpha", str(lora["alpha"]),
        "--lora_dropout", str(lora["dropout"]),
        "--target_modules", *_target_module_args(lora["target_modules"]),
        "--num_train_epochs", str(training["num_train_epochs"]),
        "--per_device_train_batch_size", str(training["per_device_train_batch_size"]),
        "--per_device_eval_batch_size", str(training["per_device_eval_batch_size"]),
        "--gradient_accumulation_steps", str(training["gradient_accumulation_steps"]),
        "--gradient_checkpointing", _bool(training["gradient_checkpointing"]),
        "--learning_rate", str(training["learning_rate"]),
        "--max_length", str(data["max_length"]),
        "--warmup_ratio", str(training["warmup_ratio"]),
        "--eval_steps", str(training["eval_steps"]),
        "--save_steps", str(training["save_steps"]),
        "--save_total_limit", str(training["save_total_limit"]),
        "--logging_steps", str(training["logging_steps"]),
        "--seed", str(training["seed"]),
        "--data_seed", str(training["seed"]),
        "--packing", _bool(training["packing"]),
        "--padding_free", _bool(training["padding_free"]),
        "--add_non_thinking_prefix", _bool(training["add_non_thinking_prefix"]),
        "--output_dir", output_dir.as_posix(),
        "--add_version", "true",
        "--report_to", "none",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="预检或显式启动 QLoRA 训练")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/qwen3_5_2b_qlora.json")
    )
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--val-dataset", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--preflight-report",
        type=Path,
        help="只写离线预检报告并退出；不会下载模型或启动训练",
    )
    parser.add_argument(
        "--confirm-gpu-training",
        action="store_true",
        help="明确授权模型下载和 GPU 训练；无此参数绝不执行",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    data = _section(config, "data")
    train_path = args.dataset or Path(str(data["train_path"]))
    validation_path = args.val_dataset or Path(str(data["validation_path"]))
    output_dir = args.output_dir or Path(str(config["output_dir"]))
    report = preflight(config, train_path=train_path, validation_path=validation_path)
    try:
        snapshot = local_model_snapshot(config)
    except FileNotFoundError:
        snapshot = None
    report["local_model_available"] = snapshot is not None
    report["local_model_snapshot"] = snapshot.as_posix() if snapshot is not None else None
    command = build_command(
        config,
        train_path=train_path,
        validation_path=validation_path,
        output_dir=output_dir,
        # 显式传入项目内快照，避免 ms-swift 对 Hub ID 做远程校验。
        local_model_path=snapshot,
        swift_path=swift_executable_path(),
    )

    command_preview = f"USE_HF=1 {shlex.join(command)}"
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"命令预览: {command_preview}")
    if args.dry_run:
        return 0
    if args.preflight_report is not None:
        payload = {**report, "command_preview": command_preview, "preflight_only": True}
        args.preflight_report.parent.mkdir(parents=True, exist_ok=True)
        args.preflight_report.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0
    if not args.confirm_gpu_training:
        raise PermissionError("未提供 --confirm-gpu-training，拒绝下载模型或启动训练")
    if swift_executable_path() is None:
        raise FileNotFoundError("未安装 ms-swift，无法启动训练")

    if snapshot is None:
        raise FileNotFoundError("配置要求仅使用本地模型，但固定 revision 快照不完整")

    environment = os.environ.copy()
    environment["USE_HF"] = "1"
    environment["HF_HOME"] = str(Path(str(_section(config, "model")["cache_dir"])).resolve())
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    subprocess.run(command, check=True, env=environment)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
