"""QLoRA 配置与安全训练入口测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from paimon_sft.training_plan import (
    build_command,
    load_config,
    local_model_snapshot,
    main,
    preflight,
    validate_config,
    validate_messages_dataset,
)

CONFIG_PATH = Path("configs/qwen3_5_2b_qlora.json")
V2_CONFIG_PATH = Path("configs/qwen3_5_2b_qlora_v2.json")
V3_CONFIG_PATH = Path("configs/qwen3_5_2b_qlora_v3.json")
TRAIN_FIXTURE = Path("data/fixtures/ms_swift_train_sample.jsonl")
VALIDATION_FIXTURE = Path("data/fixtures/ms_swift_validation_sample.jsonl")


def test_checked_in_training_config_is_valid() -> None:
    config = load_config(CONFIG_PATH)

    validate_config(config)

    assert config["model"]["revision"] == "15852e8c16360a2fea060d615a32b45270f8a8fc"
    assert config["training"]["packing"] is False
    assert config["training"]["padding_free"] is False
    assert config["data"]["train_path"] == "data/processed/genshin_data_reviewed/train.jsonl"
    assert config["training"]["eval_steps"] == 500
    assert config["training"]["per_device_train_batch_size"] == 8
    assert config["training"]["per_device_eval_batch_size"] == 8
    assert config["training"]["gradient_accumulation_steps"] == 1
    assert config["training"]["gradient_checkpointing"] is False
    assert config["model"]["local_files_only"] is True


def test_v2_training_config_is_conservative_and_valid() -> None:
    config = load_config(V2_CONFIG_PATH)

    validate_config(config)
    command = build_command(
        config,
        train_path=Path(config["data"]["train_path"]),
        validation_path=Path(config["data"]["validation_path"]),
        output_dir=Path(config["output_dir"]),
    )

    assert config["training"]["num_train_epochs"] == 1
    assert config["training"]["learning_rate"] == 0.00002
    assert config["lora"]["rank"] == 8
    target_index = command.index("--target_modules")
    assert command[target_index + 1] == "all-linear"


def test_v3_training_config_uses_requested_attention_lora_and_mixed_data() -> None:
    config = load_config(V3_CONFIG_PATH)

    validate_config(config)
    command = build_command(
        config,
        train_path=Path(config["data"]["train_path"]),
        validation_path=Path(config["data"]["validation_path"]),
        output_dir=Path(config["output_dir"]),
    )

    assert config["data"]["max_length"] == 256
    assert config["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert config["lora"]["rank"] == 8
    assert config["training"]["learning_rate"] == 0.00002
    assert config["training"]["num_train_epochs"] == 1
    target_index = command.index("--target_modules")
    assert command[target_index + 1 : target_index + 5] == ["q_proj", "k_proj", "v_proj", "o_proj"]


def test_preflight_validates_messages_and_source_isolation() -> None:
    report = preflight(
        load_config(CONFIG_PATH),
        train_path=TRAIN_FIXTURE,
        validation_path=VALIDATION_FIXTURE,
    )

    assert report["passed"] is True
    assert report["train"]["record_count"] == 2
    assert report["validation"]["record_count"] == 1
    assert report["source_id_overlap"] == []
    assert report["model_download_attempted"] is False
    assert report["gpu_training_started"] is False


def test_preflight_rejects_cross_split_source_id(tmp_path: Path) -> None:
    validation = tmp_path / "validation.jsonl"
    first_train_row = TRAIN_FIXTURE.read_text(encoding="utf-8").splitlines()[0]
    validation.write_text(f"{first_train_row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="source_id 泄漏"):
        preflight(
            load_config(CONFIG_PATH),
            train_path=TRAIN_FIXTURE,
            validation_path=validation,
        )


def test_command_contains_qlora_and_reproducibility_flags() -> None:
    command = build_command(
        load_config(CONFIG_PATH),
        train_path=TRAIN_FIXTURE,
        validation_path=VALIDATION_FIXTURE,
        output_dir=Path("outputs/test"),
    )
    rendered = " ".join(command)

    assert "--quant_method bnb" in rendered
    assert "--quant_bits 4" in rendered
    assert "--bnb_4bit_quant_type nf4" in rendered
    assert "--packing false" in rendered
    assert "--padding_free false" in rendered
    assert "--model_revision 15852e8c16360a2fea060d615a32b45270f8a8fc" in rendered


def test_command_can_use_explicit_local_snapshot() -> None:
    snapshot = Path(".cache/huggingface/snapshots/fixed-revision")
    command = build_command(
        load_config(CONFIG_PATH),
        train_path=TRAIN_FIXTURE,
        validation_path=VALIDATION_FIXTURE,
        output_dir=Path("outputs/test"),
        local_model_path=snapshot,
    )

    model_index = command.index("--model")
    assert command[model_index + 1] == snapshot.as_posix()
    assert "--model_revision" not in command


def test_dry_run_never_starts_training(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    called = False

    def forbidden_run(*args: object, **kwargs: object) -> None:
        nonlocal called
        called = True
        raise AssertionError("dry-run 不得调用 subprocess")

    monkeypatch.setattr("paimon_sft.training_plan.subprocess.run", forbidden_run)

    result = main(
        [
            "--dataset",
            str(TRAIN_FIXTURE),
            "--val-dataset",
            str(VALIDATION_FIXTURE),
            "--dry-run",
        ]
    )

    assert result == 0
    assert called is False
    output = capsys.readouterr().out
    assert '"model_download_attempted": false' in output
    assert "命令预览: USE_HF=1" in output
    assert "swift sft" in output


def test_non_dry_run_requires_explicit_confirmation() -> None:
    with pytest.raises(PermissionError, match="--confirm-gpu-training"):
        main(
            [
                "--dataset",
                str(TRAIN_FIXTURE),
                "--val-dataset",
                str(VALIDATION_FIXTURE),
            ]
        )


def test_preflight_report_writes_without_starting_training(tmp_path: Path) -> None:
    report_path = tmp_path / "preflight.json"

    result = main(
        [
            "--dataset",
            str(TRAIN_FIXTURE),
            "--val-dataset",
            str(VALIDATION_FIXTURE),
            "--preflight-report",
            str(report_path),
        ]
    )

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert result == 0
    assert payload["preflight_only"] is True
    assert payload["gpu_training_started"] is False


def test_local_model_snapshot_validates_required_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(CONFIG_PATH)
    monkeypatch.chdir(tmp_path)
    config["model"]["cache_dir"] = "cache"
    snapshot = (
        tmp_path
        / "cache"
        / "hub"
        / "models--Qwen--Qwen3.5-2B"
        / "snapshots"
        / str(config["model"]["revision"])
    )
    snapshot.mkdir(parents=True)
    for name in (
        "config.json",
        "tokenizer.json",
        "model.safetensors-00001-of-00001.safetensors",
    ):
        (snapshot / name).write_text("fixture", encoding="utf-8")

    assert local_model_snapshot(config) == Path("cache/hub/models--Qwen--Qwen3.5-2B/snapshots") / str(config["model"]["revision"])
