"""Validate or launch an R3-06 robust Student run.

The default local operation is ``--dry-run``.  Actual optimization is intended
for the documented Kaggle environment and is deliberately never started by a
dry run.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.student.io import file_sha256
from medtext2kg.student.models import StudentMessage, StudentSFTRecord
from medtext2kg.student.r3_mixture import load_r3_mixture_config
from medtext2kg.student.r3_training_data import (
    build_frozen_index_context,
    build_model_visible_messages,
    load_r3_training_jsonl,
    verify_frozen_retrieval_index,
)
from medtext2kg.student.r3_training_models import (
    R3TrainingConfig,
    R3TrainingRunManifest,
)


class R3TrainingScriptError(ValueError):
    """R3 training validation or output safety failed."""


def _parent_model_file(path: Path) -> Path:
    """Return the frozen adapter weights file whose SHA is in the R2 protocol."""
    if path.is_file():
        return path
    if path.is_dir():
        for name in ("adapter_model.safetensors", "adapter_model.bin"):
            candidate = path / name
            if candidate.is_file():
                return candidate
    raise R3TrainingScriptError(
        f"R3 parent adapter must contain adapter_model.safetensors or adapter_model.bin: {path}"
    )


def validate_parent_identity(
    config: R3TrainingConfig,
    *,
    require_artifact: bool,
    parent_adapter_path: Path | None = None,
) -> dict[str, object]:
    """Validate the declared R2 parent without loading model weights.

    Dry runs may be performed before large Kaggle artifacts are downloaded, but
    a full training invocation never falls back to a raw base model.
    """
    declared = Path(parent_adapter_path or config.parent.parent_adapter_path)
    if not str(declared).strip():
        raise R3TrainingScriptError("R3 parent adapter path is empty")
    result: dict[str, object] = {
        **config.parent.model_dump(mode="json"),
        "resolved_path": str(declared),
        "available": declared.exists(),
    }
    if not declared.exists():
        if require_artifact:
            raise R3TrainingScriptError(
                f"R3 parent adapter is required for full training but is missing: {declared}"
            )
        result["status"] = "declared_but_not_available_locally"
        return result
    if not declared.is_dir():
        raise R3TrainingScriptError(f"R3 parent adapter path must be a directory: {declared}")
    try:
        weights = _parent_model_file(declared)
        actual = file_sha256(weights)
    except OSError as exc:
        raise R3TrainingScriptError(f"Unable to read R3 parent adapter {declared}: {exc}") from exc
    expected = config.parent.parent_adapter_sha256
    if actual != expected:
        raise R3TrainingScriptError(
            f"R3 parent adapter SHA-256 mismatch: expected {expected}, got {actual} ({weights})"
        )
    adapter_config = declared / "adapter_config.json"
    if not adapter_config.is_file():
        raise R3TrainingScriptError(f"R3 parent adapter is missing adapter_config.json: {declared}")
    try:
        payload = json.loads(adapter_config.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R3TrainingScriptError(
            f"R3 parent adapter has malformed adapter_config.json: {adapter_config}"
        ) from exc
    declared_base = payload.get("base_model_name_or_path")
    if declared_base is not None and declared_base != config.parent.parent_base_model:
        raise R3TrainingScriptError(
            "R3 parent adapter base model mismatch: "
            f"expected {config.parent.parent_base_model}, got {declared_base}"
        )
    result.update({"status": "verified", "weights_path": str(weights), "weights_sha256": actual})
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--train-data", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--mixture-config",
        type=Path,
        default=Path("configs/student/r3_robust_mixture_v1.yaml"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--parent-adapter-path",
        type=Path,
        help="Optional local path to the declared frozen parent adapter; its R2 SHA is required.",
    )
    return parser.parse_args()


def load_training_config(path: str | Path) -> R3TrainingConfig:
    try:
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return R3TrainingConfig.model_validate(payload)
    except Exception as exc:
        raise R3TrainingScriptError(f"Unable to load R3 training config {path}: {exc}") from exc


def _check_output_safety(output_dir: Path, *, resume: bool, identity: dict[str, object]) -> None:
    if any(
        part.casefold() == "r2" or part.casefold().startswith("r2_") for part in output_dir.parts
    ):
        raise R3TrainingScriptError(
            f"R3 output may not point at an R2 artifact directory: {output_dir}"
        )
    entries = tuple(output_dir.iterdir()) if output_dir.is_dir() else ()
    if not entries:
        return
    manifest_path = output_dir / "training_run_manifest.json"
    if not resume:
        raise R3TrainingScriptError(
            f"R3 output directory is non-empty: {output_dir}; use --resume only for the same run"
        )
    if not manifest_path.is_file():
        raise R3TrainingScriptError("resume requires training_run_manifest.json")
    try:
        existing = R3TrainingRunManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise R3TrainingScriptError(f"invalid R3 training manifest: {exc}") from exc
    existing_identity = existing.model_dump(mode="json", exclude={"software"})
    requested_identity = {key: value for key, value in identity.items() if key in existing_identity}
    mismatches = sorted(
        key for key, value in requested_identity.items() if existing_identity.get(key) != value
    )
    if mismatches:
        raise R3TrainingScriptError(f"incompatible R3 resume identity: {mismatches}")


def validate_dry_run(
    *,
    config: R3TrainingConfig,
    config_path: Path,
    train_data: Path,
    mixture_config_path: Path,
    output_dir: Path,
    resume: bool,
    parent_adapter_path: Path | None = None,
) -> dict[str, object]:
    mixture_config = load_r3_mixture_config(mixture_config_path)
    parent_identity = validate_parent_identity(
        config, require_artifact=False, parent_adapter_path=parent_adapter_path
    )
    if config.mixture_id != mixture_config.mixture_id:
        raise R3TrainingScriptError("training config references a different mixture identity")
    records = list(load_r3_training_jsonl(train_data))
    if not records:
        raise R3TrainingScriptError("training data is empty")
    expected_regime = (
        "robust_text_only_kd"
        if config.training_id == "r3_robust_text_only_kd_v1"
        else "robust_ontology_aware_kd"
    )
    context = None
    if expected_regime == "robust_ontology_aware_kd":
        verify_frozen_retrieval_index(mixture_config.retrieval_index_dir)
        context = build_frozen_index_context(mixture_config.retrieval_index_dir)
    for record in records:
        if record.source_split != "train":
            raise R3TrainingScriptError("training data contains a non-train record")
        build_model_visible_messages(
            record,
            ontology_context=context,
            training_regime=expected_regime,
        )
    identity = {
        "training_id": config.training_id,
        "training_config_sha256": file_sha256(config_path),
        "mixture_sha256": file_sha256(train_data),
        "base_model": config.base_model,
        "tokenizer": config.tokenizer,
        "prompt_id": config.prompt_id,
        "target_contract_id": config.target_contract_id,
        "seed": config.seed,
        "parent": config.parent.model_dump(mode="json"),
        "parent_model_id": config.parent_model_id,
        "parent_training_id": config.parent_training_id,
        "parent_adapter_path": config.parent_adapter_path,
        "parent_adapter_sha256": config.parent_adapter_sha256,
        "validation_policy": config.validation_policy.model_dump(mode="json"),
    }
    _check_output_safety(output_dir, resume=resume, identity=identity)
    return {
        "dry_run": True,
        "training_id": config.training_id,
        "record_count": len(records),
        "training_config_sha256": identity["training_config_sha256"],
        "mixture_sha256": identity["mixture_sha256"],
        "model_visible_regime": expected_regime,
        "base_model": config.base_model,
        "tokenizer": config.tokenizer,
        "seed": config.seed,
        "parent_identity": parent_identity,
        "validation_policy": config.validation_policy.model_dump(mode="json"),
        "output_dir": str(output_dir),
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform()},
    }


def execute_training(
    *,
    config: R3TrainingConfig,
    config_path: Path,
    train_data: Path,
    mixture_config_path: Path,
    output_dir: Path,
    resume: bool,
    parent_adapter_path: Path | None = None,
) -> dict[str, object]:
    """Run the existing R2 LoRA/Trainer stack with R3-rendered records.

    Imports are intentionally lazy so dry-run and unit tests never require
    CUDA, bitsandbytes, or model weights.
    """
    parent_identity = validate_parent_identity(
        config, require_artifact=True, parent_adapter_path=parent_adapter_path
    )
    parent_path = Path(str(parent_identity["resolved_path"]))
    try:
        from transformers import Trainer, TrainingArguments

        from medtext2kg.student.r3_training_data import model_visible_payload
        from medtext2kg.training.dataset import TokenizedStudentDataset
        from medtext2kg.training.kd_text_only_training import (
            preprocess_student_kd_text_only_records,
        )
        from medtext2kg.training.kd_training import (
            load_kd_lora_model,
            preprocess_student_kd_records,
        )
        from medtext2kg.training.sft import TargetOnlyDataCollator, set_training_seed
    except ImportError as exc:
        raise R3TrainingScriptError(
            "Student training dependencies are unavailable; install the student extra"
        ) from exc

    mixture_config = load_r3_mixture_config(mixture_config_path)
    records = list(load_r3_training_jsonl(train_data))
    expected_regime = (
        "robust_text_only_kd"
        if config.training_id == "r3_robust_text_only_kd_v1"
        else "robust_ontology_aware_kd"
    )
    context = None
    if expected_regime == "robust_ontology_aware_kd":
        verify_frozen_retrieval_index(mixture_config.retrieval_index_dir)
        context = build_frozen_index_context(mixture_config.retrieval_index_dir)
    rendered = [
        model_visible_payload(
            record,
            ontology_context=context,
            training_regime=expected_regime,
        )["messages"]
        for record in records
    ]
    student_records = [
        StudentSFTRecord(
            sample_id=record.sample_id,
            prompt_version=(
                "student_kd_text_only_v1"
                if expected_regime == "robust_text_only_kd"
                else "student_kd_v1"
            ),
            messages=[StudentMessage.model_validate(message) for message in messages],
        )
        for record, messages in zip(records, rendered, strict=True)
    ]
    model_config = SimpleNamespace(name_or_path=config.base_model, revision=None)
    training_config = SimpleNamespace(
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        max_seq_length=config.max_sequence_length,
        gradient_checkpointing=config.gradient_checkpointing,
        max_grad_norm=1.0,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
    )
    lora_config = SimpleNamespace(
        r=config.lora_r,
        alpha=config.lora_alpha,
        dropout=config.lora_dropout,
        target_modules=list(config.lora_target_modules),
    )
    quantization = SimpleNamespace(
        enabled=True,
        bits=4,
        quant_type="nf4",
        double_quant=True,
        compute_dtype="auto",
    )
    model_contract = SimpleNamespace(
        model=model_config,
        training=training_config,
        lora=lora_config,
        quantization=quantization,
    )
    set_training_seed(config.seed)
    model, tokenizer, dtype, module_matches, parameter_audit = load_kd_lora_model(
        model_contract,
        parent_adapter_path=parent_path,
    )
    if expected_regime == "robust_text_only_kd":
        preprocessing = preprocess_student_kd_text_only_records(
            student_records,
            tokenizer,
            model_name=config.base_model,
        )
    else:
        preprocessing = preprocess_student_kd_records(
            student_records,
            tokenizer,
            model_name=config.base_model,
        )
    identity = {
        "training_id": config.training_id,
        "training_config_sha256": file_sha256(config_path),
        "mixture_sha256": file_sha256(train_data),
        "source_artifact_sha256": mixture_config.source_hashes,
        "base_model": config.base_model,
        "tokenizer": config.tokenizer,
        "prompt_id": config.prompt_id,
        "target_contract_id": config.target_contract_id,
        "ontology_id": config.ontology_id,
        "retrieval_index_sha256": config.retrieval_index_sha256,
        "seed": config.seed,
        "lora": lora_config.__dict__,
        "optimizer": {"name": config.optimizer, "learning_rate": config.learning_rate},
        "training_budget": {
            "epochs": config.epochs,
            "max_steps": config.max_steps,
            "batch_size": config.per_device_train_batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
        },
        "output_checkpoint_identity": str(output_dir),
        "parent": config.parent.model_dump(mode="json"),
        "parent_model_id": config.parent_model_id,
        "parent_training_id": config.parent_training_id,
        "parent_adapter_path": config.parent_adapter_path,
        "parent_adapter_sha256": config.parent_adapter_sha256,
        "validation_policy": config.validation_policy.model_dump(mode="json"),
        "checkpoint_policy": {
            "save_steps": config.save_steps,
            "save_total_limit": config.save_total_limit,
            "selection": "validation_only",
        },
    }
    _check_output_safety(output_dir, resume=resume, identity=identity)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = R3TrainingRunManifest(
        **identity,
        software={"python": sys.version.split()[0], "platform": platform.platform()},
    )
    manifest_path = output_dir / "training_run_manifest.json"
    if not resume:
        from medtext2kg.student.io import atomic_write_json

        atomic_write_json(manifest_path, run_manifest)
    arguments = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=config.epochs,
        max_steps=config.max_steps or -1,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type=config.scheduler,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        gradient_checkpointing=config.gradient_checkpointing,
        bf16=dtype.use_bf16,
        fp16=dtype.use_fp16,
        seed=config.seed,
        data_seed=config.seed,
        save_strategy="steps",
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        logging_steps=1,
        report_to=[],
        remove_unused_columns=False,
        optim=config.optimizer,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=TokenizedStudentDataset(preprocessing.examples),
        data_collator=TargetOnlyDataCollator(tokenizer),
    )
    trainer.train(resume_from_checkpoint=True if resume else None)
    adapter_path = output_dir / "adapter"
    model.save_pretrained(adapter_path, safe_serialization=True)
    tokenizer.save_pretrained(adapter_path)
    if not (adapter_path / "adapter_config.json").is_file():
        raise R3TrainingScriptError("R3 training completed without adapter_config.json")
    return {
        "training_id": config.training_id,
        "sample_count": len(records),
        "adapter_path": str(adapter_path),
        "global_step": int(getattr(trainer.state, "global_step", -1)),
        "module_matches": module_matches,
        "trainable_parameter_count": parameter_audit.trainable_parameter_count,
    }


def main() -> int:
    args = parse_args()
    config = load_training_config(args.config)
    result = (
        validate_dry_run(
            config=config,
            config_path=args.config,
            train_data=args.train_data,
            mixture_config_path=args.mixture_config,
            output_dir=args.output_dir,
            resume=args.resume,
            parent_adapter_path=args.parent_adapter_path,
        )
        if args.dry_run
        else execute_training(
            config=config,
            config_path=args.config,
            train_data=args.train_data,
            mixture_config_path=args.mixture_config,
            output_dir=args.output_dir,
            resume=args.resume,
            parent_adapter_path=args.parent_adapter_path,
        )
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except R3TrainingScriptError as exc:
        print(f"R3 training validation failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
