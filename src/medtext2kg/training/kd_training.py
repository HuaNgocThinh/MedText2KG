"""R2-07 ontology-aware KD training with proven target-only supervision."""

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from medtext2kg.student.inference import (
    _git_commit,
    _hardware_metadata,
    _revision,
    _version_metadata,
)
from medtext2kg.student.io import atomic_write_json, bytes_sha256, file_sha256, stable_json
from medtext2kg.student.kd_models import (
    StudentKDMaskingSampleAudit,
    StudentKDNumericSummary,
    StudentKDParameterAudit,
    StudentKDPreprocessingAudit,
    StudentKDTrainingManifest,
    StudentKDTrainingRunManifest,
    StudentKDTrainingStatistics,
)
from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION
from medtext2kg.student.models import StudentSFTRecord
from medtext2kg.student.parser import StudentOutputError, parse_student_graph
from medtext2kg.training.checkpoints import (
    CHECKPOINT_DIRECTORY_NAME,
    RUN_MANIFEST_FILENAME,
    TrainingCheckpoint,
    TrainingCheckpointError,
    discover_training_checkpoints,
)
from medtext2kg.training.dataset import (
    TokenizedStudentDataset,
    TokenizedStudentExample,
    select_training_records,
    tokenize_student_record,
)
from medtext2kg.training.kd_analysis import build_kd_tokenizer_identity
from medtext2kg.training.kd_config import StudentKDExperimentConfig
from medtext2kg.training.kd_dataset import verify_prepared_kd_dataset
from medtext2kg.training.lora import (
    DTypeSelection,
    StudentTrainingEnvironmentError,
    resolve_training_dtype,
    validate_lora_target_modules,
)
from medtext2kg.training.sft import TargetOnlyDataCollator, _run_trainer, set_training_seed

EXPECTED_KD_DATASET_SHA256 = "656da837aa7b768714ac67e2ad1f7ce94bb0160bbaabad287bbb2644cc4dbce2"
EXPECTED_KD_RECORD_COUNT = 1588
KD_MAX_SEQ_LENGTH = 1152
KD_MASKING_POLICY = "assistant_target_only_v1"
PREPROCESSING_AUDIT_FILENAME = "preprocessing_audit.json"
TRAINING_STATISTICS_FILENAME = "training_statistics.json"
EXPERIMENT_MANIFEST_FILENAME = "experiment_manifest.json"
RESOLVED_CONFIG_FILENAME = "resolved_config.json"


class StudentKDTrainingError(RuntimeError):
    """R2-07 training cannot continue without preserving its frozen contract."""


@dataclass(frozen=True)
class StudentKDPreprocessingResult:
    examples: tuple[TokenizedStudentExample, ...]
    audit: StudentKDPreprocessingAudit


@dataclass(frozen=True)
class StudentKDResumeState:
    manifest: StudentKDTrainingRunManifest
    checkpoint: TrainingCheckpoint


def preprocess_student_kd_records(
    records: Sequence[StudentSFTRecord],
    tokenizer: Any,
    *,
    model_name: str,
    max_seq_length: int = KD_MAX_SEQ_LENGTH,
    smoke_audit_count: int = 10,
) -> StudentKDPreprocessingResult:
    """Tokenize KD records and prove that only the complete assistant suffix has labels."""
    if max_seq_length != KD_MAX_SEQ_LENGTH:
        raise StudentKDTrainingError(
            f"R2-07 max_seq_length is frozen at {KD_MAX_SEQ_LENGTH}; received {max_seq_length}"
        )
    if not records:
        raise StudentKDTrainingError("At least one Student KD training record is required")
    if smoke_audit_count < 0:
        raise ValueError("smoke_audit_count cannot be negative")

    examples: list[TokenizedStudentExample] = []
    sample_audits: list[StudentKDMaskingSampleAudit] = []
    supervised_counts: list[int] = []
    supervised_fractions: list[float] = []
    oversized: list[tuple[str, int]] = []

    for record in records:
        _validate_kd_training_record(record)
        try:
            example = tokenize_student_record(record, tokenizer)
        except ValueError as exc:
            raise StudentKDTrainingError(str(exc)) from exc
        sequence_length = len(example.input_ids)
        if sequence_length > max_seq_length:
            oversized.append((record.sample_id, sequence_length))
            continue
        _validate_target_only_labels(example)
        supervised_count = sum(label != -100 for label in example.labels)
        if supervised_count == 0:
            raise StudentKDTrainingError(
                f"KD record {record.sample_id!r} has zero supervised target tokens"
            )
        fraction = supervised_count / sequence_length
        audit = StudentKDMaskingSampleAudit(
            sample_id=record.sample_id,
            sequence_length=sequence_length,
            prompt_token_count=example.prompt_token_count,
            masked_token_count=sequence_length - supervised_count,
            supervised_token_count=supervised_count,
            supervised_fraction=fraction,
            first_supervised_index=example.prompt_token_count,
            last_supervised_index=sequence_length - 1,
        )
        examples.append(example)
        supervised_counts.append(supervised_count)
        supervised_fractions.append(fraction)
        if len(sample_audits) < smoke_audit_count:
            sample_audits.append(audit)

    if oversized:
        longest = max(length for _sample_id, length in oversized)
        first_sample = oversized[0][0]
        raise StudentKDTrainingError(
            f"{len(oversized)}/{len(records)} KD sequences exceed max_seq_length="
            f"{max_seq_length}; longest={longest}; first_sample={first_sample!r}. "
            "No prompt or assistant target was truncated or dropped."
        )

    audit = StudentKDPreprocessingAudit(
        tokenizer=build_kd_tokenizer_identity(tokenizer, requested_model_name=model_name),
        sample_count=len(examples),
        maximum_sequence_length=max(len(example.input_ids) for example in examples),
        supervised_tokens=_numeric_summary(supervised_counts),
        supervised_fraction=_numeric_summary(supervised_fractions),
        smoke_samples=sample_audits,
    )
    return StudentKDPreprocessingResult(examples=tuple(examples), audit=audit)


def expected_optimizer_steps(
    *,
    sample_count: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    num_train_epochs: float,
) -> int:
    """Mirror current single-process Hugging Face Trainer epoch/update semantics."""
    if sample_count <= 0 or per_device_train_batch_size <= 0:
        raise ValueError("sample_count and per-device batch size must be positive")
    if gradient_accumulation_steps <= 0 or num_train_epochs <= 0:
        raise ValueError("gradient accumulation and epochs must be positive")
    batches_per_epoch = math.ceil(sample_count / per_device_train_batch_size)
    updates_per_epoch = max(math.ceil(batches_per_epoch / gradient_accumulation_steps), 1)
    return math.ceil(num_train_epochs * updates_per_epoch)


def parameter_audit(model: Any) -> StudentKDParameterAudit:
    trainable = 0
    total = 0
    for parameter in model.parameters():
        count = int(parameter.numel())
        total += count
        if parameter.requires_grad:
            trainable += count
    if trainable <= 0 or total <= 0:
        raise StudentKDTrainingError("PEFT model must expose positive trainable parameters")
    return StudentKDParameterAudit(
        trainable_parameter_count=trainable,
        total_parameter_count=total,
        trainable_percentage=trainable / total * 100,
    )


def load_kd_lora_model(
    config: StudentKDExperimentConfig,
    parent_adapter_path: str | Path | None = None,
) -> tuple[Any, Any, DTypeSelection, dict[str, int], StudentKDParameterAudit]:
    """Load the R2 QLoRA stack, optionally continuing from a frozen parent adapter.

    The default path is byte-for-byte the existing R2 initialization.  R3 passes
    ``parent_adapter_path`` explicitly, which loads that adapter as the trainable
    PEFT module instead of silently creating a fresh adapter on the base model.
    """
    try:
        import torch
        from peft import (
            LoraConfig,
            PeftModel,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise StudentTrainingEnvironmentError(
            "Student training dependencies are unavailable; install the student extra"
        ) from exc

    dtype = resolve_training_dtype(torch, config.quantization.compute_dtype)
    if config.quantization.enabled:
        if dtype.device != "cuda":
            raise StudentTrainingEnvironmentError("R2-07 4-bit QLoRA requires CUDA")
        visible_devices = torch.cuda.device_count()
        if visible_devices != 1:
            raise StudentTrainingEnvironmentError(
                "R2-07 requires exactly one visible CUDA device; set CUDA_VISIBLE_DEVICES=0 "
                f"(detected {visible_devices})"
            )
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as exc:
            raise StudentTrainingEnvironmentError(
                "bitsandbytes is required for configured 4-bit QLoRA"
            ) from exc

    concrete_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype.dtype_name]
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.name_or_path,
        revision=config.model.revision,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model_kwargs: dict[str, Any] = {
        "revision": config.model.revision,
        "dtype": concrete_dtype,
        "device_map": {"": 0} if dtype.device == "cuda" else "cpu",
    }
    if config.quantization.enabled:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.quantization.quant_type,
            bnb_4bit_use_double_quant=config.quantization.double_quant,
            bnb_4bit_compute_dtype=concrete_dtype,
        )
    model = AutoModelForCausalLM.from_pretrained(config.model.name_or_path, **model_kwargs)
    matches = validate_lora_target_modules(model, config.lora.target_modules)
    if config.quantization.enabled:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=config.training.gradient_checkpointing,
        )
    if parent_adapter_path is None:
        model = get_peft_model(
            model,
            LoraConfig(
                r=config.lora.r,
                lora_alpha=config.lora.alpha,
                lora_dropout=config.lora.dropout,
                target_modules=config.lora.target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        model = PeftModel.from_pretrained(
            model,
            str(parent_adapter_path),
            is_trainable=True,
        )
    parameters = parameter_audit(model)
    if config.training.gradient_checkpointing:
        model.config.use_cache = False
    return model, tokenizer, dtype, matches, parameters


def build_kd_training_run_manifest(
    *,
    config: StudentKDExperimentConfig,
    config_path: str | Path,
    dataset_path: str | Path,
    dataset_manifest_path: str | Path,
    sample_ids: list[str],
    max_train_samples: int | None,
    dtype: DTypeSelection,
    tokenizer: Any,
    output_dir: str | Path,
    resolved_model_revision: str | None,
    lora_module_matches: dict[str, int],
    parameters: StudentKDParameterAudit,
    preprocessing: StudentKDPreprocessingAudit,
    created_at: datetime | None = None,
) -> StudentKDTrainingRunManifest:
    training = config.training
    steps = expected_optimizer_steps(
        sample_count=len(sample_ids),
        per_device_train_batch_size=training.per_device_train_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        num_train_epochs=training.num_train_epochs,
    )
    return StudentKDTrainingRunManifest(
        experiment_id=config.experiment_id,
        dataset_sha256=file_sha256(dataset_path),
        dataset_manifest_sha256=file_sha256(dataset_manifest_path),
        config_sha256=file_sha256(config_path),
        model_name=config.model.name_or_path,
        requested_model_revision=config.model.revision,
        resolved_model_revision=resolved_model_revision,
        tokenizer=build_kd_tokenizer_identity(
            tokenizer, requested_model_name=config.model.name_or_path
        ),
        seed=config.seed,
        sample_count=len(sample_ids),
        max_train_samples=max_train_samples,
        selected_sample_ids_sha256=bytes_sha256(stable_json(sample_ids).encode("utf-8")),
        training=training.model_dump(mode="json"),
        lora=config.lora.model_dump(mode="json"),
        quantization=config.quantization.model_dump(mode="json"),
        optimizer="paged_adamw_8bit" if config.quantization.enabled else "adamw_torch",
        resolved_runtime_dtype=dtype.dtype_name,
        lora_module_matches=dict(sorted(lora_module_matches.items())),
        parameters=parameters,
        checkpoint_policy={
            "save_strategy": training.save_strategy,
            "save_steps": training.save_steps,
            "save_total_limit": training.save_total_limit,
        },
        expected_optimizer_steps=steps,
        output_directory=str(Path(output_dir).expanduser().resolve()),
        preprocessing=preprocessing,
        created_at=created_at or datetime.now(timezone.utc),
    )


def load_kd_training_run_manifest(path: str | Path) -> StudentKDTrainingRunManifest:
    try:
        return StudentKDTrainingRunManifest.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        raise TrainingCheckpointError(f"Unable to load KD training run manifest: {exc}") from exc


def validate_kd_training_run_compatibility(
    existing: StudentKDTrainingRunManifest,
    requested: StudentKDTrainingRunManifest,
) -> None:
    existing_values = existing.model_dump(mode="json", exclude={"created_at"})
    requested_values = requested.model_dump(mode="json", exclude={"created_at"})
    mismatches = sorted(
        field for field, value in existing_values.items() if value != requested_values[field]
    )
    if mismatches:
        details = ", ".join(
            f"{field} (existing={existing_values[field]!r}, requested={requested_values[field]!r})"
            for field in mismatches
        )
        raise TrainingCheckpointError(
            "Resume configuration is incompatible with the existing KD run manifest: " + details
        )


def prepare_kd_training_resume(
    output_dir: str | Path,
    *,
    resume: bool,
    progress: Callable[[str], None] | None = None,
) -> StudentKDResumeState | None:
    output_path = Path(output_dir)
    entries = tuple(output_path.iterdir()) if output_path.is_dir() else ()
    if output_path.exists() and not output_path.is_dir():
        raise TrainingCheckpointError(f"Training output path is not a directory: {output_path}")
    if not resume:
        if entries:
            raise TrainingCheckpointError(
                f"Output directory is not empty: {output_path}. Use --resume only for the same run."
            )
        _emit(progress, "Starting fresh Student KD run")
        return None
    if not entries:
        _emit(progress, "Resume requested: no existing checkpoint found; starting fresh.")
        return None
    manifest_path = output_path / RUN_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise TrainingCheckpointError(
            f"Non-empty resume output is missing {RUN_MANIFEST_FILENAME}: {output_path}"
        )
    manifest = load_kd_training_run_manifest(manifest_path)
    discovery = discover_training_checkpoints(
        output_path,
        require_scaler=manifest.resolved_runtime_dtype == "float16",
    )
    for checkpoint in discovery.incomplete:
        _emit(progress, f"Ignoring incomplete checkpoint: {checkpoint.path.name}")
    checkpoint = discovery.latest_complete
    if checkpoint is None:
        raise TrainingCheckpointError(
            "Resume requested but no complete Trainer checkpoint exists under "
            f"{output_path / CHECKPOINT_DIRECTORY_NAME}"
        )
    _emit(progress, f"Latest valid checkpoint: {checkpoint.path.name}")
    return StudentKDResumeState(manifest=manifest, checkpoint=checkpoint)


def train_student_kd(
    *,
    config: StudentKDExperimentConfig,
    config_path: str | Path,
    output_dir: str | Path,
    max_train_samples: int | None = None,
    resume: bool = False,
    progress: Callable[[str], None] | None = print,
) -> tuple[StudentKDTrainingStatistics, StudentKDTrainingManifest]:
    """Train the frozen R2-07 experiment and save only the final PEFT adapter."""
    try:
        from transformers import Trainer, TrainingArguments
    except ImportError as exc:
        raise StudentKDTrainingError(
            "Student training dependencies are unavailable; install the student extra"
        ) from exc

    if config.training.max_seq_length != KD_MAX_SEQ_LENGTH:
        raise StudentKDTrainingError(f"R2-07 max_seq_length must remain {KD_MAX_SEQ_LENGTH}")
    dataset_sha = file_sha256(config.dataset.path)
    if dataset_sha != EXPECTED_KD_DATASET_SHA256:
        raise StudentKDTrainingError(
            f"Frozen Student KD dataset SHA mismatch: {dataset_sha}; "
            f"expected {EXPECTED_KD_DATASET_SHA256}"
        )
    records, dataset_manifest = verify_prepared_kd_dataset(
        config.dataset.path,
        config.dataset.manifest_path,
    )
    if dataset_manifest.source_split != "train":
        raise StudentKDTrainingError("R2-07 training accepts the train split only")
    if dataset_manifest.dataset_version != "student_kd_v1":
        raise StudentKDTrainingError("R2-07 training requires student_kd_v1")
    if dataset_manifest.prompt_version != config.prompt.version:
        raise StudentKDTrainingError("Dataset and training config prompt versions differ")
    if len(records) != EXPECTED_KD_RECORD_COUNT:
        raise StudentKDTrainingError(
            f"Official R2-07 training requires {EXPECTED_KD_RECORD_COUNT} records; "
            f"received {len(records)}"
        )
    selected = select_training_records(records, max_train_samples)
    output_path = Path(output_dir)
    try:
        resume_state = prepare_kd_training_resume(
            output_path,
            resume=resume,
            progress=progress,
        )
    except TrainingCheckpointError as exc:
        raise StudentKDTrainingError(str(exc)) from exc

    set_training_seed(config.seed)
    try:
        model, tokenizer, dtype, matches, parameters = load_kd_lora_model(config)
    except (StudentTrainingEnvironmentError, ValueError) as exc:
        raise StudentKDTrainingError(str(exc)) from exc
    preprocessing = preprocess_student_kd_records(
        selected,
        tokenizer,
        model_name=config.model.name_or_path,
        max_seq_length=config.training.max_seq_length,
    )
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    run_manifest = build_kd_training_run_manifest(
        config=config,
        config_path=config_path,
        dataset_path=config.dataset.path,
        dataset_manifest_path=config.dataset.manifest_path,
        sample_ids=[record.sample_id for record in selected],
        max_train_samples=max_train_samples,
        dtype=dtype,
        tokenizer=tokenizer,
        output_dir=output_path,
        resolved_model_revision=_revision(getattr(base_model, "config", None)),
        lora_module_matches=matches,
        parameters=parameters,
        preprocessing=preprocessing.audit,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    if resume_state is None:
        atomic_write_json(output_path / RUN_MANIFEST_FILENAME, run_manifest)
        atomic_write_json(output_path / PREPROCESSING_AUDIT_FILENAME, preprocessing.audit)
        resume_checkpoint = None
    else:
        try:
            validate_kd_training_run_compatibility(resume_state.manifest, run_manifest)
        except TrainingCheckpointError as exc:
            raise StudentKDTrainingError(str(exc)) from exc
        resume_checkpoint = resume_state.checkpoint
        _emit(progress, f"Resuming from global_step={resume_checkpoint.step}")

    training = config.training
    training_arguments = TrainingArguments(
        output_dir=str(output_path / CHECKPOINT_DIRECTORY_NAME),
        num_train_epochs=training.num_train_epochs,
        learning_rate=training.learning_rate,
        weight_decay=training.weight_decay,
        warmup_ratio=training.warmup_ratio,
        per_device_train_batch_size=training.per_device_train_batch_size,
        gradient_accumulation_steps=training.gradient_accumulation_steps,
        gradient_checkpointing=training.gradient_checkpointing,
        max_grad_norm=training.max_grad_norm,
        bf16=dtype.use_bf16,
        fp16=dtype.use_fp16,
        seed=config.seed,
        data_seed=config.seed,
        save_strategy=training.save_strategy,
        save_steps=training.save_steps,
        save_total_limit=training.save_total_limit,
        save_only_model=False,
        logging_steps=1,
        report_to=[],
        remove_unused_columns=False,
        optim=run_manifest.optimizer,
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=TokenizedStudentDataset(preprocessing.examples),
        data_collator=TargetOnlyDataCollator(tokenizer),
    )
    result = _run_trainer(trainer, resume_checkpoint)
    metrics = dict(result.metrics)
    train_loss = metrics.get("train_loss")
    if isinstance(train_loss, bool) or not isinstance(train_loss, (int, float)):
        raise StudentKDTrainingError("Training completed without a numeric train_loss")
    if not math.isfinite(train_loss):
        raise StudentKDTrainingError("Training completed with a non-finite train_loss")
    global_step = int(getattr(trainer.state, "global_step", -1))
    if global_step != run_manifest.expected_optimizer_steps:
        raise StudentKDTrainingError(
            f"Training ended at global_step={global_step}; expected "
            f"{run_manifest.expected_optimizer_steps}"
        )
    epoch = float(getattr(trainer.state, "epoch", metrics.get("epoch", 0.0)) or 0.0)
    train_runtime = metrics.get("train_runtime")
    if isinstance(train_runtime, bool) or not isinstance(train_runtime, (int, float)):
        raise StudentKDTrainingError("Training completed without a numeric train_runtime")

    adapter_path = output_path / "adapter"
    model.save_pretrained(adapter_path, safe_serialization=True)
    tokenizer.save_pretrained(adapter_path)
    _verify_adapter_artifacts(adapter_path)
    statistics_artifact = StudentKDTrainingStatistics(
        train_runtime=float(train_runtime),
        train_loss=float(train_loss),
        epoch=epoch,
        global_step=global_step,
        sample_count=len(selected),
        expected_optimizer_steps=run_manifest.expected_optimizer_steps,
        supervised_tokens=preprocessing.audit.supervised_tokens,
        supervised_fraction=preprocessing.audit.supervised_fraction,
        resumed=resume_checkpoint is not None,
        resumed_from_checkpoint=(
            str(resume_checkpoint.path.resolve()) if resume_checkpoint is not None else None
        ),
    )
    atomic_write_json(output_path / TRAINING_STATISTICS_FILENAME, statistics_artifact)
    manifest = StudentKDTrainingManifest(
        experiment_id=config.experiment_id,
        git_commit=_git_commit(),
        dataset_sha256=dataset_sha,
        dataset_manifest_sha256=file_sha256(config.dataset.manifest_path),
        config_sha256=file_sha256(config_path),
        tokenizer=run_manifest.tokenizer,
        model_name=config.model.name_or_path,
        model_revision=run_manifest.resolved_model_revision or config.model.revision,
        seed=config.seed,
        sample_count=len(selected),
        selected_sample_ids_sha256=run_manifest.selected_sample_ids_sha256,
        dtype=dtype.dtype_name,
        quantization=config.quantization.model_dump(mode="json"),
        lora=config.lora.model_dump(mode="json"),
        lora_module_matches=run_manifest.lora_module_matches,
        parameters=parameters,
        expected_optimizer_steps=run_manifest.expected_optimizer_steps,
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        adapter_path=str(adapter_path),
        run_manifest_path=str(output_path / RUN_MANIFEST_FILENAME),
        resumed=resume_checkpoint is not None,
        resumed_from_checkpoint=statistics_artifact.resumed_from_checkpoint,
        resumed_from_global_step=(
            resume_checkpoint.step if resume_checkpoint is not None else None
        ),
        created_at=datetime.now(timezone.utc),
    )
    atomic_write_json(output_path / EXPERIMENT_MANIFEST_FILENAME, manifest)
    atomic_write_json(output_path / RESOLVED_CONFIG_FILENAME, config.model_dump(mode="json"))
    return statistics_artifact, manifest


def _validate_kd_training_record(record: StudentSFTRecord) -> None:
    if record.prompt_version != STUDENT_KD_PROMPT_VERSION:
        raise StudentKDTrainingError(
            f"Unexpected KD prompt version for record {record.sample_id!r}"
        )
    if any(record.sample_id in message.content for message in record.messages):
        raise StudentKDTrainingError(
            f"sample_id leaked into model messages for record {record.sample_id!r}"
        )
    user_content = record.messages[1].content
    if not user_content.startswith("Medical text:\n"):
        raise StudentKDTrainingError(f"KD medical-text section is missing for {record.sample_id!r}")
    if "\n\nOntology schema context" not in user_content:
        raise StudentKDTrainingError(f"KD ontology context is missing for {record.sample_id!r}")
    try:
        target = parse_student_graph(record.messages[2].content)
    except StudentOutputError as exc:
        raise StudentKDTrainingError(
            f"Malformed GraphIR target for KD record {record.sample_id!r}: {exc}"
        ) from exc
    if target.document_id is not None:
        raise StudentKDTrainingError(
            f"KD target document_id must be null for record {record.sample_id!r}"
        )


def _validate_target_only_labels(example: TokenizedStudentExample) -> None:
    length = len(example.input_ids)
    if len(example.attention_mask) != length or len(example.labels) != length:
        raise StudentKDTrainingError(f"Malformed label lengths for {example.sample_id!r}")
    if example.prompt_token_count <= 0 or example.prompt_token_count >= length:
        raise StudentKDTrainingError(f"Invalid assistant boundary for {example.sample_id!r}")
    if any(value != 1 for value in example.attention_mask):
        raise StudentKDTrainingError(
            f"Unpadded preprocessing mask is invalid for {example.sample_id!r}"
        )
    if any(label != -100 for label in example.labels[: example.prompt_token_count]):
        raise StudentKDTrainingError(f"Prompt tokens are supervised for {example.sample_id!r}")
    if (
        example.labels[example.prompt_token_count :]
        != example.input_ids[example.prompt_token_count :]
    ):
        raise StudentKDTrainingError(
            f"Assistant suffix labels are malformed for {example.sample_id!r}"
        )
    if example.assistant_token_count != length - example.prompt_token_count:
        raise StudentKDTrainingError(f"Assistant token count is invalid for {example.sample_id!r}")


def _numeric_summary(values: Sequence[int | float]) -> StudentKDNumericSummary:
    return StudentKDNumericSummary(
        minimum=float(min(values)),
        mean=statistics.fmean(values),
        maximum=float(max(values)),
    )


def _verify_adapter_artifacts(adapter_path: Path) -> None:
    required = ("adapter_config.json", "adapter_model.safetensors")
    missing = [
        filename
        for filename in required
        if not (adapter_path / filename).is_file() or (adapter_path / filename).stat().st_size == 0
    ]
    if missing:
        raise StudentKDTrainingError(f"Final PEFT adapter is missing required artifacts: {missing}")


def _emit(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)
