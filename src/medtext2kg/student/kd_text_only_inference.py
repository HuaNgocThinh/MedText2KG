"""Deterministic Model B text-only response-level KD validation inference."""

import time
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.inference import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_SEED,
    DEFAULT_STUDENT_MODEL,
    _git_commit,
    _hardware_metadata,
    _revision,
    _version_metadata,
    select_inference_runtime,
)
from medtext2kg.student.io import atomic_write_json, bytes_sha256, file_sha256, stable_json
from medtext2kg.student.kd_models import StudentKDAdapterIdentity
from medtext2kg.student.kd_text_only_models import StudentKDTextOnlyInferenceManifest
from medtext2kg.student.kd_text_only_prompts import (
    STUDENT_KD_TEXT_ONLY_FORMATTER_VERSION,
    STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
    build_student_kd_text_only_messages,
)
from medtext2kg.student.models import StudentMessage, StudentPrediction, StudentPredictionStatus
from medtext2kg.student.parser import StudentOutputError, parse_student_graph
from medtext2kg.student.prediction_storage import StudentPredictionStore
from medtext2kg.student.runtime_confidence import (
    RuntimeConfidenceConfig,
    RuntimeConfidenceContext,
    RuntimeConfidenceEvidence,
    attach_instrumentation_equivalence,
    generate_with_confidence,
    unavailable_confidence_evidence,
)
from medtext2kg.training.kd_analysis import build_kd_tokenizer_identity
from medtext2kg.validation.ontology_validator import OntologyValidator

MODEL_B_EXPERIMENT_ID = "r2_08_qwen3_1_7b_text_only_kd_validation"
EXPECTED_MODEL_B_ADAPTER_SHA256 = {
    "adapter_config_sha256": ("e994bacad858cf1b2bdb0416eeaf953d1dbc8f6f11f32799d89618be29813673"),
    "adapter_model_sha256": ("099041fbd77bc5c42289991f4117483750743e9738f4aacb54b6465159b9117b"),
}


class StudentKDTextOnlyInferenceError(RuntimeError):
    """Model B inference violates its frozen input, runtime, or resume contract."""


def build_student_kd_text_only_inference_messages(
    sample: DatasetSample,
) -> list[StudentMessage]:
    """Call the canonical Model B prompt builder with medical text only."""
    if sample.split != "validation":
        raise StudentKDTextOnlyInferenceError("Model B inference is restricted to validation split")
    return build_student_kd_text_only_messages(sample.text)


class StudentKDTextOnlyInferenceEngine:
    """Generate strict GraphIR without retrieval or output repair."""

    final_prompt_version = STUDENT_KD_TEXT_ONLY_PROMPT_VERSION
    final_input_contract = "medical_text_only"
    final_uses_ontology_retrieval = False
    final_parser = "strict_graph_ir"
    final_repair = False

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        validator: OntologyValidator | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        runtime_dtype: str = "unknown",
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_new_tokens != DEFAULT_MAX_NEW_TOKENS:
            raise ValueError(
                f"Model B max_new_tokens is frozen at {DEFAULT_MAX_NEW_TOKENS}; "
                f"received {max_new_tokens}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.validator = validator or OntologyValidator(load_ontology())
        self.max_new_tokens = max_new_tokens
        self.runtime_dtype = runtime_dtype
        self._clock = clock

    @classmethod
    def load(
        cls,
        *,
        adapter_path: str | Path,
        model_name: str = DEFAULT_STUDENT_MODEL,
        revision: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> "StudentKDTextOnlyInferenceEngine":
        """Load the frozen Model B adapter on one explicit CPU or CUDA device."""
        if model_name != DEFAULT_STUDENT_MODEL:
            raise StudentKDTextOnlyInferenceError(
                f"Model B base model is frozen at {DEFAULT_STUDENT_MODEL}; received {model_name}"
            )
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise StudentKDTextOnlyInferenceError(
                "Student inference dependencies are unavailable; install the student extra"
            ) from exc
        runtime = select_inference_runtime(torch)
        if runtime.device.startswith("cuda") and torch.cuda.device_count() != 1:
            raise StudentKDTextOnlyInferenceError(
                "Model B inference requires exactly one visible CUDA device; "
                "set CUDA_VISIBLE_DEVICES=0"
            )
        frozen_text_only_adapter_identity(adapter_path)
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            device_map=runtime.device_map,
            dtype=runtime.dtype,
        )
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model.eval()
        return cls(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            runtime_dtype=runtime.dtype_name,
        )

    def predict(
        self,
        sample: DatasetSample,
        *,
        confidence_config: RuntimeConfidenceConfig | None = None,
        confidence_context: RuntimeConfidenceContext | None = None,
        confidence_sink: Callable[[RuntimeConfidenceEvidence], None] | None = None,
        generated_token_sink: Callable[[list[int]], None] | None = None,
    ) -> StudentPrediction:
        if sample.split != "validation":
            raise StudentKDTextOnlyInferenceError(
                "Model B inference is restricted to validation split"
            )
        if (
            confidence_config is not None
            and confidence_config.enabled
            and confidence_context is None
        ):
            raise StudentKDTextOnlyInferenceError(
                "confidence-enabled inference requires a runtime context"
            )
        started_at = self._clock()
        input_token_count = 0
        confidence_evidence: RuntimeConfidenceEvidence | None = None
        try:
            messages = [
                message.model_dump()
                for message in build_student_kd_text_only_inference_messages(sample)
            ]
            encoded = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                enable_thinking=False,
            )
            model_device = getattr(self.model, "device", None)
            if model_device is not None:
                encoded = {name: value.to(model_device) for name, value in encoded.items()}
            input_ids = encoded["input_ids"]
            input_token_count = int(input_ids.shape[-1])
            output_ids, raw_response, confidence_evidence = generate_with_confidence(
                self.model,
                encoded_inputs=encoded,
                tokenizer=self.tokenizer,
                max_new_tokens=self.max_new_tokens,
                config=confidence_config,
                context=confidence_context,
                runtime_ms=max(0.0, self._clock() - started_at) * 1000,
                generated_token_sink=generated_token_sink,
            )
            output_token_count = len(output_ids)
        except Exception as exc:
            if (
                confidence_config is not None
                and confidence_config.enabled
                and confidence_context is not None
            ):
                confidence_sink and confidence_sink(
                    unavailable_confidence_evidence(
                        confidence_context,
                        prompt_token_count=input_token_count,
                        reason="generation_or_confidence_collection_failed",
                        generation_outcome="generation_error",
                        runtime_ms=max(0.0, self._clock() - started_at) * 1000,
                    )
                )
            return StudentPrediction(
                sample_id=sample.id,
                status=StudentPredictionStatus.GENERATION_ERROR,
                latency_ms=max(0.0, self._clock() - started_at) * 1000,
                error=f"{type(exc).__name__}: generation failed",
            )

        latency_ms = max(0.0, self._clock() - started_at) * 1000
        try:
            graph = parse_student_graph(raw_response)
        except StudentOutputError as exc:
            if confidence_evidence is not None:
                confidence_sink and confidence_sink(
                    confidence_evidence.model_copy(update={"parsing_outcome": "parse_error"})
                )
            return StudentPrediction(
                sample_id=sample.id,
                status=StudentPredictionStatus.PARSE_ERROR,
                raw_response=raw_response,
                latency_ms=latency_ms,
                input_token_count=input_token_count,
                output_token_count=output_token_count,
                error=str(exc),
            )
        validation = self.validator.validate(graph)
        status = (
            StudentPredictionStatus.VALID
            if validation.is_valid
            else StudentPredictionStatus.ONTOLOGY_INVALID
        )
        if confidence_evidence is not None:
            confidence_sink and confidence_sink(
                confidence_evidence.model_copy(
                    update={
                        "parsing_outcome": "parsed",
                        "ontology_outcome": "valid" if validation.is_valid else "invalid",
                    }
                )
            )
        return StudentPrediction(
            sample_id=sample.id,
            status=status,
            raw_response=raw_response,
            graph=graph,
            validation=validation,
            latency_ms=latency_ms,
            input_token_count=input_token_count,
            output_token_count=output_token_count,
            error=None if validation.is_valid else "Student GraphIR violates the ontology",
        )

    def predict_with_confidence(
        self,
        sample: DatasetSample,
        *,
        confidence_config: RuntimeConfidenceConfig,
        confidence_context: RuntimeConfidenceContext,
        baseline_generated_token_ids: Sequence[int] | None = None,
    ) -> tuple[StudentPrediction, RuntimeConfidenceEvidence | None]:
        records: list[RuntimeConfidenceEvidence] = []
        prediction = self.predict(
            sample,
            confidence_config=confidence_config,
            confidence_context=confidence_context,
            confidence_sink=records.append,
        )
        evidence = records[0] if records else None
        if evidence is not None:
            evidence = attach_instrumentation_equivalence(evidence, baseline_generated_token_ids)
        return prediction, evidence


def run_student_kd_text_only_validation_inference(
    samples: Iterable[DatasetSample],
    *,
    engine: StudentKDTextOnlyInferenceEngine,
    output_path: str | Path,
    manifest_path: str | Path,
    dataset_path: str | Path,
    adapter_path: str | Path,
    model_name: str = DEFAULT_STUDENT_MODEL,
    requested_model_revision: str | None = None,
    experiment_id: str = MODEL_B_EXPERIMENT_ID,
    limit: int | None = None,
    seed: int = DEFAULT_SEED,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
    timestamp: Callable[[], datetime] | None = None,
) -> tuple[list[StudentPrediction], StudentKDTextOnlyInferenceManifest]:
    """Checkpoint every completed Model B validation prediction in source order."""
    source_samples = list(samples)
    if any(sample.split != "validation" for sample in source_samples):
        raise StudentKDTextOnlyInferenceError(
            "Model B inference input must contain validation samples only"
        )
    if limit is not None and limit <= 0:
        raise StudentKDTextOnlyInferenceError("limit must be positive")
    selected = source_samples[:limit] if limit is not None else source_samples
    if not selected:
        raise StudentKDTextOnlyInferenceError("At least one validation sample is required")

    output = Path(output_path)
    manifest_output = Path(manifest_path)
    output_existed = output.exists()
    store = StudentPredictionStore(output, (sample.id for sample in selected), resume=resume)
    skipped_existing_count = len(store)
    now = timestamp or (lambda: datetime.now(timezone.utc))
    created_at = now()
    manifest = _build_text_only_inference_manifest(
        engine=engine,
        experiment_id=experiment_id,
        model_name=model_name,
        requested_model_revision=requested_model_revision,
        adapter_path=adapter_path,
        dataset_path=dataset_path,
        output_path=output,
        sample_ids=[sample.id for sample in selected],
        seed=seed,
        completed_count=len(store),
        resumed=resume,
        skipped_existing_count=skipped_existing_count,
        created_at=created_at,
    )
    if resume and output_existed:
        existing_manifest = load_student_kd_text_only_inference_manifest(manifest_output)
        validate_student_kd_text_only_resume_compatibility(existing_manifest, manifest)
        created_at = existing_manifest.created_at
    else:
        store.reset()
    manifest = manifest.model_copy(update={"created_at": created_at})
    atomic_write_json(manifest_output, manifest)
    if resume and progress is not None:
        progress(
            f"Resume: existing={skipped_existing_count} "
            f"remaining={len(selected) - skipped_existing_count} total={len(selected)}"
        )

    for sample in selected:
        if store.contains(sample.id):
            continue
        prediction = engine.predict(sample)
        if prediction.sample_id != sample.id:
            raise StudentKDTextOnlyInferenceError(
                f"Inference returned sample_id {prediction.sample_id!r} for input {sample.id!r}"
            )
        store.checkpoint(prediction)
        manifest = manifest.model_copy(
            update={
                "completed_count": len(store),
                "remaining_count": len(selected) - len(store),
            }
        )
        atomic_write_json(manifest_output, manifest)
        if progress is not None:
            progress(
                f"[{len(store)}/{len(selected)}] {sample.id} {prediction.status.value} checkpointed"
            )
    return store.ordered_predictions(), manifest


def frozen_text_only_adapter_identity(path: str | Path) -> StudentKDAdapterIdentity:
    """Return the adapter identity only when both files match frozen Model B SHA-256."""
    adapter_path = Path(path).expanduser().resolve()
    config_path = adapter_path / "adapter_config.json"
    model_path = adapter_path / "adapter_model.safetensors"
    missing = [str(item) for item in (config_path, model_path) if not item.is_file()]
    if missing:
        raise StudentKDTextOnlyInferenceError(
            f"Model B adapter is missing required files: {missing}"
        )
    identity = StudentKDAdapterIdentity(
        path=str(adapter_path),
        adapter_config_sha256=file_sha256(config_path),
        adapter_model_sha256=file_sha256(model_path),
    )
    mismatches = [
        field
        for field, expected in EXPECTED_MODEL_B_ADAPTER_SHA256.items()
        if getattr(identity, field) != expected
    ]
    if mismatches:
        details = ", ".join(
            f"{field}={getattr(identity, field)} "
            f"(expected {EXPECTED_MODEL_B_ADAPTER_SHA256[field]})"
            for field in mismatches
        )
        raise StudentKDTextOnlyInferenceError("Frozen Model B adapter mismatch: " + details)
    return identity


def load_student_kd_text_only_inference_manifest(
    path: str | Path,
) -> StudentKDTextOnlyInferenceManifest:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise StudentKDTextOnlyInferenceError(
            f"Resume requires the existing Model B inference manifest: {manifest_path}"
        )
    try:
        return StudentKDTextOnlyInferenceManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        raise StudentKDTextOnlyInferenceError(
            f"Unable to load Model B inference resume manifest {manifest_path}: {exc}"
        ) from exc


def validate_student_kd_text_only_resume_compatibility(
    existing: StudentKDTextOnlyInferenceManifest,
    requested: StudentKDTextOnlyInferenceManifest,
) -> None:
    fields = (
        "experiment_id",
        "model_name",
        "model_revision",
        "requested_model_revision",
        "tokenizer",
        "adapter",
        "runtime_dtype",
        "prompt_version",
        "formatter_version",
        "dataset_split",
        "sample_count",
        "selected_sample_ids_sha256",
        "generation_settings",
        "seed",
        "dataset_hashes",
        "prediction_output_path",
    )
    mismatches = [
        field for field in fields if getattr(existing, field) != getattr(requested, field)
    ]
    if mismatches:
        raise StudentKDTextOnlyInferenceError(
            "Resume configuration is incompatible with the existing Model B manifest: "
            + ", ".join(mismatches)
        )


def _build_text_only_inference_manifest(
    *,
    engine: StudentKDTextOnlyInferenceEngine,
    experiment_id: str,
    model_name: str,
    requested_model_revision: str | None,
    adapter_path: str | Path,
    dataset_path: str | Path,
    output_path: str | Path,
    sample_ids: list[str],
    seed: int,
    completed_count: int,
    resumed: bool,
    skipped_existing_count: int,
    created_at: datetime,
) -> StudentKDTextOnlyInferenceManifest:
    return StudentKDTextOnlyInferenceManifest(
        experiment_id=experiment_id,
        git_commit=_git_commit(),
        model_name=model_name,
        model_revision=_revision(getattr(engine.model, "config", None)),
        requested_model_revision=requested_model_revision,
        tokenizer=build_kd_tokenizer_identity(
            engine.tokenizer,
            requested_model_name=model_name,
        ),
        adapter=frozen_text_only_adapter_identity(adapter_path),
        runtime_dtype=engine.runtime_dtype,
        prompt_version=STUDENT_KD_TEXT_ONLY_PROMPT_VERSION,
        formatter_version=STUDENT_KD_TEXT_ONLY_FORMATTER_VERSION,
        sample_count=len(sample_ids),
        selected_sample_ids_sha256=bytes_sha256(stable_json(sample_ids).encode("utf-8")),
        generation_settings={
            "do_sample": False,
            "max_new_tokens": engine.max_new_tokens,
            "enable_thinking": False,
        },
        seed=seed,
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        dataset_hashes={"validation": file_sha256(dataset_path)},
        prediction_output_path=str(Path(output_path).expanduser().resolve()),
        total_input_samples=len(sample_ids),
        completed_count=completed_count,
        remaining_count=len(sample_ids) - completed_count,
        resumed=resumed,
        skipped_existing_count=skipped_existing_count,
        created_at=created_at,
    )
