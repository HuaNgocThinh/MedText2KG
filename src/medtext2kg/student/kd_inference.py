"""Deterministic ontology-aware R2-07 Student inference on validation only."""

import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.models import OntologyContext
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
from medtext2kg.student.io import (
    atomic_write_bytes,
    atomic_write_json,
    bytes_sha256,
    file_sha256,
    stable_json,
)
from medtext2kg.student.kd_models import (
    OntologyIndexReference,
    StudentKDAdapterIdentity,
    StudentKDInferenceInputAudit,
    StudentKDInferenceManifest,
)
from medtext2kg.student.kd_prompts import (
    STUDENT_KD_FORMATTER_VERSION,
    STUDENT_KD_PROMPT_VERSION,
    build_student_kd_messages,
)
from medtext2kg.student.models import (
    StudentMessage,
    StudentPrediction,
    StudentPredictionStatus,
)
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
from medtext2kg.training.kd_dataset import build_ontology_index_reference
from medtext2kg.validation.ontology_validator import OntologyValidator

EXPECTED_ONTOLOGY_INDEX_SHA256 = {
    "metadata_sha256": "5451a5e739672755127e940274fd4d16591d0b87aa63dd2a97be473b7b3ead59",
    "entities_index_sha256": "5854b3630b34d4cb36e5df56f3175ab479c2d9b90ed07ce3c61a3414778169fb",
    "entities_document_sha256": (
        "52c3fb96a4fbb287c61e1d007bb79de3d19269396aef3bd95ffa2d266c26c244"
    ),
    "relations_index_sha256": ("cdd2b8e67aadd9f0586f4024a9f44b336718e4ccb9c9235aa2767909ce10b073"),
    "relations_document_sha256": (
        "7ac0482da03f0d7594d3cf23b39805c40b86ffddf4ad002a76acdcdd7282b550"
    ),
}


class StudentKDInferenceError(RuntimeError):
    """R2-07 inference cannot proceed without its frozen scientific contract."""


class KDInferenceRetriever(Protocol):
    def retrieve(self, text: str) -> OntologyContext: ...


def build_student_kd_inference_messages(
    sample: DatasetSample,
    retriever: KDInferenceRetriever,
) -> list[StudentMessage]:
    """Retrieve only from medical text and invoke the frozen KD prompt builder."""
    if sample.split != "validation":
        raise StudentKDInferenceError("R2-07 inference is restricted to validation split")
    ontology_context = retriever.retrieve(sample.text)
    return build_student_kd_messages(sample.text, ontology_context)


class StudentKDInferenceEngine:
    """Generate strict GraphIR from medical text plus retrieved schema guidance."""

    final_prompt_version = STUDENT_KD_PROMPT_VERSION
    final_input_contract = "medical_text_plus_ontology_context"
    final_uses_ontology_retrieval = True
    final_parser = "strict_graph_ir"
    final_repair = False

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        retriever: KDInferenceRetriever,
        validator: OntologyValidator | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        runtime_dtype: str = "unknown",
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_new_tokens != DEFAULT_MAX_NEW_TOKENS:
            raise ValueError(
                f"R2-07 max_new_tokens is frozen at {DEFAULT_MAX_NEW_TOKENS}; "
                f"received {max_new_tokens}"
            )
        self.model = model
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.validator = validator or OntologyValidator(load_ontology())
        self.max_new_tokens = max_new_tokens
        self.runtime_dtype = runtime_dtype
        self._clock = clock

    @classmethod
    def load(
        cls,
        *,
        retriever: KDInferenceRetriever,
        adapter_path: str | Path,
        model_name: str = DEFAULT_STUDENT_MODEL,
        revision: str | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> "StudentKDInferenceEngine":
        """Load one base model and the required KD adapter on CPU or CUDA device 0."""
        if model_name != DEFAULT_STUDENT_MODEL:
            raise StudentKDInferenceError(
                f"R2-07 base model is frozen at {DEFAULT_STUDENT_MODEL}; received {model_name}"
            )
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise StudentKDInferenceError(
                "Student inference dependencies are unavailable; "
                "install retrieval and student extras"
            ) from exc
        runtime = select_inference_runtime(torch)
        if runtime.device.startswith("cuda") and torch.cuda.device_count() != 1:
            raise StudentKDInferenceError(
                "R2-07 inference requires exactly one visible CUDA device; "
                "set CUDA_VISIBLE_DEVICES=0"
            )
        adapter_identity(adapter_path)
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
            retriever=retriever,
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
            raise StudentKDInferenceError("R2-07 inference is restricted to validation split")
        if (
            confidence_config is not None
            and confidence_config.enabled
            and confidence_context is None
        ):
            raise StudentKDInferenceError("confidence-enabled inference requires a runtime context")
        started_at = self._clock()
        input_token_count = 0
        confidence_evidence: RuntimeConfidenceEvidence | None = None
        try:
            messages = [
                message.model_dump()
                for message in build_student_kd_inference_messages(sample, self.retriever)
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
            input_token_count = int(encoded["input_ids"].shape[-1])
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


def run_student_kd_validation_inference(
    samples: Iterable[DatasetSample],
    *,
    engine: StudentKDInferenceEngine,
    output_path: str | Path,
    manifest_path: str | Path,
    dataset_path: str | Path,
    retrieval_config_path: str | Path,
    ontology_index: OntologyIndexReference,
    adapter_path: str | Path,
    model_name: str = DEFAULT_STUDENT_MODEL,
    requested_model_revision: str | None = None,
    experiment_id: str = "r2_07_qwen3_1_7b_kd_validation",
    limit: int | None = None,
    seed: int = DEFAULT_SEED,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
    timestamp: Callable[[], datetime] | None = None,
) -> tuple[list[StudentPrediction], StudentKDInferenceManifest]:
    """Checkpoint every completed validation prediction in canonical source order."""
    source_samples = list(samples)
    if any(sample.split != "validation" for sample in source_samples):
        raise StudentKDInferenceError("R2-07 inference input must contain validation samples only")
    if limit is not None and limit <= 0:
        raise StudentKDInferenceError("limit must be positive")
    selected = source_samples[:limit] if limit is not None else source_samples
    if not selected:
        raise StudentKDInferenceError("At least one validation sample is required")

    output = Path(output_path)
    manifest_output = Path(manifest_path)
    output_existed = output.exists()
    store = StudentPredictionStore(output, (sample.id for sample in selected), resume=resume)
    skipped_existing_count = len(store)
    now = timestamp or (lambda: datetime.now(timezone.utc))
    created_at = now()
    manifest = _build_kd_inference_manifest(
        engine=engine,
        experiment_id=experiment_id,
        model_name=model_name,
        requested_model_revision=requested_model_revision,
        adapter_path=adapter_path,
        dataset_path=dataset_path,
        retrieval_config_path=retrieval_config_path,
        ontology_index=ontology_index,
        output_path=output,
        sample_ids=[sample.id for sample in selected],
        seed=seed,
        completed_count=len(store),
        resumed=resume,
        skipped_existing_count=skipped_existing_count,
        created_at=created_at,
    )
    if resume and output_existed:
        existing_manifest = load_student_kd_inference_manifest(manifest_output)
        validate_student_kd_resume_compatibility(existing_manifest, manifest)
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
            raise StudentKDInferenceError(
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


def build_frozen_ontology_index_reference(
    index_dir: str | Path,
    *,
    retriever: Any,
) -> OntologyIndexReference:
    """Build and verify the canonical R2-03 index identity."""
    try:
        reference = build_ontology_index_reference(index_dir, retriever=retriever)
    except ValueError as exc:
        raise StudentKDInferenceError(str(exc)) from exc
    mismatches = [
        field
        for field, expected in EXPECTED_ONTOLOGY_INDEX_SHA256.items()
        if getattr(reference, field) != expected
    ]
    if mismatches:
        details = ", ".join(
            f"{field}={getattr(reference, field)} "
            f"(expected {EXPECTED_ONTOLOGY_INDEX_SHA256[field]})"
            for field in mismatches
        )
        raise StudentKDInferenceError("Frozen R2-03 ontology index mismatch: " + details)
    return reference.model_copy(update={"path": str(Path(index_dir).expanduser().resolve())})


def adapter_identity(path: str | Path) -> StudentKDAdapterIdentity:
    adapter_path = Path(path).expanduser().resolve()
    config_path = adapter_path / "adapter_config.json"
    model_path = adapter_path / "adapter_model.safetensors"
    missing = [str(item) for item in (config_path, model_path) if not item.is_file()]
    if missing:
        raise StudentKDInferenceError(f"KD adapter is missing required files: {missing}")
    return StudentKDAdapterIdentity(
        path=str(adapter_path),
        adapter_config_sha256=file_sha256(config_path),
        adapter_model_sha256=file_sha256(model_path),
    )


def load_student_kd_inference_manifest(path: str | Path) -> StudentKDInferenceManifest:
    manifest_path = Path(path)
    if not manifest_path.exists():
        raise StudentKDInferenceError(
            f"Resume requires the existing KD inference manifest: {manifest_path}"
        )
    try:
        return StudentKDInferenceManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError, ValidationError) as exc:
        raise StudentKDInferenceError(
            f"Unable to load KD inference resume manifest {manifest_path}: {exc}"
        ) from exc


def validate_student_kd_resume_compatibility(
    existing: StudentKDInferenceManifest,
    requested: StudentKDInferenceManifest,
) -> None:
    fields = (
        "experiment_id",
        "model_name",
        "model_revision",
        "requested_model_revision",
        "tokenizer_revision",
        "adapter",
        "runtime_dtype",
        "prompt_version",
        "ontology_context_rendering_version",
        "dataset_split",
        "sample_count",
        "selected_sample_ids_sha256",
        "generation_settings",
        "seed",
        "retrieval_config_path",
        "retrieval_config_sha256",
        "ontology_index",
        "dataset_hashes",
        "prediction_output_path",
    )
    mismatches = [
        field for field in fields if getattr(existing, field) != getattr(requested, field)
    ]
    if mismatches:
        raise StudentKDInferenceError(
            "Resume configuration is incompatible with the existing KD manifest: "
            + ", ".join(mismatches)
        )


def audit_student_kd_inference_inputs(
    samples: Iterable[DatasetSample],
    *,
    retriever: KDInferenceRetriever,
    limit: int = 5,
) -> StudentKDInferenceInputAudit:
    """Build real prompts and emit only safe counts and trace IDs."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    selected = list(samples)[:limit]
    if len(selected) != limit:
        raise StudentKDInferenceError(f"Expected {limit} validation samples")
    ids = [sample.id for sample in selected]
    duplicate_count = sum(count - 1 for count in Counter(ids).values() if count > 1)
    if duplicate_count:
        raise StudentKDInferenceError("Validation input contains duplicate sample IDs")
    text_present_count = 0
    context_present_count = 0
    for sample in selected:
        messages = build_student_kd_inference_messages(sample, retriever)
        rendered = "\n".join(message.content for message in messages)
        text_present_count += sample.text in rendered
        context_present_count += "Ontology schema context" in rendered
        if sample.id in rendered:
            raise StudentKDInferenceError(f"sample_id leaked into prompt: {sample.id}")
    return StudentKDInferenceInputAudit(
        sample_count=len(selected),
        unique_sample_id_count=len(set(ids)),
        retrieval_success_count=len(selected),
        text_present_count=text_present_count,
        ontology_context_present_count=context_present_count,
        sample_ids=ids,
    )


def write_validation_subset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    limit: int = 5,
) -> list[str]:
    """Copy exact first validation JSONL records without reserializing their content."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    source_path = Path(input_path)
    lines = [line for line in source_path.read_bytes().splitlines(keepends=True) if line.strip()]
    if len(lines) < limit:
        raise StudentKDInferenceError(f"Validation source contains fewer than {limit} records")
    selected_lines = lines[:limit]
    samples: list[DatasetSample] = []
    for line_number, line in enumerate(selected_lines, start=1):
        try:
            sample = DatasetSample.model_validate_json(line)
        except ValidationError as exc:
            raise StudentKDInferenceError(
                f"Invalid validation subset source at line {line_number}: {exc}"
            ) from exc
        if sample.split != "validation":
            raise StudentKDInferenceError("R2-07 subset source must contain validation only")
        samples.append(sample)
    ids = [sample.id for sample in samples]
    if len(ids) != len(set(ids)):
        raise StudentKDInferenceError("Validation subset contains duplicate sample IDs")
    atomic_write_bytes(output_path, b"".join(selected_lines))
    return ids


def _build_kd_inference_manifest(
    *,
    engine: StudentKDInferenceEngine,
    experiment_id: str,
    model_name: str,
    requested_model_revision: str | None,
    adapter_path: str | Path,
    dataset_path: str | Path,
    retrieval_config_path: str | Path,
    ontology_index: OntologyIndexReference,
    output_path: str | Path,
    sample_ids: list[str],
    seed: int,
    completed_count: int,
    resumed: bool,
    skipped_existing_count: int,
    created_at: datetime,
) -> StudentKDInferenceManifest:
    return StudentKDInferenceManifest(
        experiment_id=experiment_id,
        git_commit=_git_commit(),
        model_name=model_name,
        model_revision=_revision(getattr(engine.model, "config", None)),
        requested_model_revision=requested_model_revision,
        tokenizer_revision=_revision(engine.tokenizer),
        adapter=adapter_identity(adapter_path),
        runtime_dtype=engine.runtime_dtype,
        prompt_version=STUDENT_KD_PROMPT_VERSION,
        ontology_context_rendering_version=STUDENT_KD_FORMATTER_VERSION,
        sample_count=len(sample_ids),
        selected_sample_ids_sha256=bytes_sha256(stable_json(sample_ids).encode("utf-8")),
        generation_settings={
            "do_sample": False,
            "max_new_tokens": engine.max_new_tokens,
            "enable_thinking": False,
        },
        seed=seed,
        retrieval_config_path=str(Path(retrieval_config_path).expanduser().resolve()),
        retrieval_config_sha256=file_sha256(retrieval_config_path),
        ontology_index=ontology_index,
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
