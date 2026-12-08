"""Lazy, deterministic Qwen Student inference for the validation split only."""

import importlib.metadata
import platform
import random
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.hardware import cuda_has_native_bf16
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.io import atomic_write_json, file_sha256
from medtext2kg.student.models import (
    StudentExperimentManifest,
    StudentPrediction,
    StudentPredictionStatus,
)
from medtext2kg.student.parser import StudentOutputError, parse_student_graph
from medtext2kg.student.prediction_storage import StudentPredictionStore
from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION, build_student_messages
from medtext2kg.student.runtime_confidence import (
    RuntimeConfidenceConfig,
    RuntimeConfidenceContext,
    RuntimeConfidenceEvidence,
    attach_instrumentation_equivalence,
    generate_with_confidence,
    unavailable_confidence_evidence,
)
from medtext2kg.validation.ontology_validator import OntologyValidator

DEFAULT_STUDENT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_MAX_NEW_TOKENS = 1536
DEFAULT_SEED = 42


class StudentInferenceError(RuntimeError):
    """Student inference cannot proceed safely on the requested environment or data."""


@dataclass(frozen=True)
class StudentInferenceRuntime:
    """Explicit dtype and placement for one-device R2-06 inference."""

    device: str
    dtype_name: str
    dtype: Any
    device_map: str | dict[str, int]


def select_inference_runtime(torch_module: Any) -> StudentInferenceRuntime:
    """Keep Qwen3-1.7B on CPU or CUDA device 0 with a native dtype."""
    if not torch_module.cuda.is_available():
        return StudentInferenceRuntime(
            device="cpu",
            dtype_name="float32",
            dtype=torch_module.float32,
            device_map="cpu",
        )
    if cuda_has_native_bf16(torch_module):
        return StudentInferenceRuntime(
            device="cuda:0",
            dtype_name="bfloat16",
            dtype=torch_module.bfloat16,
            device_map={"": 0},
        )
    return StudentInferenceRuntime(
        device="cuda:0",
        dtype_name="float16",
        dtype=torch_module.float16,
        device_map={"": 0},
    )


class StudentInferenceEngine:
    """Generate strict GraphIR with one prompt shared by zero-shot and adapter runs."""

    final_prompt_version = STUDENT_SFT_PROMPT_VERSION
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
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self.model = model
        self.tokenizer = tokenizer
        self.validator = validator or OntologyValidator(load_ontology())
        self.max_new_tokens = max_new_tokens
        self.runtime_dtype = runtime_dtype
        self._clock = clock

    @classmethod
    def load(
        cls,
        model_name: str = DEFAULT_STUDENT_MODEL,
        *,
        revision: str | None = None,
        adapter_path: str | Path | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> "StudentInferenceEngine":
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise StudentInferenceError(
                "Student inference dependencies are unavailable; install the student extra"
            ) from exc
        runtime = select_inference_runtime(torch)
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            revision=revision,
            device_map=runtime.device_map,
            dtype=runtime.dtype,
        )
        if adapter_path is not None:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise StudentInferenceError(
                    "PEFT is required to load an R2-06 adapter; install the student extra"
                ) from exc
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
            raise StudentInferenceError("R2-06 inference is restricted to validation split")
        if (
            confidence_config is not None
            and confidence_config.enabled
            and confidence_context is None
        ):
            raise StudentInferenceError("confidence-enabled inference requires a runtime context")
        messages = [message.model_dump() for message in build_student_messages(sample.text)]
        started_at = self._clock()
        input_token_count = 0
        confidence_evidence: RuntimeConfidenceEvidence | None = None
        try:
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


def set_inference_seed(seed: int) -> None:
    """Seed available runtimes without requiring optional packages at import time."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def run_validation_inference(
    samples: Iterable[DatasetSample],
    *,
    engine: StudentInferenceEngine,
    output_path: str | Path,
    model_name: str,
    dataset_path: str | Path,
    manifest_path: str | Path,
    experiment_id: str,
    adapter_path: str | Path | None = None,
    requested_model_revision: str | None = None,
    max_samples: int | None = None,
    seed: int = DEFAULT_SEED,
    resume: bool = False,
    progress: Callable[[str], None] | None = None,
    timestamp: Callable[[], datetime] | None = None,
) -> tuple[list[StudentPrediction], StudentExperimentManifest]:
    """Run validation inference with one durable, ordered checkpoint per sample."""
    source_samples = list(samples)
    if any(sample.split != "validation" for sample in source_samples):
        raise StudentInferenceError("R2-06 inference input must contain validation samples only")
    selected = source_samples[:max_samples] if max_samples is not None else source_samples
    output = Path(output_path)
    manifest_output = Path(manifest_path)
    output_existed = output.exists()
    store = StudentPredictionStore(
        output,
        (sample.id for sample in selected),
        resume=resume,
    )
    skipped_existing_count = len(store)
    now = timestamp or (lambda: datetime.now(timezone.utc))
    created_at = now()
    manifest = _build_experiment_manifest(
        engine=engine,
        experiment_id=experiment_id,
        model_name=model_name,
        requested_model_revision=requested_model_revision,
        adapter_path=adapter_path,
        dataset_path=dataset_path,
        output_path=output,
        seed=seed,
        total_input_samples=len(selected),
        completed_count=len(store),
        resumed=resume,
        skipped_existing_count=skipped_existing_count,
        created_at=created_at,
    )
    if resume and output_existed:
        existing_manifest = _load_experiment_manifest(manifest_output)
        _validate_resume_compatibility(existing_manifest, manifest)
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
            raise StudentInferenceError(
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


def _build_experiment_manifest(
    *,
    engine: StudentInferenceEngine,
    experiment_id: str,
    model_name: str,
    requested_model_revision: str | None,
    adapter_path: str | Path | None,
    dataset_path: str | Path,
    output_path: str | Path,
    seed: int,
    total_input_samples: int,
    completed_count: int,
    resumed: bool,
    skipped_existing_count: int,
    created_at: datetime,
) -> StudentExperimentManifest:
    return StudentExperimentManifest(
        experiment_id=experiment_id,
        git_commit=_git_commit(),
        model_name=model_name,
        model_revision=_revision(getattr(engine.model, "config", None)),
        tokenizer_revision=_revision(engine.tokenizer),
        adapter_path=_normalized_path(adapter_path),
        prompt_version=STUDENT_SFT_PROMPT_VERSION,
        dataset_split="validation",
        sample_count=total_input_samples,
        generation_settings={
            "do_sample": False,
            "max_new_tokens": engine.max_new_tokens,
            "thinking": False,
        },
        seed=seed,
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        dataset_hashes={"validation": file_sha256(dataset_path)},
        created_at=created_at,
        requested_model_revision=requested_model_revision,
        prediction_output_path=str(Path(output_path).resolve()),
        total_input_samples=total_input_samples,
        completed_count=completed_count,
        remaining_count=total_input_samples - completed_count,
        resumed=resumed,
        skipped_existing_count=skipped_existing_count,
    )


def _load_experiment_manifest(path: Path) -> StudentExperimentManifest:
    if not path.exists():
        raise StudentInferenceError(f"Resume requires the existing experiment manifest: {path}")
    try:
        return StudentExperimentManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError) as exc:
        raise StudentInferenceError(f"Unable to load resume manifest {path}: {exc}") from exc


def _validate_resume_compatibility(
    existing: StudentExperimentManifest,
    requested: StudentExperimentManifest,
) -> None:
    mismatches: list[str] = []

    def compare(field: str) -> None:
        if getattr(existing, field) != getattr(requested, field):
            mismatches.append(field)

    for field in (
        "experiment_id",
        "model_name",
        "model_revision",
        "tokenizer_revision",
        "requested_model_revision",
        "prompt_version",
        "dataset_split",
        "sample_count",
        "generation_settings",
        "seed",
        "dataset_hashes",
    ):
        compare(field)
    if _normalized_path(existing.adapter_path) != _normalized_path(requested.adapter_path):
        mismatches.append("adapter_path")
    if existing.prediction_output_path is not None and (
        str(Path(existing.prediction_output_path).resolve())
        != str(Path(requested.prediction_output_path or "").resolve())
    ):
        mismatches.append("prediction_output_path")
    if mismatches:
        raise StudentInferenceError(
            "Resume configuration is incompatible with the existing manifest: "
            + ", ".join(mismatches)
        )


def _normalized_path(path: str | Path | None) -> str | None:
    return str(Path(path).expanduser().resolve()) if path is not None else None


def _revision(value: Any) -> str | None:
    candidates = [
        getattr(value, "_commit_hash", None),
        getattr(value, "revision", None),
    ]
    init_kwargs = getattr(value, "init_kwargs", None)
    if isinstance(init_kwargs, dict):
        candidates.append(init_kwargs.get("_commit_hash"))
        candidates.append(init_kwargs.get("revision"))
    return next((candidate for candidate in candidates if isinstance(candidate, str)), None)


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit or None


def _version_metadata() -> dict[str, Any]:
    versions: dict[str, Any] = {}
    for package in ("torch", "transformers", "peft", "bitsandbytes"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _hardware_metadata() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cuda_available": False,
        "cuda_version": None,
        "gpu": None,
    }
    try:
        import torch
    except ImportError:
        return metadata
    metadata["cuda_available"] = torch.cuda.is_available()
    metadata["cuda_version"] = getattr(torch.version, "cuda", None)
    if torch.cuda.is_available():
        metadata["gpu"] = torch.cuda.get_device_name(0)
    return metadata
