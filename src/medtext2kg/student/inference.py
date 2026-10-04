"""Lazy, deterministic Qwen Student inference for the validation split only."""

import importlib.metadata
import platform
import random
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.hardware import cuda_has_native_bf16
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.student.io import atomic_write_bytes, atomic_write_json, file_sha256, jsonl_bytes
from medtext2kg.student.models import (
    StudentExperimentManifest,
    StudentPrediction,
    StudentPredictionStatus,
)
from medtext2kg.student.parser import StudentOutputError, parse_student_graph
from medtext2kg.student.prompts import STUDENT_SFT_PROMPT_VERSION, build_student_messages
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

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        validator: OntologyValidator | None = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self.model = model
        self.tokenizer = tokenizer
        self.validator = validator or OntologyValidator(load_ontology())
        self.max_new_tokens = max_new_tokens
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
        return cls(model=model, tokenizer=tokenizer, max_new_tokens=max_new_tokens)

    def predict(self, sample: DatasetSample) -> StudentPrediction:
        if sample.split != "validation":
            raise StudentInferenceError("R2-06 inference is restricted to validation split")
        messages = [message.model_dump() for message in build_student_messages(sample.text)]
        started_at = self._clock()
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
            input_ids = encoded["input_ids"]
            input_token_count = int(input_ids.shape[-1])
            generation = self.model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=(
                    self.tokenizer.pad_token_id
                    if self.tokenizer.pad_token_id is not None
                    else self.tokenizer.eos_token_id
                ),
            )
            output_ids = generation[0][input_token_count:]
            output_token_count = len(output_ids)
            raw_response = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        except Exception as exc:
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
    max_samples: int | None = None,
    seed: int = DEFAULT_SEED,
    timestamp: Callable[[], datetime] | None = None,
) -> tuple[list[StudentPrediction], StudentExperimentManifest]:
    source_samples = list(samples)
    if any(sample.split != "validation" for sample in source_samples):
        raise StudentInferenceError("R2-06 inference input must contain validation samples only")
    selected = source_samples[:max_samples] if max_samples is not None else source_samples
    predictions = [engine.predict(sample) for sample in selected]
    atomic_write_bytes(output_path, jsonl_bytes(predictions))

    now = timestamp or (lambda: datetime.now(timezone.utc))
    manifest = StudentExperimentManifest(
        experiment_id=experiment_id,
        git_commit=_git_commit(),
        model_name=model_name,
        model_revision=_revision(getattr(engine.model, "config", None)),
        tokenizer_revision=_revision(engine.tokenizer),
        adapter_path=str(adapter_path) if adapter_path is not None else None,
        prompt_version=STUDENT_SFT_PROMPT_VERSION,
        dataset_split="validation",
        sample_count=len(selected),
        generation_settings={
            "do_sample": False,
            "max_new_tokens": engine.max_new_tokens,
            "thinking": False,
        },
        seed=seed,
        hardware=_hardware_metadata(),
        versions=_version_metadata(),
        dataset_hashes={"validation": file_sha256(dataset_path)},
        created_at=now(),
    )
    atomic_write_json(manifest_path, manifest)
    return predictions, manifest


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
