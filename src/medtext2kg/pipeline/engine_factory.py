"""Student inference engine selection (R5-04 / D-06).

Clinical mode is the default and fails closed: without a validated R3 adapter the
service refuses to start. ``MockStudentEngine`` is only ever used when the
operator explicitly sets ``DEMO_MODE=true``.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from medtext2kg.config import Settings, get_settings

logger = logging.getLogger(__name__)

ENGINE_MODE_CLINICAL = "r3_clinical"
ENGINE_MODE_DEMO = "mock_demo"


class EngineConfigurationError(RuntimeError):
    """Clinical student adapter is missing or invalid (fail-closed)."""


class ClinicalStudentEngineAdapter:
    """Adapts sample-based R3 engines to the pipeline's text-based protocol."""

    name = ENGINE_MODE_CLINICAL

    def __init__(self, engine: Any, *, adapter_identity: Any | None = None) -> None:
        self._engine = engine
        self.adapter_identity = adapter_identity

    def predict(self, text: str, *, context: dict[str, Any] | None = None) -> dict[str, Any]:
        from medtext2kg.datasets.models import DatasetSample

        sample = DatasetSample(
            id=f"live-{uuid4().hex[:12]}",
            source="clinical_api",
            text=text,
            ontology_context=context or None,
        )
        prediction = self._engine.predict(sample)
        graph = getattr(prediction, "graph", None)
        payload: dict[str, Any] = {
            "engine_status": str(getattr(prediction, "status", "")),
            "engine": self.name,
        }
        if graph is None:
            raise RuntimeError("Clinical inference did not produce a graph")
        payload["graph"] = graph.model_dump(mode="json")
        return payload


def build_student_model(settings: Settings | None = None) -> tuple[Any, str]:
    """Return ``(engine, mode)`` for the configured runtime mode."""
    cfg = settings or get_settings()

    if cfg.demo_mode:
        from medtext2kg.pipeline.e2e import MockStudentEngine

        logger.warning(
            "DEMO_MODE=true - serving MockStudentEngine keyword rules; not clinical grade."
        )
        return MockStudentEngine(), ENGINE_MODE_DEMO

    adapter_path = cfg.student_adapter_path
    config_path = cfg.student_training_config_path
    if not adapter_path or not config_path:
        raise EngineConfigurationError(
            "Clinical mode requires STUDENT_ADAPTER_PATH and STUDENT_TRAINING_CONFIG_PATH. "
            "Set DEMO_MODE=true only for non-clinical demonstration environments."
        )
    if not Path(adapter_path).exists():
        raise EngineConfigurationError(f"Student adapter path not found: {adapter_path}")
    if not Path(config_path).exists():
        raise EngineConfigurationError(f"Student training config not found: {config_path}")

    from medtext2kg.student.r3_inference import (
        R3InferenceError,
        load_r3_inference_engine,
        load_r3_training_config,
    )

    try:
        training_config = load_r3_training_config(config_path)
        engine, identity, index_hash = load_r3_inference_engine(
            training_config,
            adapter_path,
            regime=cfg.student_regime,
            checkpoint_step=cfg.student_checkpoint_step,
            ontology_index=cfg.student_ontology_index,
        )
    except R3InferenceError as exc:
        raise EngineConfigurationError(f"Clinical student adapter rejected: {exc}") from exc
    except ImportError as exc:
        raise EngineConfigurationError(
            "Student inference dependencies are unavailable; install the 'student' extra."
        ) from exc

    logger.info(
        "Clinical student adapter loaded: base=%s checkpoint_step=%s ontology_index_hash=%s",
        identity.base_model,
        identity.checkpoint_step,
        index_hash,
    )
    return ClinicalStudentEngineAdapter(engine, adapter_identity=identity), ENGINE_MODE_CLINICAL


_engine_singleton: Any | None = None
_engine_mode: str | None = None
_engine_lock = threading.Lock()


def get_shared_student_model() -> tuple[Any, str]:
    """Process-wide engine instance so warm-up happens once at startup."""
    global _engine_singleton, _engine_mode
    if _engine_singleton is None:
        with _engine_lock:
            if _engine_singleton is None:
                _engine_singleton, _engine_mode = build_student_model()
    return _engine_singleton, _engine_mode or ENGINE_MODE_CLINICAL


def reset_shared_student_model() -> None:
    global _engine_singleton, _engine_mode
    with _engine_lock:
        _engine_singleton = None
        _engine_mode = None


def is_demo_mode(settings: Settings | None = None) -> bool:
    return bool((settings or get_settings()).demo_mode)
