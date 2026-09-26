"""Durability and duplicate-prevention tests for distillation checkpoints."""

from datetime import datetime, timezone

import pytest

from medtext2kg.distillation.models import (
    DistillationRecord,
    DistillationStatus,
    TeacherGenerationMetadata,
)
from medtext2kg.distillation.storage import DistillationRecordStore, DistillationStoreError
from medtext2kg.retrieval.retriever import OntologyRetrievalError
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult
from tests.distillation_fakes import fake_ontology_context


def record(sample_id: str, *, text: str = "Original text.") -> DistillationRecord:
    graph = GraphIR(document_id=sample_id)
    return DistillationRecord(
        sample_id=sample_id,
        source="fixture",
        text=text,
        ontology_context=fake_ontology_context(),
        gold_graph=graph,
        teacher_output=graph,
        validation=ValidationResult(is_valid=True),
        status=DistillationStatus.VALID,
        raw_teacher_response="{}",
        teacher_metadata=TeacherGenerationMetadata(
            teacher_provider="fake",
            teacher_model="fake-model",
            prompt_version="teacher_distillation_v2",
            ontology_version="1.0.0",
            retrieval_embedding_model="fake-embedder",
            generation_timestamp=datetime.now(timezone.utc),
            attempt_count=1,
        ),
    )


def test_each_upsert_is_immediately_readable_as_complete_jsonl(tmp_path):
    path = tmp_path / "nested" / "teacher_records.jsonl"
    store = DistillationRecordStore(path)

    store.upsert(record("sample-1"))
    assert DistillationRecordStore(path).get("sample-1") is not None
    store.upsert(record("sample-2"))

    reopened = DistillationRecordStore(path)
    assert [item.sample_id for item in reopened.records()] == ["sample-1", "sample-2"]
    assert path.read_bytes().endswith(b"\n")


def test_upsert_replaces_by_sample_id_without_creating_history_ambiguity(tmp_path):
    path = tmp_path / "teacher_records.jsonl"
    store = DistillationRecordStore(path)

    store.upsert(record("sample-1"))
    store.upsert(record("sample-1", text="Replacement text."))

    assert len(store) == 1
    assert store.get("sample-1").text == "Replacement text."
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_existing_duplicate_sample_ids_are_rejected(tmp_path):
    path = tmp_path / "teacher_records.jsonl"
    serialized = record("duplicate").model_dump_json()
    path.write_text(f"{serialized}\n{serialized}\n", encoding="utf-8")

    with pytest.raises(DistillationStoreError, match="Duplicate sample_id"):
        DistillationRecordStore(path)


def test_malformed_checkpoint_fails_with_path_context(tmp_path):
    path = tmp_path / "teacher_records.jsonl"
    path.write_text("not-json\n", encoding="utf-8")

    with pytest.raises(DistillationStoreError, match="Unable to load"):
        DistillationRecordStore(path)


def test_test_module_does_not_need_real_retrieval_runtime():
    error = OntologyRetrievalError("fixture")
    assert str(error) == "fixture"
