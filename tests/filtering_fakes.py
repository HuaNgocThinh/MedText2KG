"""Network-free fixtures for R2-05 filtering and repair tests."""

from datetime import datetime, timezone

from pydantic import JsonValue

from medtext2kg.distillation.models import (
    DistillationError,
    DistillationRecord,
    DistillationStatus,
    TeacherGenerationMetadata,
)
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.schemas.relation import MedicalRelation
from medtext2kg.validation.ontology_validator import OntologyValidator
from tests.distillation_fakes import fake_ontology_context


def medical_graph(
    *,
    patient_id: str = "patient_1",
    target_id: str = "disease_1",
    target_type: str = "Disease",
    target_name: str = "Flu",
    relation: str = "HAS_DISEASE",
    document_id: str | None = "sample-1",
) -> GraphIR:
    return GraphIR(
        document_id=document_id,
        entities=[
            MedicalEntity(
                id=patient_id,
                type="Patient",
                properties={"patient_id": patient_id},
            ),
            MedicalEntity(
                id=target_id,
                type=target_type,
                canonical_name=target_name,
                surface_form=target_name,
                properties={},
            ),
        ],
        relations=[
            MedicalRelation(
                source=patient_id,
                relation=relation,
                target=target_id,
            )
        ],
    )


def graph_with_target_identity(
    *,
    surface_form: str | None,
    canonical_name: str | None,
    target_type: str = "Disease",
    relation: str = "HAS_DISEASE",
    patient_id: str = "patient_1",
    target_id: str = "target_1",
    properties: dict[str, JsonValue] | None = None,
    concept_id: str | None = None,
) -> GraphIR:
    graph = medical_graph(
        patient_id=patient_id,
        target_id=target_id,
        target_type=target_type,
        target_name="placeholder",
        relation=relation,
    )
    target = graph.entities[1].model_copy(
        update={
            "surface_form": surface_form,
            "canonical_name": canonical_name,
            "properties": properties or {},
            "concept_id": concept_id,
        }
    )
    return graph.model_copy(update={"entities": [graph.entities[0], target]})


def metadata() -> TeacherGenerationMetadata:
    return TeacherGenerationMetadata(
        teacher_provider="fake_teacher",
        teacher_model="fake-model",
        prompt_version="teacher_distillation_v2",
        ontology_version="1.0.0",
        retrieval_embedding_model="fake-embedder",
        generation_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        attempt_count=1,
    )


def distillation_record(
    *,
    status: DistillationStatus = DistillationStatus.VALID,
    teacher_graph: GraphIR | None = None,
    gold_graph: GraphIR | None = None,
    sample_id: str = "sample-1",
    text: str = "The patient has flu.",
    raw_teacher_response: str | None = None,
) -> DistillationRecord:
    teacher_graph = teacher_graph or medical_graph(document_id=sample_id)
    gold_graph = gold_graph or medical_graph(
        patient_id="patient:source-123",
        target_id="disease:flu",
        document_id=sample_id,
    )
    context = fake_ontology_context()
    validator = OntologyValidator(load_ontology())

    if status is DistillationStatus.VALID:
        return DistillationRecord(
            sample_id=sample_id,
            source="fixture",
            text=text,
            ontology_context=context,
            gold_graph=gold_graph,
            teacher_output=teacher_graph,
            validation=validator.validate(teacher_graph),
            status=status,
            raw_teacher_response=teacher_graph.model_dump_json(),
            teacher_metadata=metadata(),
        )
    if status is DistillationStatus.ONTOLOGY_INVALID:
        return DistillationRecord(
            sample_id=sample_id,
            source="fixture",
            text=text,
            ontology_context=context,
            gold_graph=gold_graph,
            teacher_output=teacher_graph,
            validation=validator.validate(teacher_graph),
            status=status,
            raw_teacher_response=teacher_graph.model_dump_json(),
            teacher_metadata=metadata(),
            error=DistillationError(code="ONTOLOGY_INVALID", message="Ontology rejected graph"),
        )
    if status is DistillationStatus.PARSE_ERROR:
        return DistillationRecord(
            sample_id=sample_id,
            source="fixture",
            text=text,
            ontology_context=context,
            gold_graph=gold_graph,
            status=status,
            raw_teacher_response=raw_teacher_response or "not-json",
            teacher_metadata=metadata(),
            error=DistillationError(code="TeacherMalformedJSONError", message="Invalid JSON"),
        )
    if status is DistillationStatus.PROVIDER_ERROR:
        return DistillationRecord(
            sample_id=sample_id,
            source="fixture",
            text=text,
            ontology_context=context,
            gold_graph=gold_graph,
            status=status,
            teacher_metadata=metadata(),
            error=DistillationError(code="TeacherProviderError", message="Provider failed"),
        )
    return DistillationRecord(
        sample_id=sample_id,
        source="fixture",
        text=text,
        ontology_context=None,
        gold_graph=gold_graph,
        status=DistillationStatus.RETRIEVAL_ERROR,
        teacher_metadata=metadata(),
        error=DistillationError(code="OntologyRetrievalError", message="Retrieval failed"),
    )


def invalid_ontology_graph(*, document_id: str = "sample-1") -> GraphIR:
    return medical_graph(
        target_type="Drug",
        relation="HAS_DISEASE",
        document_id=document_id,
    )


def repair_json(graph: GraphIR | None = None) -> str:
    graph = graph or medical_graph(document_id=None)
    return graph.model_copy(update={"document_id": None}).model_dump_json(exclude_none=False)
