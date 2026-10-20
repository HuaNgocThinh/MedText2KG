"""Gold-first R3-06 training-data rendering and frozen-index accounting."""

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from pydantic import ValidationError

from medtext2kg.retrieval.index import StoredVectorMetadata
from medtext2kg.retrieval.models import (
    OntologyContext,
    RetrievalMetadata,
    RetrievedOntologyItem,
)
from medtext2kg.retrieval.r3_ablation import verify_index_identity
from medtext2kg.retrieval.r3_ablation_models import load_r3_retrieval_config
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.student.io import stable_json
from medtext2kg.student.kd_prompts import build_student_kd_messages
from medtext2kg.student.kd_text_only_prompts import build_student_kd_text_only_messages
from medtext2kg.student.models import StudentMessage
from medtext2kg.student.parser import parse_student_graph
from medtext2kg.student.r3_training_models import RobustTrainingRecord
from medtext2kg.validation.ontology_validator import OntologyValidator


class R3TrainingDataError(ValueError):
    """R3 training data violates its Gold, ontology, or leakage contract."""


_AUDIT_FIELD_NAMES = (
    "sample_id",
    "source_sample_id",
    "source_dataset_id",
    "source_split",
    "source_family",
    "difficulty_tags",
    "shift_family",
    "shift_type",
    "training_regime",
    "mixture_id",
    "audit_metrics",
    "evaluation_metrics",
    "mixture_bookkeeping",
    "provenance",
)
_EXPLICIT_AUDIT_FIELD_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\"|')?(?P<field>"
    + "|".join(map(re.escape, _AUDIT_FIELD_NAMES))
    + r")(?:\"|')?\s*(?::|=)",
    re.IGNORECASE,
)


def _find_explicit_audit_fields(messages: list[StudentMessage]) -> list[str]:
    """Find serialized audit fields without treating ordinary words as leakage."""
    fields: list[str] = []
    for message in messages:
        if message.role == "assistant":
            continue
        fields.extend(
            match.group("field") for match in _EXPLICIT_AUDIT_FIELD_RE.finditer(message.content)
        )
    return list(dict.fromkeys(fields))


def verify_frozen_retrieval_index(index_dir: str | Path) -> str:
    """Verify the R3-05 bundle before it is used as ontology-aware context."""
    try:
        policy = load_r3_retrieval_config().retrieval_index_policy
        return verify_index_identity(index_dir, policy)
    except Exception as exc:
        raise R3TrainingDataError(f"Frozen retrieval index verification failed: {exc}") from exc


def load_r3_training_jsonl(path: str | Path) -> Iterator[RobustTrainingRecord]:
    input_path = Path(path)
    try:
        with input_path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if line.strip():
                    yield RobustTrainingRecord.model_validate_json(line)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise R3TrainingDataError(f"Invalid R3 training JSONL {input_path}: {exc}") from exc


def sanitize_gold_target(graph: GraphIR) -> GraphIR:
    """Remove document and audit metadata while preserving the Gold graph facts."""
    validated = GraphIR.model_validate(graph)
    id_counters: dict[str, int] = {}
    id_map: dict[str, str] = {}
    entities = []
    for entity in validated.entities:
        id_counters[entity.type] = id_counters.get(entity.type, 0) + 1
        local_id = f"{entity.type.casefold()}_{id_counters[entity.type]}"
        id_map[entity.id] = local_id
        properties = dict(entity.properties)
        if entity.type == "Patient" and "patient_id" in properties:
            properties["patient_id"] = local_id
        entities.append(
            entity.model_copy(update={"id": local_id, "properties": properties, "provenance": None})
        )
    relations = [
        relation.model_copy(
            update={
                "id": f"relation_{index}",
                "source": id_map[relation.source],
                "target": id_map[relation.target],
                "provenance": None,
            }
        )
        for index, relation in enumerate(validated.relations, start=1)
    ]
    return validated.model_copy(
        update={"document_id": None, "metadata": {}, "entities": entities, "relations": relations}
    )


def target_json(graph: GraphIR) -> str:
    target = sanitize_gold_target(graph)
    parsed = parse_student_graph(stable_json(target))
    if parsed != target:
        raise R3TrainingDataError("Gold target did not round-trip through GraphIR parsing")
    return stable_json(target)


def build_frozen_index_context(index_dir: str | Path) -> OntologyContext:
    """Read the frozen document metadata without loading or mutating FAISS."""
    directory = Path(index_dir)
    contexts: dict[str, list[RetrievedOntologyItem]] = {"entity": [], "relation": []}
    for filename, kind in (("entities.json", "entity"), ("relations.json", "relation")):
        try:
            stored = StoredVectorMetadata.model_validate_json(
                (directory / filename).read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, ValidationError) as exc:
            raise R3TrainingDataError(
                f"Unable to read frozen retrieval metadata {filename}"
            ) from exc
        for document in stored.documents:
            if document.kind != kind:
                raise R3TrainingDataError(f"Frozen metadata {filename} contains an unexpected kind")
            contexts[kind].append(
                RetrievedOntologyItem.from_document(document, inclusion_reason="retrieved")
            )
    return OntologyContext(
        entities=sorted(contexts["entity"], key=lambda item: item.name),
        relations=sorted(contexts["relation"], key=lambda item: item.name),
        retrieval_metadata=RetrievalMetadata(
            model="frozen_index_schema",
            entity_top_k=max(1, len(contexts["entity"])),
            relation_top_k=max(1, len(contexts["relation"])),
            include_relation_endpoints=True,
        ),
    )


def graph_index_coverage(
    graph: GraphIR,
    *,
    entity_vocabulary: Iterable[str],
    relation_vocabulary: Iterable[str],
) -> dict[str, object]:
    entity_vocab = set(entity_vocabulary)
    relation_vocab = set(relation_vocabulary)
    entity_targets = sorted({entity.type for entity in graph.entities})
    relation_targets = sorted({relation.relation for relation in graph.relations})
    uncovered_entities = tuple(sorted(set(entity_targets) - entity_vocab))
    uncovered_relations = tuple(sorted(set(relation_targets) - relation_vocab))
    return {
        "entity_index_covered_target_count": len(entity_targets) - len(uncovered_entities),
        "relation_index_covered_target_count": len(relation_targets) - len(uncovered_relations),
        "uncovered_entity_targets": uncovered_entities,
        "uncovered_relation_targets": uncovered_relations,
    }


def validate_gold_graph(graph: GraphIR, validator: OntologyValidator) -> GraphIR:
    validated = GraphIR.model_validate(graph)
    result = validator.validate(validated)
    if not result.is_valid:
        raise R3TrainingDataError(
            "Gold GraphIR is ontology-invalid: "
            + "; ".join(error.message for error in result.errors[:3])
        )
    return validated


def build_model_visible_messages(
    record: RobustTrainingRecord,
    *,
    ontology_context: OntologyContext | None = None,
    training_regime: str | None = None,
) -> list[StudentMessage]:
    """Render the existing R2 prompt contracts without benchmark metadata."""
    target = target_json(record.gold_graph)
    regime = training_regime or record.training_regime
    if regime == "robust_text_only_kd" or regime == "shared_r3_robust_mixture":
        messages = build_student_kd_text_only_messages(record.text)
    else:
        if ontology_context is None:
            raise R3TrainingDataError("ontology-aware rendering requires frozen ontology context")
        messages = build_student_kd_messages(record.text, ontology_context)
    messages.append(StudentMessage(role="assistant", content=target))
    leaked_fields = _find_explicit_audit_fields(messages)
    if leaked_fields:
        raise R3TrainingDataError(
            "model-visible prompt contains serialized audit metadata for "
            f"{record.sample_id!r}: {leaked_fields[:3]}"
        )
    return messages


def model_visible_payload(
    record: RobustTrainingRecord,
    *,
    ontology_context: OntologyContext | None = None,
    training_regime: str | None = None,
) -> dict[str, object]:
    """Return only what a Trainer is allowed to tokenize."""
    return {
        "messages": [
            message.model_dump(mode="json")
            for message in build_model_visible_messages(
                record, ontology_context=ontology_context, training_regime=training_regime
            )
        ]
    }


def assert_record_compatibility(record: RobustTrainingRecord) -> None:
    """Validate a record's GraphIR and target contract without any model loading."""
    target = target_json(record.gold_graph)
    if json.loads(target)["document_id"] is not None:
        raise R3TrainingDataError("R3 Gold target document_id must be null")
