"""R2-07 KD joining, retrieval isolation, manifests, seals, and analyzer tests."""

from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from medtext2kg.datasets.loader import write_dataset_jsonl
from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.filtering import DistillationQualityGate
from medtext2kg.distillation.semantic import SemanticEntity
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.config import load_ontology_retrieval_config
from medtext2kg.retrieval.document_builder import build_ontology_documents
from medtext2kg.retrieval.models import (
    OntologyContext,
    RetrievalMetadata,
    RetrievedOntologyItem,
)
from medtext2kg.student.io import file_sha256
from medtext2kg.student.kd_prompts import STUDENT_KD_PROMPT_VERSION
from medtext2kg.student.parser import parse_student_graph
from medtext2kg.training.kd_analysis import analyze_student_kd_token_lengths
from medtext2kg.training.kd_audit import audit_student_kd_records
from medtext2kg.training.kd_config import load_student_kd_config
from medtext2kg.training.kd_dataset import (
    StudentKDDatasetError,
    build_student_kd_records,
    prepare_student_kd_dataset,
    verify_prepared_kd_dataset,
)
from scripts.prepare_student_kd_dataset import parse_args
from tests.distillation_fakes import fake_ontology_context
from tests.filtering_fakes import distillation_record, medical_graph

FIXED_TIME = datetime(2026, 10, 7, tzinfo=timezone.utc)


class RecordingKDRetriever:
    def __init__(self, *, outcome=None, error: Exception | None = None):
        self.outcome = outcome or fake_ontology_context()
        self.error = error
        self.received_texts: list[str] = []
        self.config = load_ontology_retrieval_config()
        self._embedding_dimension = 8

    @property
    def embedding_dimension(self):
        return self._embedding_dimension

    def retrieve(self, text):
        self.received_texts.append(text)
        if self.error is not None:
            raise self.error
        return self.outcome


def sample(
    sample_id: str = "sample-1",
    text: str = "The patient reports cough.",
    split: str = "train",
    *,
    gold_name: str = "GOLD_ONLY_DISEASE_SENTINEL",
) -> DatasetSample:
    return DatasetSample(
        id=sample_id,
        source="fixture",
        text=text,
        split=split,
        source_metadata={
            "original_patient_id": "ORIGINAL_PATIENT_SENTINEL",
            "diagnosis_label": "DIAGNOSIS_LABEL_SENTINEL",
            "treatment_plan": "TREATMENT_PLAN_SENTINEL",
            "other": "SOURCE_METADATA_SENTINEL",
        },
        gold_graph=medical_graph(target_name=gold_name, document_id=sample_id),
    )


def accepted(
    sample_id: str = "sample-1",
    text: str = "The patient reports cough.",
    *,
    teacher_name: str = "TEACHER_ACCEPTED_DISEASE_SENTINEL",
):
    teacher = medical_graph(target_name=teacher_name, document_id=sample_id)
    original = (
        DistillationQualityGate()
        .filter(
            [
                distillation_record(
                    sample_id=sample_id,
                    text=text,
                    teacher_graph=teacher,
                    gold_graph=teacher,
                )
            ]
        )
        .accepted[0]
    )
    semantic = original.semantic_comparison.model_copy(
        update={"missing_entities": [SemanticEntity(type="Disease", name="SEMANTIC_DIFF_SENTINEL")]}
    )
    metadata = original.teacher_metadata.model_copy(
        update={"teacher_model": "TEACHER_METADATA_SENTINEL"}
    )
    return original.model_copy(
        update={
            "gold_graph": medical_graph(
                target_name="GOLD_ONLY_DISEASE_SENTINEL",
                document_id=sample_id,
            ),
            "semantic_comparison": semantic,
            "teacher_metadata": metadata,
        }
    )


def test_retrieval_receives_only_exact_medical_text_and_context_reaches_formatter():
    text = "The patient reports cough."
    retriever = RecordingKDRetriever()

    records, statistics = build_student_kd_records(
        [sample(text=text)],
        [accepted(text=text)],
        retriever=retriever,
    )

    assert retriever.received_texts == [text]
    assert text in records[0].messages[1].content
    assert "Patient -[HAS_SYMPTOM]-> Symptom" in records[0].messages[1].content
    assert statistics.joined_record_count == 1


def test_rendered_input_excludes_all_trace_gold_teacher_and_diff_sentinels():
    source = sample(sample_id="SAMPLE_ID_SENTINEL")
    teacher = accepted(sample_id=source.id, text=source.text)

    records, _statistics = build_student_kd_records(
        [source],
        [teacher],
        retriever=RecordingKDRetriever(),
    )
    rendered_input = "\n".join(message.content for message in records[0].messages[:2])

    assert source.text in rendered_input
    assert "Ontology schema context" in rendered_input
    for forbidden in (
        "SAMPLE_ID_SENTINEL",
        "ORIGINAL_PATIENT_SENTINEL",
        "DIAGNOSIS_LABEL_SENTINEL",
        "SOURCE_METADATA_SENTINEL",
        "TREATMENT_PLAN_SENTINEL",
        "GOLD_ONLY_DISEASE_SENTINEL",
        "TEACHER_METADATA_SENTINEL",
        "SEMANTIC_DIFF_SENTINEL",
        "TEACHER_ACCEPTED_DISEASE_SENTINEL",
    ):
        assert forbidden not in rendered_input


def test_assistant_target_uses_accepted_teacher_not_gold_and_nulls_document_id():
    source = sample()
    teacher = accepted(text=source.text)
    original_document_id = teacher.final_teacher_output.document_id

    records, _statistics = build_student_kd_records(
        [source],
        [teacher],
        retriever=RecordingKDRetriever(),
    )
    target_text = records[0].messages[2].content
    target = parse_student_graph(target_text)

    assert "TEACHER_ACCEPTED_DISEASE_SENTINEL" in target_text
    assert "GOLD_ONLY_DISEASE_SENTINEL" not in target_text
    assert target.document_id is None
    assert teacher.final_teacher_output.document_id == original_document_id


def test_train_order_is_stable_limit_is_accounted_and_missing_acceptance_is_counted():
    samples = [
        sample("sample-2", "Second text."),
        sample("sample-1", "First text."),
        sample("sample-3", "Third text."),
    ]
    accepted_records = [
        accepted("sample-1", "First text."),
        accepted("sample-2", "Second text."),
    ]

    records, statistics = build_student_kd_records(
        samples,
        accepted_records,
        retriever=RecordingKDRetriever(),
    )

    assert [record.sample_id for record in records] == ["sample-2", "sample-1"]
    assert statistics.source_train_count == 3
    assert statistics.accepted_record_count == 2
    assert statistics.joined_record_count == 2
    assert statistics.unmatched_train_count == 1
    assert statistics.output_record_count == 2


@pytest.mark.parametrize("split", ["validation", "test"])
def test_non_train_and_test_split_inputs_are_sealed(split):
    with pytest.raises(StudentKDDatasetError, match="train split only"):
        build_student_kd_records(
            [sample(split=split)],
            [accepted()],
            retriever=RecordingKDRetriever(),
        )


def test_duplicate_train_accepted_and_unknown_accepted_ids_fail_closed():
    source = sample()
    teacher = accepted()
    retriever = RecordingKDRetriever()

    with pytest.raises(StudentKDDatasetError, match="Duplicate IDs in train"):
        build_student_kd_records([source, source], [teacher], retriever=retriever)
    with pytest.raises(StudentKDDatasetError, match="Duplicate IDs in accepted"):
        build_student_kd_records([source], [teacher, teacher], retriever=retriever)
    with pytest.raises(StudentKDDatasetError, match="unknown train IDs"):
        build_student_kd_records(
            [source],
            [accepted("unknown", source.text)],
            retriever=retriever,
        )


def test_missing_and_malformed_teacher_target_fail_closed():
    source = sample()
    teacher = accepted()

    with pytest.raises(StudentKDDatasetError, match="lacks.*final_teacher_output"):
        build_student_kd_records(
            [source],
            [teacher.model_copy(update={"final_teacher_output": None})],
            retriever=RecordingKDRetriever(),
        )
    with pytest.raises(StudentKDDatasetError, match="malformed final_teacher_output"):
        build_student_kd_records(
            [source],
            [teacher.model_copy(update={"final_teacher_output": {"malformed": True}})],
            retriever=RecordingKDRetriever(),
        )


def test_retrieval_exception_fails_closed_without_partial_records():
    with pytest.raises(StudentKDDatasetError, match="Ontology retrieval failed"):
        build_student_kd_records(
            [sample()],
            [accepted()],
            retriever=RecordingKDRetriever(error=RuntimeError("retrieval sentinel")),
        )


def _write_index_fixture(directory: Path) -> None:
    directory.mkdir()
    for name in (
        "metadata.json",
        "entities.faiss",
        "entities.json",
        "relations.faiss",
        "relations.json",
    ):
        (directory / name).write_bytes(f"fixed {name}\n".encode())


def _write_preparation_fixture(tmp_path: Path):
    train = [sample("sample-2", "Second text."), sample("sample-1", "First text.")]
    accepted_records = [
        accepted("sample-1", "First text."),
        accepted("sample-2", "Second text."),
    ]
    train_path = tmp_path / "train.jsonl"
    accepted_path = tmp_path / "accepted.jsonl"
    write_dataset_jsonl(train, train_path)
    accepted_path.write_text(
        "".join(record.model_dump_json(exclude_none=False) + "\n" for record in accepted_records),
        encoding="utf-8",
    )
    frozen_path = tmp_path / "frozen.yaml"
    frozen_path.write_text(
        yaml.safe_dump(
            {
                "split": "train",
                "sample_count": 2,
                "accepted_count": 2,
                "files": {
                    "accepted_records": {
                        "path": str(accepted_path),
                        "sha256": file_sha256(accepted_path),
                    }
                },
                "freeze": {"status": "frozen", "do_not_overwrite": True},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    index_dir = tmp_path / "index"
    _write_index_fixture(index_dir)
    return train_path, accepted_path, frozen_path, index_dir


def test_preparation_writes_deterministic_dataset_and_typed_manifest_atomically(tmp_path):
    train_path, accepted_path, frozen_path, index_dir = _write_preparation_fixture(tmp_path)
    output_path = tmp_path / "student_kd_v1" / "train.jsonl"
    manifest_path = tmp_path / "student_kd_v1" / "manifest.json"
    retriever = RecordingKDRetriever()

    result = prepare_student_kd_dataset(
        train_path=train_path,
        accepted_path=accepted_path,
        frozen_manifest_path=frozen_path,
        retrieval_config_path="configs/ontology_retrieval.yaml",
        retrieval_index_dir=index_dir,
        output_path=output_path,
        manifest_output_path=manifest_path,
        retriever=retriever,
        timestamp=lambda: FIXED_TIME,
    )
    loaded, manifest = verify_prepared_kd_dataset(output_path, manifest_path)

    assert [record.sample_id for record in result.records] == ["sample-2", "sample-1"]
    assert [record.sample_id for record in loaded] == ["sample-2", "sample-1"]
    assert result.manifest == manifest
    assert manifest.dataset_version == "student_kd_v1"
    assert manifest.prompt_version == "student_kd_v1"
    assert manifest.source_split == "train"
    assert manifest.output_sha256 == file_sha256(output_path)
    assert manifest.statistics.output_record_count == 2
    assert manifest.model_dump_json().find("Second text") == -1
    assert retriever.received_texts == ["Second text.", "First text."]


def test_preparation_rejects_same_dataset_and_manifest_output(tmp_path):
    train_path, accepted_path, frozen_path, index_dir = _write_preparation_fixture(tmp_path)
    shared_output = tmp_path / "student_kd_v1" / "shared.json"

    with pytest.raises(StudentKDDatasetError, match="must be different files"):
        prepare_student_kd_dataset(
            train_path=train_path,
            accepted_path=accepted_path,
            frozen_manifest_path=frozen_path,
            retrieval_config_path="configs/ontology_retrieval.yaml",
            retrieval_index_dir=index_dir,
            output_path=shared_output,
            manifest_output_path=shared_output,
            retriever=RecordingKDRetriever(),
            timestamp=lambda: FIXED_TIME,
        )


class PrefixKDTokenizer:
    name_or_path = "fake-qwen-resolved"
    chat_template = "fake-chat-template"
    init_kwargs = {"_commit_hash": "fake-revision"}

    def __len__(self):
        return 42

    def apply_chat_template(self, messages, *, add_generation_prompt, **_kwargs):
        if len(messages) == 1 and not add_generation_prompt:
            return [1, 2]
        if len(messages) == 2 and not add_generation_prompt:
            return [1, 2, 3, 4, 5]
        if len(messages) == 2 and add_generation_prompt:
            return [1, 2, 3, 4, 5, 6]
        if len(messages) == 3 and not add_generation_prompt:
            return [1, 2, 3, 4, 5, 6, 7, 8]
        raise AssertionError("unexpected chat template call")


def test_kd_token_analyzer_measures_system_user_target_and_total_without_download():
    records, _statistics = build_student_kd_records(
        [sample()],
        [accepted()],
        retriever=RecordingKDRetriever(),
    )

    analysis = analyze_student_kd_token_lengths(
        records,
        PrefixKDTokenizer(),
        model_name="fake-qwen",
    )

    assert analysis.prompt_version == STUDENT_KD_PROMPT_VERSION
    assert analysis.system.maximum == 2
    assert analysis.user.maximum == 3
    assert analysis.generation_marker.maximum == 1
    assert analysis.prompt.maximum == 6
    assert analysis.assistant_target.maximum == 2
    assert analysis.full_sequence.maximum == 8
    assert analysis.full_sequence.exceeding[1152] == 0
    assert analysis.tokenizer.resolved_name_or_path == "fake-qwen-resolved"
    assert analysis.tokenizer.tokenizer_revision == "fake-revision"
    assert analysis.tokenizer.vocabulary_size == 42
    assert analysis.tokenizer.enable_thinking is False
    assert analysis.longest_sequences[0].sample_id == "sample-1"
    assert analysis.longest_sequences[0].prompt_token_count == 6
    assert analysis.longest_sequences[0].target_token_count == 2


def _actual_schema_context() -> OntologyContext:
    config = load_ontology_retrieval_config()
    documents = build_ontology_documents(load_ontology(), config)
    return OntologyContext(
        entities=[
            RetrievedOntologyItem.from_document(document, inclusion_reason="retrieved")
            for document in documents.entities
        ],
        relations=[
            RetrievedOntologyItem.from_document(document, inclusion_reason="retrieved")
            for document in documents.relations
        ],
        retrieval_metadata=RetrievalMetadata(
            model=config.embedding_model,
            entity_top_k=config.entity_top_k,
            relation_top_k=config.relation_top_k,
        ),
    )


def test_full_integrity_audit_proves_input_target_and_hidden_value_contracts():
    source = sample()
    teacher = accepted(text=source.text)
    records, _statistics = build_student_kd_records(
        [source],
        [teacher],
        retriever=RecordingKDRetriever(outcome=_actual_schema_context()),
    )

    audit = audit_student_kd_records(
        [source],
        [teacher],
        records,
        retrieval_config=load_ontology_retrieval_config(),
        ontology=load_ontology(),
    )

    assert audit.output_record_count == 1
    assert audit.unique_sample_id_count == 1
    assert audit.accepted_teacher_target_match_count == 1
    assert audit.ontology_valid_count == 1
    assert audit.input_contract_match_count == 1
    assert audit.leakage.compared_hidden_value_count > 0
    assert audit.leakage.unexpected_leak_count == 0
    assert audit.leakage.assistant_target_copied_to_user_count == 0
    assert audit.entity_candidates.minimum == 4
    assert audit.relation_candidates.minimum == 4


def test_kd_experiment_config_and_cli_defaults_are_explicit():
    config = load_student_kd_config("configs/experiments/student_kd_qwen3_1_7b_v1.yaml")
    args = parse_args(["--limit", "10"])

    assert config.experiment_id == "r2_07_qwen3_1_7b_ontology_kd_v1"
    assert config.prompt.version == "student_kd_v1"
    assert config.model.name_or_path == "Qwen/Qwen3-1.7B"
    assert config.training.max_seq_length == 1152
    assert config.training.save_steps == 10
    assert args.limit == 10
    assert not hasattr(args, "test")
