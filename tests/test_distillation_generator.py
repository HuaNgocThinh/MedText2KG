"""End-to-end unit coverage for the R2-04 generation pipeline."""

import json
from datetime import datetime, timezone

import pytest

from medtext2kg.datasets.models import DatasetSample
from medtext2kg.distillation.generator import DistillationDatasetGenerator
from medtext2kg.distillation.models import DistillationStatus, GenerationStatistics
from medtext2kg.distillation.storage import DistillationRecordStore
from medtext2kg.llm.base import TeacherProviderHTTPError, TeacherTimeoutError
from medtext2kg.llm.teacher import TeacherLLM
from medtext2kg.ontology.loader import load_ontology
from medtext2kg.retrieval.retriever import OntologyRetrievalError
from medtext2kg.schemas.entity import MedicalEntity
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.ontology_validator import OntologyValidator
from tests.distillation_fakes import (
    RecordingRetriever,
    SequencedProvider,
    completion,
    graph_json,
)

FIXED_TIME = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


class ManualClock:
    def __init__(self) -> None:
        self.current = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.advance(seconds)


def sample(sample_id: str = "sample-1", *, split: str | None = "train") -> DatasetSample:
    return DatasetSample(
        id=sample_id,
        source="fixture-source",
        text="The patient has an explicitly stated condition.",
        source_metadata={
            "diagnosis_label": "HIDDEN_DIAGNOSIS_LABEL",
            "private_column": "HIDDEN_SOURCE_VALUE",
        },
        gold_graph=GraphIR(
            document_id=sample_id,
            entities=[
                MedicalEntity(
                    id="gold_disease",
                    type="Disease",
                    canonical_name="HIDDEN_GOLD_ENTITY",
                )
            ],
            metadata={"hidden_answer": "HIDDEN_GOLD_METADATA"},
        ),
        split=split,
    )


def invalid_relation_json() -> str:
    payload = json.loads(graph_json())
    payload["entities"][0]["type"] = "Disease"
    payload["entities"][1]["type"] = "Drug"
    payload["relations"][0]["relation"] = "TREATS"
    return json.dumps(payload)


def build_generator(
    outcomes,
    *,
    retriever=None,
    validator=None,
    max_provider_retries=0,
    sleeps=None,
    sleep=None,
    clock=None,
    retry_backoff_seconds=0.25,
    request_interval_seconds=0.0,
    consecutive_429_threshold=10,
    max_provider_attempts=None,
    max_http_503_retries=1,
    http_503_retry_delay_seconds=10.0,
    http_503_jitter_seconds=1.0,
    jitter=None,
):
    provider = SequencedProvider(outcomes)
    teacher = TeacherLLM(provider, ontology=load_ontology(), temperature=0)
    retriever = retriever or RecordingRetriever()
    sleep_calls = sleeps if sleeps is not None else []
    generator_arguments = {
        "teacher": teacher,
        "retriever": retriever,
        "validator": validator,
        "max_provider_retries": max_provider_retries,
        "retry_backoff_seconds": retry_backoff_seconds,
        "request_interval_seconds": request_interval_seconds,
        "consecutive_429_threshold": consecutive_429_threshold,
        "max_provider_attempts": max_provider_attempts,
        "max_http_503_retries": max_http_503_retries,
        "http_503_retry_delay_seconds": http_503_retry_delay_seconds,
        "http_503_jitter_seconds": http_503_jitter_seconds,
        "sleep": sleep or sleep_calls.append,
        "timestamp": lambda: FIXED_TIME,
    }
    if jitter is not None:
        generator_arguments["jitter"] = jitter
    if clock is not None:
        generator_arguments["clock"] = clock
    generator = DistillationDatasetGenerator(
        **generator_arguments,
    )
    return generator, provider, retriever


def test_valid_generation_sends_only_text_and_context_and_preserves_gold_graph():
    generator, provider, retriever = build_generator([completion()])
    dataset_sample = sample()

    record = generator.generate_record(dataset_sample)

    assert record.status is DistillationStatus.VALID
    assert record.validation is not None and record.validation.is_valid
    assert record.teacher_output is not None
    assert record.teacher_output.document_id == dataset_sample.id
    assert record.gold_graph == dataset_sample.gold_graph
    assert retriever.received_texts == [dataset_sample.text]
    request = provider.requests[0]
    combined_prompt = request.system_prompt + request.user_prompt
    assert dataset_sample.text in request.user_prompt
    assert "fake-medical-embedder" in request.system_prompt
    assert "HIDDEN_DIAGNOSIS_LABEL" not in combined_prompt
    assert "HIDDEN_SOURCE_VALUE" not in combined_prompt
    assert "HIDDEN_GOLD_ENTITY" not in combined_prompt
    assert "HIDDEN_GOLD_METADATA" not in combined_prompt
    assert "fixture-source" not in combined_prompt
    assert dataset_sample.id not in combined_prompt
    assert request.temperature == 0
    assert request.response_schema == GraphIR.model_json_schema()
    assert request.response_schema_name == "graph_ir"
    assert "source_metadata" not in record.model_dump()


def test_diagnosis_metadata_reaches_teacher_only_when_the_same_fact_is_in_text():
    generator, provider, _ = build_generator([completion()])
    dataset_sample = sample().model_copy(
        update={
            "text": "The patient has been diagnosed with flu.",
            "source_metadata": {"diagnosis_label": "flu", "hidden_code": "DO_NOT_SEND"},
        }
    )

    generator.generate_record(dataset_sample)

    request = provider.requests[0]
    assert "flu" in request.user_prompt
    assert "diagnosis_label" not in request.user_prompt
    assert "hidden_code" not in request.user_prompt
    assert "DO_NOT_SEND" not in request.system_prompt + request.user_prompt


def test_record_stores_required_reproducibility_and_usage_metadata():
    generator, _, _ = build_generator([completion()])

    record = generator.generate_record(sample())

    metadata = record.teacher_metadata
    assert metadata.teacher_provider == "fake_teacher"
    assert metadata.teacher_model == "fake-teacher-model"
    assert metadata.prompt_version == "teacher_distillation_v2"
    assert metadata.ontology_version == "1.0.0"
    assert metadata.retrieval_embedding_model == "fake-medical-embedder"
    assert metadata.generation_timestamp == FIXED_TIME
    assert metadata.attempt_count == 1
    assert metadata.input_tokens == 100
    assert metadata.output_tokens == 40
    assert metadata.total_tokens == 140


def test_gold_difference_does_not_filter_an_ontology_valid_teacher_graph():
    generator, _, _ = build_generator([completion(graph_json(relation="TAKES"))])

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.VALID
    assert record.teacher_output != record.gold_graph


def test_ontology_invalid_graph_is_preserved_without_semantic_repair():
    generator, provider, _ = build_generator(
        [completion(invalid_relation_json())],
        max_provider_retries=3,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.ONTOLOGY_INVALID
    assert record.teacher_output is not None
    assert record.validation is not None and not record.validation.is_valid
    assert {error.code for error in record.validation.errors} >= {
        "INVALID_RELATION_DOMAIN",
        "INVALID_RELATION_RANGE",
    }
    assert record.raw_teacher_response == invalid_relation_json()
    assert len(provider.requests) == 1


@pytest.mark.parametrize("malformed", ["not-json", '{"entities": "wrong"}'])
def test_malformed_or_non_graph_response_produces_parse_error(malformed):
    generator, provider, _ = build_generator([completion(malformed)])

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.PARSE_ERROR
    assert record.teacher_output is None
    assert record.validation is None
    assert record.raw_teacher_response == malformed
    assert len(provider.requests) == 1


def test_teacher_must_leave_document_id_null():
    generator, _, _ = build_generator([completion(graph_json(document_id="invented-id"))])

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.PARSE_ERROR
    assert "document_id" in record.error.message


def test_real_gemini_alias_output_is_parse_error_and_is_not_normalized():
    payload = json.loads(graph_json())
    payload["entities"][1]["text"] = "explicit fact"
    payload["relations"][0] = {
        "type": "HAS_DISEASE",
        "source_id": "source_1",
        "target_id": "target_1",
    }
    generator, _, _ = build_generator([completion(json.dumps(payload))])

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.PARSE_ERROR
    assert record.teacher_output is None
    assert "$.entities[1].text" in record.error.message
    assert "$.relations[0].relation" in record.error.message
    assert "$.relations[0].source_id" in record.error.message


def test_provider_failure_is_preserved_after_bounded_retries():
    sleeps = []
    generator, provider, _ = build_generator(
        [TeacherTimeoutError("timeout") for _ in range(3)],
        max_provider_retries=2,
        sleeps=sleeps,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.PROVIDER_ERROR
    assert record.teacher_metadata.attempt_count == 3
    assert record.raw_teacher_response is None
    assert len(provider.requests) == 3
    assert sleeps == [0.25, 0.5]


def test_request_pacing_enforces_minimum_provider_start_interval(tmp_path):
    clock = ManualClock()
    generator, provider, _ = build_generator(
        [completion(), completion()],
        sleep=clock.sleep,
        clock=clock,
        request_interval_seconds=6.0,
    )
    request_start_times = []
    provider_complete = provider.complete

    def complete_in_three_seconds(request):
        request_start_times.append(clock())
        try:
            return provider_complete(request)
        finally:
            clock.advance(3.0)

    provider.complete = complete_in_three_seconds
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")

    generator.generate(
        [sample("sample-1"), sample("sample-2")],
        store=store,
    )

    assert request_start_times == [0.0, 6.0]
    assert clock.sleeps == [3.0]


def test_http_429_retry_after_is_honored_for_the_same_sample():
    clock = ManualClock()
    generator, provider, _ = build_generator(
        [TeacherProviderHTTPError(429, retry_after_seconds=7.0), completion()],
        max_provider_retries=1,
        sleep=clock.sleep,
        clock=clock,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.VALID
    assert record.teacher_metadata.attempt_count == 2
    assert len(provider.requests) == 2
    assert clock.sleeps == [7.0]


def test_http_429_without_retry_after_uses_bounded_exponential_backoff():
    clock = ManualClock()
    generator, provider, _ = build_generator(
        [
            TeacherProviderHTTPError(429),
            TeacherProviderHTTPError(429),
            completion(),
        ],
        max_provider_retries=2,
        retry_backoff_seconds=40.0,
        sleep=clock.sleep,
        clock=clock,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.VALID
    assert len(provider.requests) == 3
    assert clock.sleeps == [40.0, 60.0]


def test_final_http_429_preserves_safe_retry_diagnostics():
    clock = ManualClock()
    generator, _, _ = build_generator(
        [
            TeacherProviderHTTPError(429, retry_after_seconds=2.0),
            TeacherProviderHTTPError(
                429,
                request_id="request-final",
                retry_after_seconds=8.0,
                response_error={
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": "quota exhausted",
                },
            ),
        ],
        max_provider_retries=1,
        sleep=clock.sleep,
        clock=clock,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.PROVIDER_ERROR
    assert record.error is not None
    assert record.error.details == {
        "status_code": 429,
        "request_id": "request-final",
        "retry_after_seconds": 8.0,
        "response_error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "quota exhausted",
        },
        "retry_delays_seconds": [2.0],
        "retry_delay_sources": ["retry_after"],
    }


def test_transient_provider_failure_can_recover_without_semantic_repair():
    generator, provider, _ = build_generator(
        [TeacherTimeoutError("timeout"), completion()],
        max_provider_retries=2,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.VALID
    assert record.teacher_metadata.attempt_count == 2
    assert len(provider.requests) == 2


def test_non_retryable_provider_http_error_is_not_retried():
    generator, provider, _ = build_generator(
        [TeacherProviderHTTPError(401)],
        max_provider_retries=3,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.PROVIDER_ERROR
    assert record.error.details == {"status_code": 401}
    assert len(provider.requests) == 1


def test_http_503_retries_once_with_long_jittered_delay_then_remains_provider_error():
    sleeps = []
    generator, provider, _ = build_generator(
        [TeacherProviderHTTPError(503) for _ in range(3)],
        max_provider_retries=2,
        sleeps=sleeps,
        jitter=lambda: 0.5,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.PROVIDER_ERROR
    assert record.error.details == {
        "status_code": 503,
        "retry_delays_seconds": [10.5],
        "retry_delay_sources": ["http_503_backoff"],
    }
    assert record.teacher_metadata.attempt_count == 2
    assert len(provider.requests) == 2
    assert sleeps == [10.5]


def test_http_503_gets_one_retry_after_a_different_transient_failure():
    sleeps = []
    generator, provider, _ = build_generator(
        [
            TeacherProviderHTTPError(429),
            TeacherProviderHTTPError(503),
            completion(),
        ],
        max_provider_retries=2,
        sleeps=sleeps,
        jitter=lambda: 0.0,
    )

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.VALID
    assert record.teacher_metadata.attempt_count == 3
    assert len(provider.requests) == 3
    assert sleeps == [0.25, 10.0]


def test_final_http_503_is_checkpointed_and_generation_continues(tmp_path):
    generator, provider, _ = build_generator(
        [
            TeacherProviderHTTPError(503),
            TeacherProviderHTTPError(503),
            completion(),
        ],
        max_provider_retries=2,
        consecutive_429_threshold=1,
        jitter=lambda: 0.0,
    )
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")

    statistics = generator.generate(
        [sample("sample-1"), sample("sample-2")],
        store=store,
    )

    assert len(provider.requests) == 3
    assert store.get("sample-1").status is DistillationStatus.PROVIDER_ERROR
    assert store.get("sample-2").status is DistillationStatus.VALID
    assert statistics.stopped_early is False
    assert statistics.stop_reason is None
    assert statistics.provider_attempt_count == 3
    assert statistics.retry_attempt_count == 1
    assert statistics.http_status_counts == {503: 2}


def test_retrieval_failure_is_preserved_without_calling_teacher():
    retriever = RecordingRetriever(OntologyRetrievalError("index unavailable"))
    generator, provider, _ = build_generator([completion()], retriever=retriever)

    record = generator.generate_record(sample())

    assert record.status is DistillationStatus.RETRIEVAL_ERROR
    assert record.ontology_context is None
    assert record.teacher_metadata.attempt_count == 0
    assert provider.requests == []


def test_existing_ontology_validator_is_invoked():
    class RecordingValidator(OntologyValidator):
        def __init__(self):
            super().__init__(load_ontology())
            self.graphs = []

        def validate(self, graph):
            self.graphs.append(graph)
            return super().validate(graph)

    validator = RecordingValidator()
    generator, _, _ = build_generator([completion()], validator=validator)

    record = generator.generate_record(sample())

    assert validator.graphs == [record.teacher_output]


def test_only_train_samples_are_accepted():
    generator, provider, _ = build_generator([completion()])

    with pytest.raises(ValueError, match="only train"):
        generator.generate_record(sample(split="validation"))

    assert provider.requests == []


def test_limit_and_incremental_statistics(tmp_path):
    generator, provider, _ = build_generator([completion(), completion(), completion()])
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")
    samples = [sample(f"sample-{index}") for index in range(3)]

    statistics = generator.generate(samples, store=store, limit=2)

    assert isinstance(statistics, GenerationStatistics)
    assert statistics.total_input_samples == 2
    assert statistics.processed_samples == 2
    assert statistics.valid_count == 2
    assert statistics.total_input_tokens == 200
    assert statistics.total_output_tokens == 80
    assert statistics.total_tokens == 280
    assert len(store.records()) == 2
    assert len(provider.requests) == 2
    saved = GenerationStatistics.model_validate_json(
        (tmp_path / "generation_statistics.json").read_text(encoding="utf-8")
    )
    assert saved == statistics


def test_resume_uses_sample_id_and_does_not_create_duplicates(tmp_path):
    generator, provider, _ = build_generator([completion(), completion()])
    path = tmp_path / "teacher_records.jsonl"
    store = DistillationRecordStore(path)
    samples = [sample("sample-1"), sample("sample-2")]

    generator.generate(samples, store=store, limit=1)
    generator.generate(samples, store=store, limit=2, resume=True)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert {json.loads(line)["sample_id"] for line in lines} == {"sample-1", "sample-2"}
    assert len(provider.requests) == 2


def test_consecutive_429_circuit_breaker_checkpoints_and_resume_is_safe(tmp_path):
    samples = [sample(f"sample-{index}") for index in range(3)]
    path = tmp_path / "teacher_records.jsonl"
    statistics_path = tmp_path / "generation_statistics.json"
    store = DistillationRecordStore(path)
    limited, provider, _ = build_generator(
        [TeacherProviderHTTPError(429), TeacherProviderHTTPError(429)],
        consecutive_429_threshold=2,
    )

    statistics = limited.generate(
        samples,
        store=store,
        statistics_path=str(statistics_path),
    )

    assert len(provider.requests) == 2
    assert statistics.processed_samples == 2
    assert statistics.stopped_early is True
    assert statistics.stop_reason == "consecutive_http_429_limit"
    assert statistics.consecutive_429_failures == 2
    assert statistics.provider_attempt_count == 2
    assert statistics.retry_attempt_count == 0
    assert statistics.http_status_counts == {429: 2}
    assert [record.sample_id for record in DistillationRecordStore(path).records()] == [
        "sample-0",
        "sample-1",
    ]
    assert (
        GenerationStatistics.model_validate_json(statistics_path.read_text(encoding="utf-8"))
        == statistics
    )

    resumed, resumed_provider, _ = build_generator([completion()])
    resumed_statistics = resumed.generate(
        samples,
        store=store,
        statistics_path=str(statistics_path),
        resume=True,
    )

    assert len(resumed_provider.requests) == 1
    assert resumed_statistics.processed_samples == 3
    assert resumed_statistics.stopped_early is False
    assert resumed_statistics.provider_attempt_count == 1
    assert {record.sample_id for record in DistillationRecordStore(path).records()} == {
        "sample-0",
        "sample-1",
        "sample-2",
    }


def test_provider_attempt_budget_checkpoints_and_resume_is_safe(tmp_path):
    samples = [sample(f"sample-{index}") for index in range(3)]
    path = tmp_path / "teacher_records.jsonl"
    statistics_path = tmp_path / "generation_statistics.json"
    store = DistillationRecordStore(path)
    budgeted, provider, _ = build_generator(
        [
            TeacherProviderHTTPError(503),
            TeacherProviderHTTPError(503),
            completion(),
        ],
        max_provider_retries=2,
        max_provider_attempts=3,
        jitter=lambda: 0.0,
    )

    statistics = budgeted.generate(
        samples,
        store=store,
        statistics_path=str(statistics_path),
    )

    assert len(provider.requests) == 3
    assert statistics.processed_samples == 2
    assert statistics.provider_attempt_count == 3
    assert statistics.retry_attempt_count == 1
    assert statistics.http_status_counts == {503: 2}
    assert statistics.stopped_early is True
    assert statistics.stop_reason == "provider_attempt_budget"
    assert {record.sample_id for record in DistillationRecordStore(path).records()} == {
        "sample-0",
        "sample-1",
    }
    assert (
        GenerationStatistics.model_validate_json(statistics_path.read_text(encoding="utf-8"))
        == statistics
    )

    resumed, resumed_provider, _ = build_generator([completion()])
    resumed_statistics = resumed.generate(samples, store=store, resume=True)

    assert len(resumed_provider.requests) == 1
    assert resumed_statistics.processed_samples == 3
    assert resumed_statistics.provider_attempt_count == 1
    assert resumed_statistics.stop_reason is None


def test_interrupted_generation_can_resume_from_the_last_atomic_checkpoint(tmp_path):
    samples = [sample("sample-1"), sample("sample-2")]
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")
    interrupted, _, _ = build_generator([completion(), KeyboardInterrupt()])

    with pytest.raises(KeyboardInterrupt):
        interrupted.generate(samples, store=store)

    assert [record.sample_id for record in store.records()] == ["sample-1"]
    resumed, provider, _ = build_generator([completion()])
    resumed.generate(samples, store=store, resume=True)
    assert {record.sample_id for record in store.records()} == {"sample-1", "sample-2"}
    assert len(provider.requests) == 1


def test_retry_failed_replaces_provider_error_without_duplicate_record(tmp_path):
    path = tmp_path / "teacher_records.jsonl"
    store = DistillationRecordStore(path)
    failed, _, _ = build_generator([TeacherTimeoutError("timeout")])
    failed.generate([sample()], store=store)
    assert store.get("sample-1").status is DistillationStatus.PROVIDER_ERROR

    retried, provider, _ = build_generator([completion()])
    retried.generate([sample()], store=store, resume=True, retry_failed=True)

    record = store.get("sample-1")
    assert record.status is DistillationStatus.VALID
    assert record.teacher_metadata.attempt_count == 2
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1
    assert len(provider.requests) == 1


def test_retry_failed_never_regenerates_or_replaces_valid_records(tmp_path):
    path = tmp_path / "teacher_records.jsonl"
    store = DistillationRecordStore(path)
    initial, _, _ = build_generator(
        [completion(), TeacherProviderHTTPError(429)],
    )
    samples = [sample("valid-sample"), sample("failed-sample")]
    initial.generate(samples, store=store)
    valid_before = store.get("valid-sample")

    retried, provider, _ = build_generator([completion()])
    retried.generate(samples, store=store, resume=True, retry_failed=True)

    assert len(provider.requests) == 1
    assert store.get("valid-sample") == valid_before
    assert store.get("failed-sample").status is DistillationStatus.VALID


def test_retry_failed_does_not_retry_ontology_invalid_record(tmp_path):
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")
    first, _, _ = build_generator([completion(invalid_relation_json())])
    first.generate([sample()], store=store)

    resumed, provider, _ = build_generator([completion()])
    resumed.generate([sample()], store=store, resume=True, retry_failed=True)

    assert store.get("sample-1").status is DistillationStatus.ONTOLOGY_INVALID
    assert provider.requests == []


def test_retry_failed_does_not_retry_parse_error_record(tmp_path):
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")
    first, _, _ = build_generator([completion("not-json")])
    first.generate([sample()], store=store)

    resumed, provider, _ = build_generator([completion()])
    resumed.generate([sample()], store=store, resume=True, retry_failed=True)

    assert store.get("sample-1").status is DistillationStatus.PARSE_ERROR
    assert provider.requests == []


def test_statistics_count_every_preserved_outcome(tmp_path):
    samples = [sample(f"sample-{index}") for index in range(4)]
    generator, _, _ = build_generator(
        [
            completion(),
            completion(invalid_relation_json()),
            completion("not-json"),
            TeacherTimeoutError("timeout"),
        ]
    )
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")

    statistics = generator.generate(samples, store=store)

    assert statistics.processed_samples == 4
    assert statistics.valid_count == 1
    assert statistics.ontology_invalid_count == 1
    assert statistics.parse_error_count == 1
    assert statistics.provider_error_count == 1
    assert statistics.valid_rate == 0.25


def test_generate_rejects_duplicate_sample_ids_before_any_teacher_call(tmp_path):
    generator, provider, _ = build_generator([completion()])
    store = DistillationRecordStore(tmp_path / "teacher_records.jsonl")

    with pytest.raises(ValueError, match="duplicate sample_id"):
        generator.generate([sample(), sample()], store=store)

    assert provider.requests == []
