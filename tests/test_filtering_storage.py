"""Typed, atomic R2-05 output tests."""

import json

from medtext2kg.distillation.filtering import DistillationQualityGate
from medtext2kg.distillation.filtering_models import (
    AcceptedRecord,
    FilteringStatistics,
    RejectedRecord,
)
from medtext2kg.distillation.filtering_storage import write_filtering_result
from medtext2kg.distillation.models import DistillationStatus
from tests.filtering_fakes import distillation_record, medical_graph


def test_accepted_rejected_and_statistics_outputs_are_valid_and_complete(tmp_path):
    records = [
        distillation_record(sample_id="accepted"),
        distillation_record(
            sample_id="rejected",
            teacher_graph=medical_graph(target_name="Cold", document_id="rejected"),
            gold_graph=medical_graph(
                patient_id="patient:2",
                target_id="disease:flu",
                document_id="rejected",
            ),
        ),
        distillation_record(status=DistillationStatus.PARSE_ERROR, sample_id="parse"),
    ]
    result = DistillationQualityGate().filter(records)
    accepted_path = tmp_path / "accepted.jsonl"
    rejected_path = tmp_path / "rejected.jsonl"
    statistics_path = tmp_path / "filtering_statistics.json"

    write_filtering_result(
        result,
        accepted_path=accepted_path,
        rejected_path=rejected_path,
        statistics_path=statistics_path,
    )

    accepted = [
        AcceptedRecord.model_validate_json(line)
        for line in accepted_path.read_text(encoding="utf-8").splitlines()
    ]
    rejected = [
        RejectedRecord.model_validate_json(line)
        for line in rejected_path.read_text(encoding="utf-8").splitlines()
    ]
    statistics = FilteringStatistics.model_validate_json(
        statistics_path.read_text(encoding="utf-8")
    )
    raw_statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
    assert {record.sample_id for record in accepted} == {"accepted"}
    assert {record.sample_id for record in rejected} == {"rejected", "parse"}
    assert statistics.total_records == 3
    assert raw_statistics["repair_success_rate"] is None
    assert raw_statistics["repair_prompt_version"] is None
    assert accepted_path.read_bytes().endswith(b"\n")
    assert rejected_path.read_bytes().endswith(b"\n")
    assert statistics_path.read_bytes().endswith(b"\n")
