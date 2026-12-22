"""Unit tests for ClinicalDeidentifier HIPAA Safe Harbor PHI masking in English (R4-04)."""

import pytest

from medtext2kg.safety.deid import ClinicalDeidentifier


@pytest.fixture
def deid() -> ClinicalDeidentifier:
    return ClinicalDeidentifier()


def test_empty_and_whitespace_text(deid: ClinicalDeidentifier):
    text, stats = deid.sanitize("")
    assert text == ""
    assert stats["total_masked"] == 0

    text, stats = deid.sanitize("   \n\t  ")
    assert stats["total_masked"] == 0


def test_mask_patient_ids_and_mrn(deid: ClinicalDeidentifier):
    text = (
        "Patient ID: 98765 admitted yesterday. MRN: #45612 was retrieved. "
        "Patient 42 was seen by triage."
    )
    sanitized, stats = deid.sanitize(text)
    assert "[PATIENT_ID]" in sanitized
    assert "98765" not in sanitized
    assert "45612" not in sanitized
    assert stats["patient_id"] >= 3


def test_mask_us_phone_numbers(deid: ClinicalDeidentifier):
    text = (
        "Emergency contact phone: (555) 019-2834, secondary cell: +1-555-555-5555. "
        "Office fax: 123-456-7890."
    )
    sanitized, stats = deid.sanitize(text)
    assert "[PHONE]" in sanitized
    assert "019-2834" not in sanitized
    assert "555-5555" not in sanitized
    assert "123-456-7890" not in sanitized
    assert stats["phone"] >= 3


def test_mask_ssn(deid: ClinicalDeidentifier):
    text = "Patient SSN: 123-45-6789 verified on intake. Guardian SSN is 987-65-4321."
    sanitized, stats = deid.sanitize(text)
    assert "[SSN]" in sanitized
    assert "123-45-6789" not in sanitized
    assert "987-65-4321" not in sanitized
    assert stats["ssn"] >= 2


def test_mask_dates_of_birth_and_events(deid: ClinicalDeidentifier):
    text = (
        "DOB: 04/12/1980. Initial episode occurred on 1995-08-20. "
        "Surgery scheduled for November 3, 2026, or 12th of April 1980."
    )
    sanitized, stats = deid.sanitize(text)
    assert "[DATE]" in sanitized
    assert "04/12/1980" not in sanitized
    assert "1995-08-20" not in sanitized
    assert "November 3, 2026" not in sanitized
    assert stats["date"] >= 4


def test_mask_patient_and_physician_names(deid: ClinicalDeidentifier):
    text = (
        "Dr. Gregory House examined Mr. Johnathan Smith. "
        "Patient Name: Alice Walker was referred by Doctor Robert Davis. "
        "Patient William Clark was discharged."
    )
    sanitized, stats = deid.sanitize(text)
    assert "[PHYSICIAN_NAME]" in sanitized
    assert "[PATIENT_NAME]" in sanitized
    assert "Gregory House" not in sanitized
    assert "Johnathan Smith" not in sanitized
    assert "Alice Walker" not in sanitized
    assert "Robert Davis" not in sanitized
    assert "William Clark" not in sanitized
    assert stats["physician_name"] >= 2
    assert stats["patient_name"] >= 3


def test_mask_addresses_and_zip_codes(deid: ClinicalDeidentifier):
    text = (
        "Address: 742 Evergreen Terrace, Springfield, OR 97477. "
        "Secondary residence at 123 Main Street, Boston. ZIP: 90210."
    )
    sanitized, stats = deid.sanitize(text)
    assert "[ADDRESS]" in sanitized
    assert "[ZIP]" in sanitized
    assert "742 Evergreen Terrace" not in sanitized
    assert "123 Main Street" not in sanitized
    assert "90210" not in sanitized
    assert stats["address"] >= 2
    assert stats["zip"] >= 1


def test_preserve_clinical_terms_case_sensitivity(deid: ClinicalDeidentifier):
    text = (
        "The patient presents with severe cold, persistent cough, high fever, "
        "and fatigue. Diagnosed with acute bronchitis and shortness of breath."
    )
    sanitized, stats = deid.sanitize(text)
    # Clinical terms must NOT be masked
    assert "patient" in sanitized
    assert "cold" in sanitized
    assert "cough" in sanitized
    assert "fever" in sanitized
    assert "fatigue" in sanitized
    assert "bronchitis" in sanitized
    assert "shortness of breath" in sanitized


def test_comprehensive_hipaa_clinical_record(deid: ClinicalDeidentifier):
    text = (
        "Patient Johnathan Doe, DOB: 04/12/1980. "
        "Address: 742 Evergreen Terrace, Springfield, OR 97477. "
        "Phone: (555) 019-2834. SSN: 123-45-6789. MRN: #45612. "
        "Examined by Dr. Alice Smith for bronchitis and shortness of breath."
    )
    sanitized, stats = deid.sanitize(text)

    # All PHI identifiers masked
    assert "[PATIENT_NAME]" in sanitized
    assert "[DATE]" in sanitized
    assert "[ADDRESS]" in sanitized
    assert "[PHONE]" in sanitized
    assert "[SSN]" in sanitized
    assert "[PATIENT_ID]" in sanitized
    assert "[PHYSICIAN_NAME]" in sanitized

    # No PHI leak
    secrets = [
        "Johnathan Doe",
        "04/12/1980",
        "742 Evergreen Terrace",
        "(555) 019-2834",
        "123-45-6789",
        "45612",
        "Alice Smith",
    ]
    for secret in secrets:
        assert secret not in sanitized

    # Clinical condition preserved
    assert "bronchitis" in sanitized
    assert "shortness of breath" in sanitized
    assert stats["total_masked"] >= 7
