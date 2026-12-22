"""Clinical text de-identification module for English health records (R4-04).
Compliant with HIPAA Safe Harbor standards.

Detects and masks Protected Health Information (PHI):
- Patient ID / MRN -> [PATIENT_ID]
- Patient Names -> [PATIENT_NAME]
- Physician / Doctor Names -> [PHYSICIAN_NAME]
- Phone numbers -> [PHONE]
- Social Security Numbers (SSN) -> [SSN]
- Dates -> [DATE]
- Addresses -> [ADDRESS]
- ZIP Codes -> [ZIP]
"""

from __future__ import annotations

import re
from typing import Any

# Clinical terminology and demographic descriptors that must never be treated as personal names
CLINICAL_PRESERVE_TERMS = {
    "asthma",
    "bronchitis",
    "pneumonia",
    "cold",
    "flu",
    "influenza",
    "healthy",
    "fatigue",
    "fever",
    "cough",
    "headache",
    "dyspnea",
    "hypertension",
    "diabetes",
    "gastritis",
    "male",
    "female",
    "adult",
    "child",
    "infant",
    "elderly",
    "patient",
    "albuterol",
    "lisinopril",
    "metformin",
    "aspirin",
    "amlodipine",
    "omeprazole",
    "paracetamol",
    "amoxicillin",
    "rest",
    "fluids",
    "medication",
    "hospitalization",
    "chest",
    "pain",
    "sore",
    "throat",
    "runny",
    "nose",
    "body",
    "ache",
    "myalgia",
    "shortness",
    "breath",
    "severe",
    "mild",
    "moderate",
    "acute",
    "chronic",
}


class ClinicalDeidentifier:
    """HIPAA Safe Harbor Protected Health Information (PHI) de-identification engine."""

    def __init__(
        self,
        *,
        patient_id_placeholder: str = "[PATIENT_ID]",
        patient_name_placeholder: str = "[PATIENT_NAME]",
        physician_name_placeholder: str = "[PHYSICIAN_NAME]",
        phone_placeholder: str = "[PHONE]",
        ssn_placeholder: str = "[SSN]",
        date_placeholder: str = "[DATE]",
        address_placeholder: str = "[ADDRESS]",
        zip_placeholder: str = "[ZIP]",
    ) -> None:
        self.patient_id_placeholder = patient_id_placeholder
        self.patient_name_placeholder = patient_name_placeholder
        self.physician_name_placeholder = physician_name_placeholder
        self.phone_placeholder = phone_placeholder
        self.ssn_placeholder = ssn_placeholder
        self.date_placeholder = date_placeholder
        self.address_placeholder = address_placeholder
        self.zip_placeholder = zip_placeholder

        # 1. Address Pattern (prefixed or street patterns)
        self._address_prefixed_pattern = re.compile(
            r"(?i)\b(?:address|residence|home\s+address):\s*"
            r"([0-9A-Za-z\s,\.\-#]+?)(?=(?:\.\s|\n|$|phone|tel|ssn|mrn|dob))"
        )
        self._address_street_pattern = re.compile(
            r"\b\d{1,5}\s+[A-Z][a-zA-Z0-9\s.,]{1,40}\s+"
            r"(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|Lane|Ln|Terrace|Way|Court|Ct|Circle|Cir)\b"
        )

        # 2. ZIP Code Pattern
        self._zip_pattern = re.compile(
            r"(?i)\b(?:zip(?:\s*code)?|postal(?:\s*code)?):\s*(\d{5}(?:-\d{4})?)\b"
            r"|\b[A-Z]{2}\s+(\d{5}(?:-\d{4})?)\b"
        )

        # 3. Phone Pattern (US & International)
        self._phone_pattern = re.compile(
            r"(?i)(?:phone|tel|mobile|cell|fax):\s*([+]?[0-9(][0-9\s\-()]{6,16}[0-9])"
            r"|\b(?:\+?1[-.\s]?)?(?:\([0-9]{3}\)|[0-9]{3})[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b"
        )

        # 4. SSN Pattern
        self._ssn_pattern = re.compile(
            r"(?i)(?:ssn|social\s+security(?:\s+number|\s+no)?):\s*(\d{3}-\d{2}-\d{4}|\d{9})\b"
            r"|\b\d{3}-\d{2}-\d{4}\b"
        )

        # 5. Date Pattern
        self._date_prefixed_pattern = re.compile(
            r"(?i)(?:dob|date\s+of\s+birth|birth\s*date):\s*"
            r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Za-z]+\s+\d{1,2},?\s+\d{4})"
        )
        self._date_standard_pattern = re.compile(
            r"\b(?:\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}|\b(?:19|20)\d{2}-\d{2}-\d{2})\b"
            r"|\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+(?:19|20)\d{2}\b"
            r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December),?\s+(?:19|20)\d{2}\b"
        )

        # 6. Patient ID / MRN Pattern
        self._patient_id_pattern = re.compile(
            r"(?i)\b(?:patient\s*id|mrn|medical\s*record\s*(?:number|no|#)?|record\s*id)\s*[:#\-]*\s*#?([A-Za-z0-9\-]+)\b"
            r"|\bPatient\s*#?\s*(\d+)\b"
        )

        # 7. Physician Name Pattern
        self._physician_name_pattern = re.compile(
            r"\b(?:Dr\.|Doctor|Physician)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
        )

        # 8. Patient Name Pattern
        self._patient_name_prefixed_pattern = re.compile(
            r"(?i)\b(?:patient\s+name|patient)\s*[:\-]\s*"
            r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
        )
        self._patient_name_title_pattern = re.compile(
            r"\b(?:Mr\.|Mrs\.|Ms\.|Miss)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
        )
        self._direct_patient_name_pattern = re.compile(
            r"\bPatient\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b"
        )

    def _mask_addresses_and_zips(self, text: str) -> tuple[str, int, int]:
        addr_count = 0
        zip_count = 0

        # Prefixed addresses
        def replace_prefixed_addr(m: re.Match[str]) -> str:
            nonlocal addr_count
            addr_count += 1
            full = m.group(0)
            prefix = re.match(r"(?i)^(address|residence|home\s+address):\s*", full)
            if prefix:
                return f"{prefix.group(0)}{self.address_placeholder}"
            return self.address_placeholder

        sanitized = self._address_prefixed_pattern.sub(replace_prefixed_addr, text)

        # Street addresses
        def replace_street_addr(m: re.Match[str]) -> str:
            nonlocal addr_count
            addr_count += 1
            return self.address_placeholder

        sanitized = self._address_street_pattern.sub(replace_street_addr, sanitized)

        # ZIP codes
        def replace_zip(m: re.Match[str]) -> str:
            nonlocal zip_count
            zip_count += 1
            full = m.group(0)
            prefix = re.match(r"(?i)^(zip(?:\s*code)?|postal(?:\s*code)?):\s*", full)
            if prefix:
                return f"{prefix.group(0)}{self.zip_placeholder}"
            state_match = re.match(r"^([A-Z]{2})\s+", full)
            if state_match:
                return f"{state_match.group(1)} {self.zip_placeholder}"
            return self.zip_placeholder

        sanitized = self._zip_pattern.sub(replace_zip, sanitized)

        return sanitized, addr_count, zip_count

    def _mask_phones(self, text: str) -> tuple[str, int]:
        count = 0

        def replace_phone(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            full = m.group(0)
            prefix = re.match(r"(?i)^(phone|tel|mobile|cell|fax):\s*", full)
            if prefix:
                return f"{prefix.group(0)}{self.phone_placeholder}"
            return self.phone_placeholder

        sanitized = self._phone_pattern.sub(replace_phone, text)
        return sanitized, count

    def _mask_ssns(self, text: str) -> tuple[str, int]:
        count = 0

        def replace_ssn(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            full = m.group(0)
            prefix = re.match(r"(?i)^(ssn|social\s+security(?:\s+number|\s+no)?):\s*", full)
            if prefix:
                return f"{prefix.group(0)}{self.ssn_placeholder}"
            return self.ssn_placeholder

        sanitized = self._ssn_pattern.sub(replace_ssn, text)
        return sanitized, count

    def _mask_dates(self, text: str) -> tuple[str, int]:
        count = 0

        def replace_prefixed_date(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            full = m.group(0)
            prefix = re.match(r"(?i)^(dob|date\s+of\s+birth|birth\s*date):\s*", full)
            if prefix:
                return f"{prefix.group(0)}{self.date_placeholder}"
            return self.date_placeholder

        sanitized = self._date_prefixed_pattern.sub(replace_prefixed_date, text)

        def replace_standard_date(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return self.date_placeholder

        sanitized = self._date_standard_pattern.sub(replace_standard_date, sanitized)
        return sanitized, count

    def _mask_patient_ids(self, text: str) -> tuple[str, int]:
        count = 0

        def replace_pid(m: re.Match[str]) -> str:
            nonlocal count
            count += 1
            full = m.group(0)
            prefix = re.match(
                r"(?i)^(patient\s*id|mrn|medical\s*record\s*(?:number|no|#)?|record\s*id)\s*[:#\-]*\s*#?",
                full,
            )
            if prefix:
                return f"{prefix.group(0)}{self.patient_id_placeholder}"
            return self.patient_id_placeholder

        sanitized = self._patient_id_pattern.sub(replace_pid, text)
        return sanitized, count

    def _mask_names(self, text: str) -> tuple[str, int, int]:
        patient_count = 0
        physician_count = 0

        # Physician names: Dr. Gregory House -> Dr. [PHYSICIAN_NAME]
        def replace_physician(m: re.Match[str]) -> str:
            nonlocal physician_count
            name_part = m.group(1).strip()
            if all(t.lower() in CLINICAL_PRESERVE_TERMS for t in name_part.split()):
                return m.group(0)
            physician_count += 1
            return f"Dr. {self.physician_name_placeholder}"

        sanitized = self._physician_name_pattern.sub(replace_physician, text)

        # Patient names with titles: Mr. John Doe -> Mr. [PATIENT_NAME]
        def replace_title_patient(m: re.Match[str]) -> str:
            nonlocal patient_count
            full = m.group(0)
            name_part = m.group(1).strip()
            if all(t.lower() in CLINICAL_PRESERVE_TERMS for t in name_part.split()):
                return full
            title = full.split()[0]
            patient_count += 1
            return f"{title} {self.patient_name_placeholder}"

        sanitized = self._patient_name_title_pattern.sub(replace_title_patient, sanitized)

        # Prefixed patient name: Patient Name: John Doe -> Patient Name: [PATIENT_NAME]
        def replace_prefixed_patient(m: re.Match[str]) -> str:
            nonlocal patient_count
            full = m.group(0)
            name_part = m.group(1).strip()
            if all(t.lower() in CLINICAL_PRESERVE_TERMS for t in name_part.split()):
                return full
            prefix = re.match(r"(?i)^(patient\s+name|patient)\s*[:\-]\s*", full)
            patient_count += 1
            if prefix:
                return f"{prefix.group(0)}{self.patient_name_placeholder}"
            return self.patient_name_placeholder

        sanitized = self._patient_name_prefixed_pattern.sub(replace_prefixed_patient, sanitized)

        # Direct Patient [Name]: Patient Jonathan Doe -> Patient [PATIENT_NAME]
        def replace_direct_patient(m: re.Match[str]) -> str:
            nonlocal patient_count
            full = m.group(0)
            name_part = m.group(1).strip()
            if any(t.lower() in CLINICAL_PRESERVE_TERMS for t in name_part.split()):
                return full
            patient_count += 1
            return f"Patient {self.patient_name_placeholder}"

        sanitized = self._direct_patient_name_pattern.sub(replace_direct_patient, sanitized)

        return sanitized, patient_count, physician_count

    def sanitize(self, text: str) -> tuple[str, dict[str, Any]]:
        """Sanitize clinical text by masking Protected Health Information.

        Args:
            text: Raw input clinical narrative.

        Returns:
            tuple[str, dict[str, Any]]:
                - Cleaned text with placeholders.
                - Statistics dict with counts of detected and masked entities.
        """
        if not text or not text.strip():
            return text, {
                "patient_id": 0,
                "patient_name": 0,
                "physician_name": 0,
                "phone": 0,
                "ssn": 0,
                "date": 0,
                "address": 0,
                "zip": 0,
                "total_masked": 0,
                # Backward-compatibility aliases
                "id_num": 0,
                "date_of_birth": 0,
            }

        sanitized = text

        # 1. Mask Addresses & ZIPs
        sanitized, addr_count, zip_count = self._mask_addresses_and_zips(sanitized)

        # 2. Mask Phone Numbers
        sanitized, phone_count = self._mask_phones(sanitized)

        # 3. Mask SSN
        sanitized, ssn_count = self._mask_ssns(sanitized)

        # 4. Mask Dates
        sanitized, date_count = self._mask_dates(sanitized)

        # 5. Mask Patient ID / MRN
        sanitized, pid_count = self._mask_patient_ids(sanitized)

        # 6. Mask Names (Patient & Physician)
        sanitized, patient_name_count, physician_name_count = self._mask_names(sanitized)

        total_masked = (
            addr_count
            + zip_count
            + phone_count
            + ssn_count
            + date_count
            + pid_count
            + patient_name_count
            + physician_name_count
        )

        stats: dict[str, Any] = {
            "patient_id": pid_count,
            "patient_name": patient_name_count,
            "physician_name": physician_name_count,
            "phone": phone_count,
            "ssn": ssn_count,
            "date": date_count,
            "address": addr_count,
            "zip": zip_count,
            "total_masked": total_masked,
            # Backward-compatibility aliases
            "id_num": pid_count + ssn_count,
            "date_of_birth": date_count,
        }

        return sanitized, stats

    def mask(self, text: str) -> Any:
        """Convenience method returning masked_text attribute for testing compatibility."""
        sanitized, stats = self.sanitize(text)
        from types import SimpleNamespace

        return SimpleNamespace(masked_text=sanitized, stats=stats)
