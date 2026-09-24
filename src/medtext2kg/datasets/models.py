"""Typed models shared by deterministic dataset adapters."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult

DatasetSplit = Literal["train", "validation", "test"]


class DatasetSample(BaseModel):
    """One canonical text-to-graph example independent of its source dataset."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    text: str
    source_metadata: dict[str, Any] = Field(default_factory=dict)
    gold_graph: GraphIR | None = None
    ontology_context: dict[str, Any] | None = None
    teacher_output: GraphIR | None = None
    validation: ValidationResult | None = None
    split: DatasetSplit | None = None

    @field_validator("id", "source", "text")
    @classmethod
    def reject_blank_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty or whitespace-only")
        return value


class ManifestSource(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    platform: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    slug: str = Field(min_length=1)
    url: str = Field(min_length=1)


class ManifestLicense(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    name: str = Field(min_length=1)
    status: str = Field(min_length=1)


class ManifestFile(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    name: str = Field(min_length=1)
    format: str = Field(min_length=1)
    role: str = Field(min_length=1)
    records: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class ManifestSchema(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)

    id_column: str = Field(min_length=1)
    demographic_columns: list[str] = Field(default_factory=list)
    symptom_columns: list[str] = Field(min_length=1)
    observation_columns: list[str] = Field(default_factory=list)
    diagnosis_column: str = Field(min_length=1)
    severity_column: str = Field(min_length=1)
    treatment_column: str = Field(min_length=1)


class DatasetManifest(BaseModel):
    """Validated read-only view of a curated dataset manifest."""

    model_config = ConfigDict(extra="allow", strict=True, populate_by_name=True)

    name: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    source: ManifestSource
    license: ManifestLicense
    files: list[ManifestFile] = Field(min_length=1)
    schema_definition: ManifestSchema = Field(alias="schema")
    ontology_mapping: dict[str, Any]
    intended_use: list[str] = Field(min_length=1)
    quality_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def reject_duplicate_file_names(self) -> Self:
        names = [file.name for file in self.files]
        if len(names) != len(set(names)):
            raise ValueError("manifest file names must be unique")
        return self
