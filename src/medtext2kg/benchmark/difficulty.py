"""Typed difficulty definitions and sample metadata for the R3 benchmark."""

from enum import StrEnum
from types import MappingProxyType
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BENCHMARK_ID = "r3_hard_benchmark_v1"
BENCHMARK_SCHEMA_VERSION = 1
DIFFICULTY_TAXONOMY_VERSION = "r3_difficulty_v1"
BENCHMARK_SEED = 42


class BenchmarkModel(BaseModel):
    """Closed, immutable base for benchmark design contracts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DifficultyTag(StrEnum):
    CLEAN = "clean"
    PARAPHRASED = "paraphrased"
    TYPO = "typo"
    ABBREVIATION = "abbreviation"
    NEGATION = "negation"
    UNCERTAINTY = "uncertainty"
    IRRELEVANT_CONTEXT = "irrelevant_context"
    LONG_CONTEXT = "long_context"
    MULTI_SYMPTOM = "multi_symptom"
    MULTI_DISEASE = "multi_disease"
    HISTORICAL_CONTEXT = "historical_context"
    CONFLICTING_INFORMATION = "conflicting_information"
    IMPLICIT_RELATION = "implicit_relation"
    OOD_TERMINOLOGY = "ood_terminology"


class DifficultyGroup(StrEnum):
    BASELINE = "baseline"
    SURFACE_FORM = "surface_form"
    CONTEXT = "context"
    CLINICAL_SEMANTICS = "clinical_semantics"
    COMPLEXITY = "complexity"
    DISTRIBUTION_SHIFT = "distribution_shift"


class SemanticEffect(StrEnum):
    BASELINE = "baseline"
    MEANING_PRESERVING = "meaning_preserving"
    MEANING_ALTERING = "meaning_altering"


class SemanticPreservation(StrEnum):
    PRESERVED = "preserved"
    ALTERED = "altered"


class DifficultyTagDefinition(BenchmarkModel):
    id: DifficultyTag
    description: str = Field(min_length=1)
    group: DifficultyGroup
    semantic_effect: SemanticEffect
    preserves_core_graph_semantics: bool
    validation_constraints: tuple[str, ...] = ()
    example_pattern: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_semantic_classification(self) -> Self:
        if self.semantic_effect == SemanticEffect.MEANING_PRESERVING:
            if not self.preserves_core_graph_semantics:
                raise ValueError("meaning-preserving tags must preserve core graph semantics")
        elif self.semantic_effect == SemanticEffect.MEANING_ALTERING:
            if self.preserves_core_graph_semantics:
                raise ValueError("meaning-altering tags cannot preserve core graph semantics")
        elif self.id != DifficultyTag.CLEAN:
            raise ValueError("only clean may use the baseline semantic effect")
        return self


DIFFICULTY_TAG_DEFINITIONS: tuple[DifficultyTagDefinition, ...] = (
    DifficultyTagDefinition(
        id=DifficultyTag.CLEAN,
        description="Unperturbed in-domain benchmark example.",
        group=DifficultyGroup.BASELINE,
        semantic_effect=SemanticEffect.BASELINE,
        preserves_core_graph_semantics=True,
        validation_constraints=("must_be_the_only_tag",),
        example_pattern="The patient has hypertension.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.PARAPHRASED,
        description="Meaning-equivalent wording with different surface form.",
        group=DifficultyGroup.SURFACE_FORM,
        semantic_effect=SemanticEffect.MEANING_PRESERVING,
        preserves_core_graph_semantics=True,
        validation_constraints=("must_retain_all_explicit_facts",),
        example_pattern="Hypertension was documented for the patient.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.TYPO,
        description="Misspelling or character-level noise in a medical mention.",
        group=DifficultyGroup.SURFACE_FORM,
        semantic_effect=SemanticEffect.MEANING_PRESERVING,
        preserves_core_graph_semantics=True,
        validation_constraints=("intended_concept_must_remain_unambiguous",),
        example_pattern="The patient reports a headeche.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.ABBREVIATION,
        description="A supported concept is expressed with an abbreviation.",
        group=DifficultyGroup.SURFACE_FORM,
        semantic_effect=SemanticEffect.MEANING_PRESERVING,
        preserves_core_graph_semantics=True,
        validation_constraints=("abbreviation_must_be_resolvable_in_context",),
        example_pattern="The patient has HTN.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.NEGATION,
        description="A clinical statement explicitly denies a fact.",
        group=DifficultyGroup.CLINICAL_SEMANTICS,
        semantic_effect=SemanticEffect.MEANING_ALTERING,
        preserves_core_graph_semantics=False,
        validation_constraints=("gold_must_encode_explicit_negation",),
        example_pattern="The patient denies chest pain.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.UNCERTAINTY,
        description="A clinical statement is hedged, suspected, or uncertain.",
        group=DifficultyGroup.CLINICAL_SEMANTICS,
        semantic_effect=SemanticEffect.MEANING_ALTERING,
        preserves_core_graph_semantics=False,
        validation_constraints=("gold_must_reflect_supported_uncertain_semantics",),
        example_pattern="Pneumonia is suspected but not confirmed.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.IRRELEVANT_CONTEXT,
        description="Unrelated context surrounds otherwise unchanged facts.",
        group=DifficultyGroup.CONTEXT,
        semantic_effect=SemanticEffect.MEANING_PRESERVING,
        preserves_core_graph_semantics=True,
        validation_constraints=("added_context_must_not_add_graph_facts",),
        example_pattern="After scheduling details, the note states the patient has flu.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.LONG_CONTEXT,
        description="Supported facts occur inside a substantially longer note.",
        group=DifficultyGroup.CONTEXT,
        semantic_effect=SemanticEffect.MEANING_PRESERVING,
        preserves_core_graph_semantics=True,
        validation_constraints=("additional_text_must_not_change_gold_facts",),
        example_pattern="A long administrative narrative contains one explicit diagnosis.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.MULTI_SYMPTOM,
        description="The text explicitly contains multiple symptom facts.",
        group=DifficultyGroup.COMPLEXITY,
        semantic_effect=SemanticEffect.MEANING_ALTERING,
        preserves_core_graph_semantics=False,
        validation_constraints=("gold_must_cover_each_supported_symptom",),
        example_pattern="The patient reports cough, fever, and fatigue.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.MULTI_DISEASE,
        description="The text explicitly contains multiple disease facts.",
        group=DifficultyGroup.COMPLEXITY,
        semantic_effect=SemanticEffect.MEANING_ALTERING,
        preserves_core_graph_semantics=False,
        validation_constraints=("gold_must_cover_each_supported_disease",),
        example_pattern="The patient has hypertension and influenza.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.HISTORICAL_CONTEXT,
        description="Past conditions must be distinguished from current facts.",
        group=DifficultyGroup.CLINICAL_SEMANTICS,
        semantic_effect=SemanticEffect.MEANING_ALTERING,
        preserves_core_graph_semantics=False,
        validation_constraints=("gold_must_reflect_explicit_temporal_context",),
        example_pattern="The patient had pneumonia five years ago.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.CONFLICTING_INFORMATION,
        description="The text contains explicit statements that are in tension.",
        group=DifficultyGroup.CLINICAL_SEMANTICS,
        semantic_effect=SemanticEffect.MEANING_ALTERING,
        preserves_core_graph_semantics=False,
        validation_constraints=("gold_requires_case_specific_adjudication",),
        example_pattern="The note records fever, then later states no fever.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.IMPLICIT_RELATION,
        description="A relation is expressed indirectly but remains text-supported.",
        group=DifficultyGroup.CLINICAL_SEMANTICS,
        semantic_effect=SemanticEffect.MEANING_ALTERING,
        preserves_core_graph_semantics=False,
        validation_constraints=("gold_must_not_exceed_textual_support",),
        example_pattern="Amlodipine was prescribed for hypertension.",
    ),
    DifficultyTagDefinition(
        id=DifficultyTag.OOD_TERMINOLOGY,
        description="An in-scope concept uses terminology outside benchmark source conventions.",
        group=DifficultyGroup.DISTRIBUTION_SHIFT,
        semantic_effect=SemanticEffect.MEANING_PRESERVING,
        preserves_core_graph_semantics=True,
        validation_constraints=("terminology_must_map_to_an_existing_in_scope_concept",),
        example_pattern="An unfamiliar synonym denotes an existing ontology concept.",
    ),
)

CANONICAL_DIFFICULTY_TAGS: tuple[DifficultyTag, ...] = tuple(
    definition.id for definition in DIFFICULTY_TAG_DEFINITIONS
)
_TAG_ORDER = {tag: index for index, tag in enumerate(CANONICAL_DIFFICULTY_TAGS)}
DIFFICULTY_DEFINITION_BY_TAG = MappingProxyType(
    {definition.id: definition for definition in DIFFICULTY_TAG_DEFINITIONS}
)

if len(DIFFICULTY_DEFINITION_BY_TAG) != len(DIFFICULTY_TAG_DEFINITIONS):
    raise RuntimeError("R3 difficulty taxonomy contains duplicate identifiers")


def _canonicalize_tags(value: object) -> tuple[DifficultyTag, ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError("difficulty_tags must be a collection, not a string")
    try:
        raw_tags = list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError("difficulty_tags must be an iterable collection") from exc
    if not raw_tags:
        raise ValueError("at least one difficulty tag is required")

    parsed: list[DifficultyTag] = []
    for tag in raw_tags:
        try:
            parsed.append(tag if isinstance(tag, DifficultyTag) else DifficultyTag(tag))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unknown difficulty tag: {tag!r}") from exc
    if len(parsed) != len(set(parsed)):
        raise ValueError("duplicate difficulty tags are not allowed")
    if DifficultyTag.CLEAN in parsed and len(parsed) != 1:
        raise ValueError("clean cannot coexist with non-clean difficulty tags")
    return tuple(sorted(parsed, key=_TAG_ORDER.__getitem__))


def expected_semantic_preservation(
    tags: tuple[DifficultyTag, ...],
) -> SemanticPreservation:
    if any(not DIFFICULTY_DEFINITION_BY_TAG[tag].preserves_core_graph_semantics for tag in tags):
        return SemanticPreservation.ALTERED
    return SemanticPreservation.PRESERVED


class BenchmarkDifficultyProfile(BenchmarkModel):
    difficulty_tags: tuple[DifficultyTag, ...] = Field(min_length=1)
    semantic_preservation: SemanticPreservation

    @field_validator("difficulty_tags", mode="before")
    @classmethod
    def normalize_difficulty_tags(cls, value: object) -> tuple[DifficultyTag, ...]:
        return _canonicalize_tags(value)

    @model_validator(mode="after")
    def validate_semantic_preservation(self) -> Self:
        expected = expected_semantic_preservation(self.difficulty_tags)
        if self.semantic_preservation != expected:
            raise ValueError(
                "semantic_preservation must be "
                f"{expected.value!r} for tags {[tag.value for tag in self.difficulty_tags]}"
            )
        return self


class BenchmarkProvenance(BenchmarkModel):
    source: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    generator_version: str = Field(min_length=1)


class BenchmarkSampleMetadata(BenchmarkDifficultyProfile):
    """Non-model-visible metadata; sensitive/evaluation fields are structurally absent."""

    benchmark_id: Literal["r3_hard_benchmark_v1"]
    source_sample_id: str | None = Field(default=None, min_length=1)
    parent_sample_id: str | None = Field(default=None, min_length=1)
    perturbation_type: DifficultyTag
    perturbation_seed: int = Field(ge=0)
    provenance: BenchmarkProvenance

    @model_validator(mode="after")
    def validate_perturbation_type(self) -> Self:
        if self.perturbation_type not in self.difficulty_tags:
            raise ValueError("perturbation_type must be one of difficulty_tags")
        return self


class BenchmarkModelInput(BenchmarkModel):
    """The entire model-visible benchmark contract: clinical text and nothing else."""

    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model-visible text must not be blank")
        return value


def build_benchmark_model_input(text: str) -> BenchmarkModelInput:
    """Build input without accepting metadata, Gold, Teacher output, or evaluation state."""
    return BenchmarkModelInput(text=text)
