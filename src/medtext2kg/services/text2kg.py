"""Release 1 orchestration from medical text to optional graph persistence."""

from types import TracebackType
from typing import Self

import httpx
from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.config import Settings
from medtext2kg.cypher.generator import CypherGenerator, CypherStatement
from medtext2kg.graph.client import Neo4jClient
from medtext2kg.graph.repository import GraphRepository, PersistenceResult
from medtext2kg.ontology.models import Ontology
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.services.extraction import (
    MedicalExtractionService,
    TeacherMetadata,
    create_extraction_service,
)
from medtext2kg.validation.models import ValidationResult


class Text2KGResult(BaseModel):
    """Structured output from the complete Release 1 application pipeline."""

    model_config = ConfigDict(extra="forbid")

    graph: GraphIR
    validation: ValidationResult
    cypher: list[CypherStatement] = Field(default_factory=list)
    persistence: PersistenceResult | None = None
    teacher_metadata: TeacherMetadata

    @property
    def cypher_statements(self) -> list[CypherStatement]:
        """Readable alias for callers that prefer an explicit collection name."""
        return self.cypher


class PersistenceNotConfiguredError(RuntimeError):
    """Persistence was requested without a configured graph repository."""


class Text2KGService:
    """Compose extraction, deterministic Cypher generation, and safe persistence."""

    def __init__(
        self,
        extraction_service: MedicalExtractionService,
        *,
        generator: CypherGenerator | None = None,
        repository: GraphRepository | None = None,
    ) -> None:
        self.extraction_service = extraction_service
        self.repository = repository
        if generator is not None:
            self.generator = generator
        elif repository is not None:
            self.generator = repository.generator
        else:
            self.generator = CypherGenerator(extraction_service.validator)

    def process(
        self,
        text: str,
        persist: bool = False,
        *,
        document_id: str | None = None,
    ) -> Text2KGResult:
        """Process medical text through the approved Graph IR boundary."""
        if persist and self.repository is None:
            raise PersistenceNotConfiguredError(
                "persist=True requires a configured GraphRepository"
            )

        extraction = self.extraction_service.extract(text, document_id=document_id)

        if persist:
            # The repository performs its own deterministic validation and generation
            # before any write. Its statements are the exact Cypher sent to Neo4j.
            persistence = self.repository.persist(extraction.graph)
            return Text2KGResult(
                graph=extraction.graph,
                validation=persistence.validation,
                cypher=persistence.statements,
                persistence=persistence,
                teacher_metadata=extraction.teacher_metadata,
            )

        statements = self.generator.generate(extraction.graph)
        return Text2KGResult(
            graph=extraction.graph,
            validation=extraction.validation,
            cypher=statements,
            persistence=None,
            teacher_metadata=extraction.teacher_metadata,
        )

    def close(self) -> None:
        """Close the Teacher provider owned by the extraction service."""
        self.extraction_service.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


TextToKnowledgeGraphService = Text2KGService


def create_text2kg_service(
    settings: Settings | None = None,
    *,
    ontology: Ontology | None = None,
    http_client: httpx.Client | None = None,
    neo4j_client: Neo4jClient | None = None,
) -> Text2KGService:
    """Build one pipeline whose components share validator and generator instances."""
    extraction_service = create_extraction_service(
        settings,
        ontology=ontology,
        http_client=http_client,
    )
    validator = extraction_service.validator
    generator = CypherGenerator(validator)
    repository = (
        GraphRepository(
            neo4j_client,
            validator=validator,
            generator=generator,
        )
        if neo4j_client is not None
        else None
    )
    return Text2KGService(
        extraction_service,
        generator=generator,
        repository=repository,
    )
