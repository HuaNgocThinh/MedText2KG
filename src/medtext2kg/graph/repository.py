"""Safe Graph IR persistence through validation and deterministic Cypher."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from medtext2kg.cypher.generator import CypherGenerator, CypherStatement
from medtext2kg.graph.client import Neo4jClient
from medtext2kg.schemas.graph import GraphIR
from medtext2kg.validation.models import ValidationResult
from medtext2kg.validation.ontology_validator import OntologyValidator


class PersistenceResult(BaseModel):
    """Structured outcome of a graph persistence attempt."""

    model_config = ConfigDict(extra="forbid")

    persisted: bool
    validation: ValidationResult
    statements: list[CypherStatement] = Field(default_factory=list)
    statements_executed: int = Field(default=0, ge=0)
    write_results: list[list[dict[str, Any]]] = Field(default_factory=list)

    @property
    def validation_result(self) -> ValidationResult:
        """Readable alias for callers that prefer an explicit result suffix."""
        return self.validation


GraphPersistenceResult = PersistenceResult


class GraphRepository:
    """Persist only ontology-valid Graph IR through the approved Cypher generator."""

    def __init__(
        self,
        client: Neo4jClient,
        *,
        validator: OntologyValidator | None = None,
        generator: CypherGenerator | None = None,
    ) -> None:
        self.client = client
        self.validator = validator or OntologyValidator()
        self.generator = generator or CypherGenerator(self.validator)

    def persist(self, graph: GraphIR) -> PersistenceResult:
        """Validate, generate every statement, then execute writes in stable order."""
        validation = self.validator.validate(graph)
        if not validation.is_valid:
            return PersistenceResult(persisted=False, validation=validation)

        # Generation completes before the first database call. A graph that cannot be
        # represented safely therefore never causes a partial write.
        statements = self.generator.generate(graph)
        write_results = [
            self.client.execute_write(statement.query, statement.parameters)
            for statement in statements
        ]
        return PersistenceResult(
            persisted=True,
            validation=validation,
            statements=statements,
            statements_executed=len(statements),
            write_results=write_results,
        )

    def save(self, graph: GraphIR) -> PersistenceResult:
        """Alias for ``persist`` for callers using repository save terminology."""
        return self.persist(graph)
