"""Build and optionally persist the Release 1 demonstration medical graph."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

# Make direct execution from a source checkout work even before an editable install.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medtext2kg.cypher.generator import CypherGenerator  # noqa: E402
from medtext2kg.graph.client import Neo4jClient  # noqa: E402
from medtext2kg.graph.repository import GraphRepository  # noqa: E402
from medtext2kg.schemas.graph import GraphIR  # noqa: E402
from medtext2kg.validation.ontology_validator import OntologyValidator  # noqa: E402


def build_demo_graph() -> GraphIR:
    """Patient P001 has hypertension, takes amlodipine, which treats hypertension."""
    return GraphIR(
        document_id="demo_graph_insert",
        entities=[
            {
                "id": "patient_1",
                "type": "Patient",
                "properties": {"patient_id": "P001"},
            },
            {
                "id": "disease_1",
                "type": "Disease",
                "canonical_name": "Hypertension",
            },
            {
                "id": "drug_1",
                "type": "Drug",
                "canonical_name": "Amlodipine",
            },
        ],
        relations=[
            {
                "source": "patient_1",
                "relation": "HAS_DISEASE",
                "target": "disease_1",
            },
            {
                "source": "patient_1",
                "relation": "TAKES",
                "target": "drug_1",
            },
            {
                "source": "drug_1",
                "relation": "TREATS",
                "target": "disease_1",
            },
        ],
        metadata={"source": "manual_demo"},
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--persist",
        action="store_true",
        help="Write the validated graph to Neo4j using environment credentials.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    graph = build_demo_graph()
    validator = OntologyValidator()
    generator = CypherGenerator(validator)

    validation = validator.validate(graph)
    print("Validation result:")
    print(validation.model_dump_json(indent=2))
    if not validation.is_valid:
        return 1

    statements = generator.generate(graph)
    for index, statement in enumerate(statements, start=1):
        print(f"\nCypher statement {index}:")
        print(statement.query)
        print("Parameters:")
        print(json.dumps(statement.parameters, indent=2, sort_keys=True))

    if not args.persist:
        print("\nDry run complete. Pass --persist to write the graph to Neo4j.")
        return 0

    with Neo4jClient.from_settings() as client:
        client.verify_connectivity()
        repository = GraphRepository(client, validator=validator, generator=generator)
        result = repository.persist(graph)

    print("\nPersistence result:")
    print(result.model_dump_json(indent=2))
    return 0 if result.persisted else 1


if __name__ == "__main__":
    raise SystemExit(main())
