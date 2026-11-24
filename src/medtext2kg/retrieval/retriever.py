"""Structured ontology retrieval with independent entity and relation indexes."""

from pathlib import Path

from pydantic import ValidationError

from medtext2kg.ontology.models import Ontology
from medtext2kg.retrieval.document_builder import build_ontology_documents
from medtext2kg.retrieval.embedder import (
    EmbeddingProvider,
    EmbeddingProviderError,
    SentenceTransformerEmbedder,
    validate_embeddings,
)
from medtext2kg.retrieval.index import FaissBackend, OntologyVectorIndex, VectorBackend
from medtext2kg.retrieval.models import (
    OntologyContext,
    OntologyRetrievalConfig,
    RetrievalIndexMetadata,
    RetrievalMetadata,
    RetrievedOntologyItem,
)


class OntologyRetrievalError(RuntimeError):
    """Ontology context could not be built or loaded safely."""


class OntologyRetriever:
    def __init__(
        self,
        *,
        config: OntologyRetrievalConfig,
        embedder: EmbeddingProvider,
        entity_index: OntologyVectorIndex,
        relation_index: OntologyVectorIndex,
    ) -> None:
        if embedder.model_name != config.embedding_model:
            raise OntologyRetrievalError(
                f"Embedder model {embedder.model_name!r} does not match configured model "
                f"{config.embedding_model!r}"
            )
        configured_revision = config.embedding_revision
        if configured_revision is not None:
            actual_revision = getattr(embedder, "revision", None)
            if actual_revision != configured_revision:
                raise OntologyRetrievalError(
                    "Embedder revision does not match configured immutable revision "
                    f"{configured_revision!r} (received {actual_revision!r})"
                )
        if entity_index.dimension != relation_index.dimension:
            raise OntologyRetrievalError("entity and relation index dimensions must match")
        self.config = config
        self.embedder = embedder
        self.entity_index = entity_index
        self.relation_index = relation_index
        self._entity_documents = {
            document.name: document for document in self.entity_index.documents
        }

    @classmethod
    def build(
        cls,
        *,
        ontology: Ontology,
        config: OntologyRetrievalConfig,
        embedder: EmbeddingProvider,
        backend: VectorBackend | None = None,
    ) -> "OntologyRetriever":
        documents = build_ontology_documents(ontology, config)
        entity_embeddings = embedder.encode(
            [document.embedding_text for document in documents.entities]
        )
        relation_embeddings = embedder.encode(
            [document.embedding_text for document in documents.relations]
        )
        selected_backend = backend or FaissBackend()
        entity_index = OntologyVectorIndex.build(
            documents.entities,
            entity_embeddings,
            backend=selected_backend,
        )
        relation_index = OntologyVectorIndex.build(
            documents.relations,
            relation_embeddings,
            backend=selected_backend,
        )
        return cls(
            config=config,
            embedder=embedder,
            entity_index=entity_index,
            relation_index=relation_index,
        )

    @property
    def embedding_dimension(self) -> int:
        return self.entity_index.dimension

    def retrieve(self, text: str) -> OntologyContext:
        if not isinstance(text, str) or not text.strip():
            raise OntologyRetrievalError("retrieval text must not be empty or whitespace-only")
        try:
            vectors = validate_embeddings(self.embedder.encode([text]), expected_count=1)
        except EmbeddingProviderError as exc:
            raise OntologyRetrievalError(str(exc)) from exc
        query = vectors[0]
        retrieved_entities = self.entity_index.search(
            query,
            top_k=self.config.entity_top_k,
        )
        retrieved_relations = self.relation_index.search(
            query,
            top_k=self.config.relation_top_k,
        )

        entities_by_name = {item.name: item for item in retrieved_entities}
        for relation in retrieved_relations:
            for endpoint_name in (relation.domain, relation.range):
                if endpoint_name is None or endpoint_name in entities_by_name:
                    continue
                endpoint = self._entity_documents.get(endpoint_name)
                if endpoint is None:
                    raise OntologyRetrievalError(
                        f"Relation {relation.name!r} references unavailable entity "
                        f"{endpoint_name!r}"
                    )
                entities_by_name[endpoint_name] = RetrievedOntologyItem.from_document(
                    endpoint,
                    inclusion_reason="relation_endpoint",
                )

        if self.config.fallback.enabled:
            for entity_name in self.config.fallback.include_core_entities:
                if entity_name in entities_by_name:
                    continue
                document = self._entity_documents.get(entity_name)
                if document is None:
                    raise OntologyRetrievalError(
                        f"Configured fallback entity {entity_name!r} is unavailable"
                    )
                entities_by_name[entity_name] = RetrievedOntologyItem.from_document(
                    document,
                    inclusion_reason="fallback",
                )

        return OntologyContext(
            entities=list(entities_by_name.values()),
            relations=retrieved_relations,
            retrieval_metadata=RetrievalMetadata(
                model=self.embedder.model_name,
                entity_top_k=self.config.entity_top_k,
                relation_top_k=self.config.relation_top_k,
                include_relation_endpoints=True,
            ),
        )

    def index_metadata(self) -> RetrievalIndexMetadata:
        return RetrievalIndexMetadata(
            config=self.config,
            entity_document_count=len(self.entity_index.documents),
            relation_document_count=len(self.relation_index.documents),
            embedding_dimension=self.embedding_dimension,
            provenance={},
        )

    def save(
        self,
        index_dir: str | Path,
        *,
        provenance: dict[str, object] | None = None,
    ) -> RetrievalIndexMetadata:
        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.entity_index.save(directory / "entities.faiss", directory / "entities.json")
        self.relation_index.save(directory / "relations.faiss", directory / "relations.json")
        metadata = self.index_metadata().model_copy(update={"provenance": provenance or {}})
        (directory / "metadata.json").write_text(
            metadata.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        return metadata

    @classmethod
    def load(
        cls,
        index_dir: str | Path,
        *,
        embedder: EmbeddingProvider | None = None,
        backend: VectorBackend | None = None,
    ) -> "OntologyRetriever":
        directory = Path(index_dir)
        try:
            metadata = RetrievalIndexMetadata.model_validate_json(
                (directory / "metadata.json").read_text(encoding="utf-8")
            )
        except (OSError, UnicodeError, ValidationError) as exc:
            raise OntologyRetrievalError(
                f"Unable to load retrieval metadata from {directory / 'metadata.json'}: {exc}"
            ) from exc
        selected_backend = backend or FaissBackend()
        selected_embedder = embedder or SentenceTransformerEmbedder(
            metadata.config.embedding_model,
            revision=metadata.config.embedding_revision,
        )
        entity_index = OntologyVectorIndex.load(
            directory / "entities.faiss",
            directory / "entities.json",
            backend=selected_backend,
        )
        relation_index = OntologyVectorIndex.load(
            directory / "relations.faiss",
            directory / "relations.json",
            backend=selected_backend,
        )
        if len(entity_index.documents) != metadata.entity_document_count:
            raise OntologyRetrievalError("entity document count does not match bundle metadata")
        if len(relation_index.documents) != metadata.relation_document_count:
            raise OntologyRetrievalError("relation document count does not match bundle metadata")
        if entity_index.dimension != metadata.embedding_dimension:
            raise OntologyRetrievalError("embedding dimension does not match bundle metadata")
        return cls(
            config=metadata.config,
            embedder=selected_embedder,
            entity_index=entity_index,
            relation_index=relation_index,
        )
