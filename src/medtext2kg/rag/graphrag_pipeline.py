"""Clinical GraphRAG Pipeline: Hybrid Retrieval, Context Fusion, Grounded Citations (R5-03)."""

from __future__ import annotations

import time
from typing import Any

from neo4j import Driver

from medtext2kg.common.status import ReviewStatus, normalize_review_status
from medtext2kg.rag.prompt_guard import validate_clinical_query_prompt
from medtext2kg.rag.text2cypher import ClinicalText2CypherEngine


def _display_name(name: str, label: str, props: Any) -> str:
    # Document-scoped instances carry only a document-local placeholder name ("Patient 1").
    source_document = props.get("source_document_id")
    if source_document:
        return f"{label} [{source_document}]"
    if label == "Document" and name == str(props.get("id")):
        return f"Document {name}"
    return name


class ClinicalGraphRAGPipeline:
    """Retrieve tenant-scoped graph evidence without inferring missing relationships."""

    def __init__(
        self,
        driver: Driver | None = None,
        text2cypher_engine: ClinicalText2CypherEngine | None = None,
    ) -> None:
        self.driver = driver
        self.engine = text2cypher_engine or ClinicalText2CypherEngine()

    def query(
        self,
        query: str,
        tenant_id: str,
        *,
        max_hops: int = 1,
        include_subgraph: bool = True,
    ) -> dict[str, Any]:
        """Execute bounded graph retrieval and return evidence-backed relationships."""
        t0 = time.perf_counter()

        # Guard against prompt-level injection attacks
        validate_clinical_query_prompt(query)

        # 1. Translate question to safe, tenant-isolated Cypher
        safe_cypher, params = self.engine.translate_to_cypher(query, tenant_id=tenant_id)

        graph_nodes: dict[str, dict[str, Any]] = {}
        graph_edges: list[dict[str, Any]] = []
        triplets: list[str] = []
        citations_set: set[str] = set()

        if self.driver is None:
            raise RuntimeError("Graph retrieval is unavailable")

        if self.driver is not None:
            try:
                with self.driver.session() as session:
                    # Step A: Run primary translated Cypher
                    result = session.run(safe_cypher, **params)
                    self._parse_records(result, graph_nodes, graph_edges, triplets, citations_set)

                    if (not graph_nodes or not graph_edges) and params.get("entity_name"):
                        try:
                            fallback_cypher, fb_params = self.engine.generate_fallback_query(
                                entity_name=params["entity_name"],
                                tenant_id=tenant_id,
                            )
                            fb_result = session.run(fallback_cypher, **fb_params)
                            self._parse_records(
                                fb_result, graph_nodes, graph_edges, triplets, citations_set
                            )
                        except Exception:
                            raise RuntimeError("Graph retrieval is unavailable") from None

                    # Step C: Fallback 2 - Document MENTIONS search
                    if (not graph_nodes or not graph_edges) and params.get("entity_name"):
                        try:
                            doc_mentions_query = (
                                "MATCH (d:Document)-[r:MENTIONS]-(e) "
                                "WHERE d.tenant_id = $tenant_id AND e.tenant_id = $tenant_id "
                                "  AND NOT e:QuarantineEntity "
                                "  AND coalesce(e.review_status, 'AUTO_APPROVED') "
                                "      IN $approved_statuses "
                                "  AND coalesce(r.review_status, 'AUTO_APPROVED') "
                                "      IN $approved_statuses "
                                "  AND (toLower(coalesce(e.mention, e.canonical_name, e.name, "
                                "e.concept_name, e.raw_mention, e.provenance_span, e.canonical_id, "
                                "e.id, '')) CONTAINS toLower($concept)) "
                                "RETURN d, r, e "
                                "LIMIT 25"
                            )
                            doc_m_res = session.run(
                                doc_mentions_query,
                                tenant_id=tenant_id,
                                concept=params["entity_name"],
                                approved_statuses=[
                                    ReviewStatus.AUTO_APPROVED.value,
                                    ReviewStatus.VERIFIED_WITH_WARNING.value,
                                    ReviewStatus.MANUAL_APPROVED.value,
                                ],
                            )
                            self._parse_records(
                                doc_m_res, graph_nodes, graph_edges, triplets, citations_set
                            )
                        except Exception:
                            raise RuntimeError("Graph retrieval is unavailable") from None

                    # Step D: Expand to 2-hop if requested and entities exist
                    if max_hops >= 2 and include_subgraph and graph_nodes:
                        node_ids = list(graph_nodes.keys())[:20]
                        hop2_query = (
                            "MATCH (e)-[r]-(target) "
                            "WHERE e.id IN $node_ids "
                            "  AND e.tenant_id = $tenant_id AND target.tenant_id = $tenant_id "
                            "  AND NOT e:QuarantineEntity AND NOT target:QuarantineEntity "
                            "  AND coalesce(e.review_status, 'AUTO_APPROVED') "
                            "      IN $approved_statuses "
                            "  AND coalesce(target.review_status, 'AUTO_APPROVED') "
                            "      IN $approved_statuses "
                            "  AND coalesce(r.review_status, 'AUTO_APPROVED') "
                            "      IN $approved_statuses "
                            "RETURN e, r, target "
                            "LIMIT 50"
                        )
                        hop2_result = session.run(
                            hop2_query,
                            node_ids=node_ids,
                            tenant_id=tenant_id,
                            approved_statuses=[
                                ReviewStatus.AUTO_APPROVED.value,
                                ReviewStatus.VERIFIED_WITH_WARNING.value,
                                ReviewStatus.MANUAL_APPROVED.value,
                            ],
                        )
                        self._parse_records(
                            hop2_result, graph_nodes, graph_edges, triplets, citations_set
                        )

                    # Step E: Vector / Document context search for tenant
                    concept_kw = params.get("entity_name")
                    doc_query = (
                        "MATCH (d:Document)-[m:MENTIONS]->(e:Entity) "
                        "WHERE d.tenant_id = $tenant_id AND e.tenant_id = $tenant_id "
                        "  AND coalesce(e.review_status, 'AUTO_APPROVED') IN $approved_statuses "
                        "  AND coalesce(m.review_status, 'AUTO_APPROVED') IN $approved_statuses "
                        "  AND ($concept IS NULL OR "
                        "toLower(coalesce(e.mention, e.canonical_name, e.name, "
                        "e.concept_name, e.raw_mention, e.provenance_span, "
                        "e.canonical_id, e.id, '')) "
                        "CONTAINS toLower($concept)) "
                        "RETURN DISTINCT d.id AS doc_id "
                        "LIMIT 3"
                    )
                    doc_records = session.run(
                        doc_query,
                        tenant_id=tenant_id,
                        concept=concept_kw,
                        approved_statuses=[
                            ReviewStatus.AUTO_APPROVED.value,
                            ReviewStatus.VERIFIED_WITH_WARNING.value,
                            ReviewStatus.MANUAL_APPROVED.value,
                        ],
                    ).data()
                    for d_rec in doc_records:
                        doc_id = d_rec.get("doc_id")
                        if doc_id:
                            citations_set.add(f"Document:{doc_id}")
            except Exception:
                raise RuntimeError("Graph retrieval is unavailable") from None

        # 3. Context Fusion & Evidence Synthesis
        answer = self._synthesize_grounded_answer(triplets)

        exec_ms = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "answer": answer,
            "cypher_query": safe_cypher,
            "citations": sorted(citations_set),
            "evidence_graph": {
                "nodes": list(graph_nodes.values()),
                "edges": graph_edges,
            },
            "execution_time_ms": exec_ms,
        }

    def _parse_records(
        self,
        records: Any,
        graph_nodes: dict[str, dict[str, Any]],
        graph_edges: list[dict[str, Any]],
        triplets: list[str],
        citations_set: set[str],
    ) -> None:
        """Preserve explicit relationships without connecting isolated nodes."""

        excluded_types = {
            "QuarantineEntity",
            "AdjudicationRecord",
            "QUARANTINED_RELATION",
            "QUARANTINED_MENTIONS",
            "ADJUDICATED_MENTIONS",
        }
        approved_statuses = {
            ReviewStatus.AUTO_APPROVED,
            ReviewStatus.VERIFIED_WITH_WARNING,
            ReviewStatus.MANUAL_APPROVED,
        }

        def excluded(props: Any, types: Any = (), *, relationship: bool = False) -> bool:
            status = props.get("review_status")
            normalized = normalize_review_status(status)
            remapped_relation = relationship and normalized == ReviewStatus.REMAPPED
            return bool(
                props.get("quarantined")
                or excluded_types.intersection(types)
                or (
                    status is not None
                    and normalized not in approved_statuses
                    and not remapped_relation
                )
            )

        def extract_node(val: Any) -> dict[str, Any] | None:
            if val is None:
                return None
            # neo4j Node object
            if hasattr(val, "labels"):
                props = dict(val)
                labels = list(val.labels) if hasattr(val, "labels") else ["Entity"]
                if excluded(props, labels):
                    return None
                props.pop("raw_text", None)
                preferred = [
                    "Disease",
                    "Symptom",
                    "Drug",
                    "Procedure",
                    "Patient",
                    "Document",
                    "Test",
                    "Finding",
                ]
                label_prop = props.get("label") or props.get("type")
                label = (
                    label_prop
                    if label_prop in preferred
                    else next(
                        (candidate for candidate in preferred if candidate in labels),
                        labels[0] if labels else "Entity",
                    )
                )
                n_id = str(
                    props.get("id")
                    or props.get("name")
                    or getattr(val, "element_id", f"node_{len(graph_nodes)}")
                )
                name = str(
                    props.get("mention")
                    or props.get("canonical_name")
                    or props.get("name")
                    or props.get("concept_name")
                    or props.get("raw_mention")
                    or props.get("provenance_span")
                    or n_id
                )
                name = _display_name(name, label, props)
                cid = props.get("canonical_id") or props.get("canonical_code")
                if cid:
                    citations_set.add(str(cid))
                nd = {
                    "id": n_id,
                    "name": name,
                    "label": label,
                    "canonical_id": cid,
                    "confidence_score": float(
                        props.get("confidence_score", props.get("confidence", 0.0)) or 0.0
                    ),
                    "provenance_offsets": props.get("provenance_offsets"),
                    "properties": props,
                }
                graph_nodes[n_id] = nd
                return nd

            # dict representation
            if isinstance(val, dict):
                if ("source" in val and "target" in val) or excluded(
                    val, (val.get("label"), val.get("type"))
                ):
                    return None
                val = {key: value for key, value in val.items() if key != "raw_text"}
                if (
                    "name" in val
                    or "id" in val
                    or "mention" in val
                    or "canonical_name" in val
                    or "concept_name" in val
                    or "label" in val
                    or "type" in val
                ):
                    n_id = str(val.get("id") or val.get("name") or f"node_{len(graph_nodes)}")
                    name = str(
                        val.get("mention")
                        or val.get("canonical_name")
                        or val.get("name")
                        or val.get("concept_name")
                        or val.get("raw_mention")
                        or val.get("provenance_span")
                        or n_id
                    )
                    label = str(val.get("label") or val.get("type") or "Entity")
                    name = _display_name(name, label, val)
                    cid = val.get("canonical_id") or val.get("canonical_code")
                    if cid:
                        citations_set.add(str(cid))
                    nd = {
                        "id": n_id,
                        "name": name,
                        "label": label,
                        "canonical_id": cid,
                        "confidence_score": float(
                            val.get("confidence_score", val.get("confidence", 0.0)) or 0.0
                        ),
                        "provenance_offsets": val.get("provenance_offsets"),
                        "properties": val,
                    }
                    graph_nodes[n_id] = nd
                    return nd
            return None

        def extract_edge(val: Any) -> bool:
            if val is None:
                return False
            # neo4j Relationship object
            if hasattr(val, "type") and hasattr(val, "start_node") and hasattr(val, "end_node"):
                if excluded(val, (str(val.type),), relationship=True):
                    return False
                s_node = extract_node(val.start_node)
                t_node = extract_node(val.end_node)
                if s_node and t_node:
                    rel = str(val.type)
                    s_id = s_node["id"]
                    t_id = t_node["id"]
                    if not any(
                        e["source"] == s_id and e["target"] == t_id and e["relation_type"] == rel
                        for e in graph_edges
                    ):
                        graph_edges.append(
                            {
                                "source": s_id,
                                "target": t_id,
                                "relation_type": rel,
                                "confidence": float(
                                    val.get("confidence_score", val.get("confidence", 0.0)) or 0.0
                                ),
                                "provenance_offsets": val.get("provenance_offsets"),
                            }
                        )
                    trip = f"({s_node['name']})-[{rel}]->({t_node['name']})"
                    if trip not in triplets:
                        triplets.append(trip)
                    return True

            # tuple (start_dict, rel_type, end_dict)
            if (
                isinstance(val, (tuple, list))
                and len(val) == 3
                and isinstance(val[1], str)
                and isinstance(val[0], dict)
                and isinstance(val[2], dict)
            ):
                if not val[1].strip() or val[1] in excluded_types:
                    return False
                s_node = extract_node(val[0])
                t_node = extract_node(val[2])
                if s_node and t_node:
                    rel = str(val[1])
                    s_id = s_node["id"]
                    t_id = t_node["id"]
                    if not any(
                        e["source"] == s_id and e["target"] == t_id and e["relation_type"] == rel
                        for e in graph_edges
                    ):
                        graph_edges.append(
                            {
                                "source": s_id,
                                "target": t_id,
                                "relation_type": rel,
                                "confidence": 0.0,
                                "provenance_offsets": None,
                            }
                        )
                    trip = f"({s_node['name']})-[{rel}]->({t_node['name']})"
                    if trip not in triplets:
                        triplets.append(trip)
                    return True

            # dict with source and target
            if (
                isinstance(val, dict)
                and "source" in val
                and "target" in val
                and ("type" in val or "relation_type" in val)
            ):
                rel = str(val.get("type") or val.get("relation_type") or "").strip()
                s_id = str(val["source"])
                t_id = str(val["target"])
                if (
                    not rel
                    or excluded(val, (rel,), relationship=True)
                    or s_id not in graph_nodes
                    or t_id not in graph_nodes
                ):
                    return False
                if not any(
                    e["source"] == s_id and e["target"] == t_id and e["relation_type"] == rel
                    for e in graph_edges
                ):
                    graph_edges.append(
                        {
                            "source": s_id,
                            "target": t_id,
                            "relation_type": rel,
                            "confidence": float(
                                val.get("confidence_score", val.get("confidence", 0.0)) or 0.0
                            ),
                            "provenance_offsets": val.get("provenance_offsets"),
                        }
                    )
                s_name = graph_nodes.get(s_id, {}).get("name", s_id)
                t_name = graph_nodes.get(t_id, {}).get("name", t_id)
                trip = f"({s_name})-[{rel}]->({t_name})"
                if trip not in triplets:
                    triplets.append(trip)
                return True

            return False

        # Process records
        for record in records:
            rec_items = list(
                record.items()
                if hasattr(record, "items")
                else ([(k, record[k]) for k in record.keys()] if hasattr(record, "keys") else [])
            )
            for _, val in rec_items:
                extract_node(val)
            edge_found = False
            nodes_in_rec = []
            rel_type_candidate = None

            for key, val in rec_items:
                if extract_edge(val):
                    edge_found = True
                else:
                    n = extract_node(val)
                    if n:
                        nodes_in_rec.append(n)
                    elif (
                        isinstance(val, dict)
                        and ("type" in val or "relation_type" in val)
                        and "name" not in val
                        and "source" not in val
                        and "target" not in val
                        and not excluded(
                            val, (val.get("type"), val.get("relation_type")), relationship=True
                        )
                    ):
                        rel_type_candidate = str(val.get("type") or val.get("relation_type"))
                    elif isinstance(val, str) and key in (
                        "r",
                        "r1",
                        "r2",
                        "rel",
                        "relation",
                        "r_direct",
                        "rel_type",
                    ):
                        rel_type_candidate = val

            if (
                not edge_found
                and len(nodes_in_rec) == 2
                and rel_type_candidate
                and rel_type_candidate not in excluded_types
            ):
                s_node = nodes_in_rec[0]
                t_node = nodes_in_rec[1]
                if s_node["id"] != t_node["id"]:
                    s_id = s_node["id"]
                    t_id = t_node["id"]
                    if not any(
                        e["source"] == s_id
                        and e["target"] == t_id
                        and e["relation_type"] == rel_type_candidate
                        for e in graph_edges
                    ):
                        graph_edges.append(
                            {
                                "source": s_id,
                                "target": t_id,
                                "relation_type": rel_type_candidate,
                                "confidence": 0.0,
                                "provenance_offsets": None,
                            }
                        )
                    trip = f"({s_node['name']})-[{rel_type_candidate}]->({t_node['name']})"
                    if trip not in triplets:
                        triplets.append(trip)

    @staticmethod
    def _synthesize_grounded_answer(triplets: list[str]) -> str:
        if not triplets:
            return "No clinical relationships were retrieved for this query."
        return "\n".join(f"- {triplet}" for triplet in triplets[:10])
