/**
 * Knowledge Graph Topology & Visualizer Types.
 */

export interface SubgraphNode {
  id: string;
  name: string;
  label: string;
  canonical_id: string | null;
  confidence_score: number;
  provenance_offsets: [number, number] | null;
  properties: Record<string, unknown>;
}

export interface SubgraphEdge {
  source: string;
  target: string;
  relation_type: string;
  confidence: number;
  provenance_offsets: [number, number] | null;
}

export interface SubgraphResponse {
  document_id: string;
  nodes: SubgraphNode[];
  edges: SubgraphEdge[];
  node_count: number;
  edge_count: number;
  truncated: boolean;
}

export interface GraphStatsResponse {
  document_nodes: number;
  canonical_entity_nodes: number;
  total_relationships: number;
  quarantined_records_pending: number;
  database_status: string;
  node_count: number;
  edge_count: number;
  timestamp: string;
}

export type CytoscapeLayoutName = 'cose' | 'breadthfirst' | 'circle' | 'grid';

export interface SelectedNodeDetail {
  id: string;
  name: string;
  label: string;
  canonical_id: string | null;
  confidence_score: number;
  provenance_offsets: [number, number] | null;
  properties: Record<string, unknown>;
}

