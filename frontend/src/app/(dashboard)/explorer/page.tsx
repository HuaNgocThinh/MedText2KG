'use client';

import React, { useState, useEffect, Suspense } from 'react';
import { useSearchParams } from 'next/navigation';
import { useQuery } from '@tanstack/react-query';
import {
  Network,
  Search,
  RotateCcw,
  Database,
  Layers,
  Sparkles,
  ShieldAlert,
  ZoomIn,
  ZoomOut,
  Maximize2,
  RefreshCw,
  X,
  Info,
} from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import { graphApi } from '@/services/api-client';
import { CytoscapeCanvas } from '@/components/graph/CytoscapeCanvas';
import type { CytoscapeLayoutName, SelectedNodeDetail, SubgraphEdge, SubgraphNode } from '@/types/graph';

// Mock fallback subgraph when database is empty
const DEMO_EXPLORER_NODES: SubgraphNode[] = [
  {
    id: 'snomed:233604007',
    name: 'Bacterial Pneumonia',
    label: 'Disease',
    canonical_id: 'SNOMED:233604007',
    confidence_score: 0.98,
    provenance_offsets: [102, 121],
    properties: { icd10: 'J15.9', severity: 'acute' },
  },
  {
    id: 'snomed:49727002',
    name: 'Productive Cough',
    label: 'Symptom',
    canonical_id: 'SNOMED:49727002',
    confidence_score: 0.94,
    provenance_offsets: [36, 52],
    properties: { duration: 'persistent' },
  },
  {
    id: 'snomed:386661006',
    name: 'Fever 39.1C',
    label: 'Symptom',
    canonical_id: 'SNOMED:386661006',
    confidence_score: 0.99,
    provenance_offsets: [54, 65],
    properties: { temperature_c: 39.1 },
  },
  {
    id: 'rxnorm:20481',
    name: 'Ceftriaxone',
    label: 'Drug',
    canonical_id: 'RxNorm:20481',
    confidence_score: 0.97,
    provenance_offsets: [210, 221],
    properties: { dosage: '1g IV daily' },
  },
  {
    id: 'rxnorm:18631',
    name: 'Azithromycin',
    label: 'Drug',
    canonical_id: 'RxNorm:18631',
    confidence_score: 0.96,
    provenance_offsets: [238, 250],
    properties: { dosage: '500mg PO daily' },
  },
  {
    id: 'snomed:168731009',
    name: 'Chest Radiograph',
    label: 'Procedure',
    canonical_id: 'SNOMED:168731009',
    confidence_score: 0.95,
    provenance_offsets: [90, 106],
    properties: { modality: 'X-Ray' },
  },
];

const DEMO_EXPLORER_EDGES: SubgraphEdge[] = [
  {
    source: 'snomed:233604007',
    target: 'snomed:49727002',
    relation_type: 'MANIFESTATION_OF',
    confidence: 0.95,
    provenance_offsets: null,
  },
  {
    source: 'snomed:233604007',
    target: 'snomed:386661006',
    relation_type: 'MANIFESTATION_OF',
    confidence: 0.99,
    provenance_offsets: null,
  },
  {
    source: 'rxnorm:20481',
    target: 'snomed:233604007',
    relation_type: 'TREATS',
    confidence: 0.98,
    provenance_offsets: null,
  },
  {
    source: 'rxnorm:18631',
    target: 'snomed:233604007',
    relation_type: 'TREATS',
    confidence: 0.96,
    provenance_offsets: null,
  },
  {
    source: 'snomed:168731009',
    target: 'snomed:233604007',
    relation_type: 'DIAGNOSES',
    confidence: 0.94,
    provenance_offsets: null,
  },
];

export default function ExplorerPage() {
  return (
    <Suspense fallback={<div className="p-8 text-xs text-slate-400">Loading Graph Explorer...</div>}>
      <ExplorerContent />
    </Suspense>
  );
}

function ExplorerContent() {
  const searchParams = useSearchParams();
  const initialDocId = searchParams.get('doc_id') || '';

  const { tenantId } = useAuthStore();
  const [docIdInput, setDocIdInput] = useState(initialDocId);
  const [searchDocId, setSearchDocId] = useState<string | undefined>(initialDocId || undefined);
  const [activeLayout, setActiveLayout] = useState<CytoscapeLayoutName>('cose');
  const [selectedNode, setSelectedNode] = useState<SelectedNodeDetail | null>(null);

  useEffect(() => {
    if (initialDocId) {
      setDocIdInput(initialDocId);
      setSearchDocId(initialDocId);
    }
  }, [initialDocId]);

  // Fetch Graph Stats strictly isolated by active tenant
  const { data: stats } = useQuery({
    queryKey: ['graph-stats', tenantId],
    queryFn: () => graphApi.getStats(tenantId),
  });

  // Fetch Subgraph strictly isolated by active tenant
  const { data: subgraph, isFetching, isError, error, refetch } = useQuery({
    queryKey: ['subgraph', tenantId, searchDocId],
    queryFn: () => graphApi.getSubgraph(searchDocId, { tenantId, limit: 60 }),
    retry: false,
  });

  const handleFetchGraph = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    setSearchDocId(docIdInput.trim() || undefined);
    refetch();
  };

  const handleReset = () => {
    setDocIdInput('');
    setSearchDocId(undefined);
  };

  const handleZoomIn = () => {
    if (typeof window !== 'undefined' && (window as any).state?.cy) {
      const cy = (window as any).state.cy;
      cy.zoom(cy.zoom() * 1.25);
    }
  };

  const handleZoomOut = () => {
    if (typeof window !== 'undefined' && (window as any).state?.cy) {
      const cy = (window as any).state.cy;
      cy.zoom(cy.zoom() * 0.8);
    }
  };

  const handleFit = () => {
    if (typeof window !== 'undefined' && (window as any).state?.cy) {
      (window as any).state.cy.fit();
    }
  };

  const handleResetGraph = () => {
    if (typeof window !== 'undefined' && (window as any).state?.cy) {
      (window as any).state.cy.reset();
    }
  };

  // Determine active nodes & edges without leaking across tenants
  const nodes = subgraph ? subgraph.nodes : (searchDocId ? [] : DEMO_EXPLORER_NODES);
  const edges = subgraph ? subgraph.edges : (searchDocId ? [] : DEMO_EXPLORER_EDGES);

  return (
    <div className="space-y-4 max-w-7xl mx-auto h-[calc(100vh-8rem)] flex flex-col">
      {/* Explorer Controls Bar */}
      <div className="bg-slate-900 border border-slate-800 p-3 rounded-xl flex flex-wrap items-center justify-between gap-3 shrink-0">
        <form onSubmit={handleFetchGraph} className="flex items-center space-x-2 flex-1 max-w-md">
          <div className="relative flex-1">
            <Search className="w-4 h-4 absolute left-3 top-2.5 text-slate-400" />
            <input
              id="graph-doc-id"
              data-testid="graph-doc-id"
              type="text"
              value={docIdInput}
              onChange={(e) => setDocIdInput(e.target.value)}
              placeholder="Search or enter Document ID (e.g. DOC-001)..."
              className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-9 pr-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-sky-500 font-mono"
            />
          </div>
          <button
            id="btn-fetch-graph"
            data-testid="btn-fetch-graph"
            type="submit"
            className="px-3.5 py-1.5 bg-sky-700 hover:bg-sky-600 text-white rounded-lg text-xs font-semibold transition cursor-pointer"
          >
            Fetch Subgraph
          </button>
          {searchDocId && (
            <button
              type="button"
              onClick={handleReset}
              className="p-1.5 text-slate-400 hover:text-slate-200 cursor-pointer"
              title="Reset query"
            >
              <RotateCcw className="w-4 h-4" />
            </button>
          )}
        </form>

        {/* Legend */}
        <div className="graph-legend flex items-center space-x-3 text-xs bg-slate-950/70 border border-slate-800/80 px-3 py-1.5 rounded-lg">
          <span className="flex items-center space-x-1.5 text-rose-400 text-[11px]">
            <span className="w-2.5 h-2.5 rounded-full bg-rose-500"></span>
            <span>Disease</span>
          </span>
          <span className="flex items-center space-x-1.5 text-amber-400 text-[11px]">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-500"></span>
            <span>Symptom</span>
          </span>
          <span className="flex items-center space-x-1.5 text-emerald-400 text-[11px]">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-500"></span>
            <span>Drug</span>
          </span>
          <span className="flex items-center space-x-1.5 text-blue-400 text-[11px]">
            <span className="w-2.5 h-2.5 rounded-full bg-blue-500"></span>
            <span>Procedure</span>
          </span>
        </div>

        {/* Layout Switcher & Zoom Controls */}
        <div className="flex items-center space-x-2">
          {/* Zoom & Viewport Buttons */}
          <div className="flex items-center space-x-1 bg-slate-950/80 p-1 rounded-lg border border-slate-800 text-slate-300">
            <button
              id="graph-btn-zoom-in"
              onClick={handleZoomIn}
              title="Zoom In"
              className="p-1 hover:text-sky-400 hover:bg-slate-800 rounded transition cursor-pointer"
            >
              <ZoomIn className="w-4 h-4" />
            </button>
            <button
              id="graph-btn-zoom-out"
              onClick={handleZoomOut}
              title="Zoom Out"
              className="p-1 hover:text-sky-400 hover:bg-slate-800 rounded transition cursor-pointer"
            >
              <ZoomOut className="w-4 h-4" />
            </button>
            <button
              id="graph-btn-fit"
              onClick={handleFit}
              title="Fit to Screen"
              className="p-1 hover:text-sky-400 hover:bg-slate-800 rounded transition cursor-pointer"
            >
              <Maximize2 className="w-4 h-4" />
            </button>
            <button
              id="graph-btn-reset"
              onClick={handleResetGraph}
              title="Reset View"
              className="p-1 hover:text-sky-400 hover:bg-slate-800 rounded transition cursor-pointer"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
          </div>

          {/* Layout Selector */}
          <div className="flex items-center space-x-1 text-xs">
            {(['cose', 'breadthfirst', 'circle'] as const).map((l) => (
              <button
                key={l}
                onClick={() => setActiveLayout(l)}
                className={`px-2.5 py-1 rounded-md font-mono text-[10px] uppercase transition cursor-pointer ${
                  activeLayout === l
                    ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40'
                    : 'bg-slate-950 border border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                {l}
              </button>
            ))}
          </div>
        </div>
      </div>

      {isError && (
        <div
          id="graph-status-banner"
          className="p-3 bg-rose-950/80 border border-rose-800 text-rose-300 text-xs rounded-xl flex items-center justify-between shadow-lg"
        >
          <span>
            {error instanceof Error
              ? error.message
              : `Document ${searchDocId || ''} not found in Knowledge Graph (404)`}
          </span>
          <button
            onClick={() => refetch()}
            className="text-xs text-rose-400 hover:text-rose-200 underline font-medium cursor-pointer"
          >
            Retry
          </button>
        </div>
      )}

      {/* Main Canvas & Inspector Area */}
      <div className="flex-1 relative flex overflow-hidden rounded-xl border border-slate-800 shadow-2xl">
        <CytoscapeCanvas
          nodes={nodes}
          edges={edges}
          layout={activeLayout}
          onSelectNode={setSelectedNode}
          selectedNodeId={selectedNode?.id}
          className="w-full h-full min-h-[450px]"
        />

        {/* Inspector Card / Drawer */}
        <aside
          id="graph-inspector-card"
          className="w-80 bg-slate-900/95 border-l border-slate-800 flex flex-col justify-between shrink-0 z-10"
        >
          <div className="p-4 border-b border-slate-800 flex items-center justify-between">
            <div className="flex items-center space-x-2">
              <Info className="w-4 h-4 text-sky-400" />
              <h3 className="font-semibold text-xs text-slate-200">Concept Inspector</h3>
            </div>
            {selectedNode && (
              <button
                id="btn-clear-inspector"
                onClick={() => setSelectedNode(null)}
                className="text-xs text-slate-400 hover:text-rose-400 flex items-center space-x-1 cursor-pointer"
                title="Clear selected concept"
              >
                <X className="w-3.5 h-3.5" />
                <span>Clear</span>
              </button>
            )}
          </div>

          <div className="flex-1 overflow-y-auto p-4 text-xs">
            {!selectedNode ? (
              <div id="graph-inspector-empty" className="h-full flex flex-col items-center justify-center text-center text-slate-400 space-y-2 py-12">
                <Network className="w-8 h-8 text-slate-400" />
                <p className="text-xs">No concept selected.</p>
                <p className="text-[11px] text-slate-400 max-w-xs">
                  Click any node in the knowledge graph to inspect its clinical ontology mappings, confidence, and attributes.
                </p>
              </div>
            ) : (
              <div id="graph-node-detail" className="space-y-4">
                <div>
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-sky-950 text-sky-400 border border-sky-800 uppercase">
                    {selectedNode.label}
                  </span>
                  <h4 className="text-sm font-bold text-slate-100 mt-2">
                    {selectedNode.name}
                  </h4>
                  <div className="font-mono text-[11px] text-slate-400 mt-0.5">
                    Concept Node ID: {selectedNode.id}
                  </div>
                </div>

                <div className="bg-slate-950 p-3 rounded-lg border border-slate-800/80 space-y-1.5 font-mono text-[11px]">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Canonical ID:</span>
                    <span className="text-emerald-400 font-semibold">
                      {selectedNode.canonical_id || 'Pending Adjudication'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Confidence:</span>
                    <span className="text-sky-400 font-semibold">
                      {Math.round(selectedNode.confidence_score * 100)}%
                    </span>
                  </div>
                  {selectedNode.provenance_offsets && (
                    <div className="flex justify-between">
                      <span className="text-slate-400">Provenance Offsets:</span>
                      <span className="text-slate-300">
                        [{selectedNode.provenance_offsets.join(', ')}]
                      </span>
                    </div>
                  )}
                </div>

                {selectedNode.properties && Object.keys(selectedNode.properties).length > 0 && (
                  <div className="space-y-1.5">
                    <span className="text-[11px] font-semibold text-slate-300 uppercase tracking-wider">
                      Concept Properties
                    </span>
                    <pre className="p-3 bg-slate-950 rounded-lg border border-slate-800 text-[10px] font-mono text-slate-300 overflow-x-auto leading-relaxed">
                      {JSON.stringify(selectedNode.properties, null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
