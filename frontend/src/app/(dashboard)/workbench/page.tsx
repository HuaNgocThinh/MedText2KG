'use client';

import React, { useState } from 'react';
import { useRouter } from 'next/navigation';
import { useMutation } from '@tanstack/react-query';
import {
  FileText,
  Play,
  CheckCircle2,
  AlertTriangle,
  ShieldCheck,
  Database,
  Tag,
  ArrowRight,
  Eye,
  Trash2,
  ExternalLink,
  Sparkles,
  Loader2,
  RotateCcw,
} from 'lucide-react';
import { pipelineApi } from '@/services/api-client';
import { SAMPLE_CASES, type PipelineProcessResponse } from '@/types/workbench';
import { CytoscapeCanvas } from '@/components/graph/CytoscapeCanvas';
import { NodeInspectorDrawer } from '@/components/graph/NodeInspectorDrawer';
import type { SelectedNodeDetail, SubgraphEdge, SubgraphNode } from '@/types/graph';

export default function WorkbenchPage() {
  const router = useRouter();
  const [selectedCaseId, setSelectedCaseId] = useState(SAMPLE_CASES[0].id);
  const [docId, setDocId] = useState(SAMPLE_CASES[0].docId || 'DOC-BRONCHITIS-001');
  const [lastProcessedDocId, setLastProcessedDocId] = useState<string | null>(null);
  const [narrativeText, setNarrativeText] = useState(SAMPLE_CASES[0].text);
  const [enableDeid, setEnableDeid] = useState(true);
  const [persistToGraph, setPersistToGraph] = useState(true);
  const [activeTab, setActiveTab] = useState<'entities' | 'relations' | 'graph'>('entities');
  const [selectedNode, setSelectedNode] = useState<SelectedNodeDetail | null>(null);

  const processMutation = useMutation<PipelineProcessResponse, Error, void>({
    mutationFn: () =>
      pipelineApi.process({
        text: narrativeText,
        document_id: docId || `doc-${Date.now()}`,
        enable_deid: enableDeid,
        persist_to_graph: persistToGraph,
      }),
    onSuccess: (res) => {
      setLastProcessedDocId(res.document_id);
    },
  });

  const handleCaseChange = (caseId: string) => {
    setSelectedCaseId(caseId);
    const target = SAMPLE_CASES.find((c) => c.id === caseId);
    if (target) {
      setNarrativeText(target.text);
      setDocId(target.docId || `DOC-${target.id.toUpperCase()}`);
    }
  };

  const handleProcess = (e: React.FormEvent) => {
    e.preventDefault();
    processMutation.mutate();
  };

  const handleClear = () => {
    setNarrativeText('');
    setDocId('');
    setLastProcessedDocId(null);
    processMutation.reset();
  };

  const handleViewInGraph = () => {
    const targetId = lastProcessedDocId || docId;
    if (targetId) {
      router.push(`/explorer?doc_id=${encodeURIComponent(targetId)}`);
    }
  };

  const result = processMutation.data;
  const isCompleted = processMutation.isSuccess && !!result;
  const entities = result?.entities || result?.nodes || [];
  const relations = result?.relations || result?.edges || [];

  const graphNodes: SubgraphNode[] =
    entities.map((n) => ({
      id: n.id,
      name: n.name,
      label: n.label,
      canonical_id: n.canonical_id,
      confidence_score: n.confidence_score,
      provenance_offsets: n.provenance_offsets,
      properties: n.properties || {},
    }));

  const graphEdges: SubgraphEdge[] =
    relations.map((e) => ({
      source: e.source_id,
      target: e.target_id,
      relation_type: e.relation_type,
      confidence: e.confidence,
      provenance_offsets: e.provenance_offsets,
    }));

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {/* Toast Alert on API Error */}
      {processMutation.isError && (
        <div
          role="alert"
          className="toast error p-4 rounded-xl bg-rose-950/80 border border-rose-700 text-rose-200 text-xs shadow-lg flex items-start space-x-3"
        >
          <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
          <div className="flex-1">
            <div className="font-semibold text-rose-100">Pipeline Execution Failed</div>
            <div className="text-rose-300 mt-0.5 leading-relaxed">
              Pipeline execution failed: {processMutation.error.message || 'Unauthorized or server error'}
            </div>
          </div>
          <button
            onClick={() => processMutation.reset()}
            className="text-rose-400 hover:text-rose-200 text-xs font-mono"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Page Header */}
      <div className="pb-4 border-b border-slate-800">
        <h1 className="text-xl font-bold text-slate-100 flex items-center space-x-2">
          <FileText className="w-5 h-5 text-sky-400" />
          <span>Clinical Extraction Workbench</span>
        </h1>
        <p className="text-xs text-slate-400 mt-1">
          Transform unstructured clinical narratives into verified ontology-mapped knowledge graphs.
        </p>
      </div>

      {/* Main Grid: Input Form & Results */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Narrative Input & Pipeline Controls */}
        <div className="lg:col-span-5 space-y-4">
          <form onSubmit={handleProcess} className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4 shadow-lg">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="narrative-input" className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Clinical Narrative Input
              </label>
              <div className="flex items-center space-x-3 text-xs">
                {/* Clinical Preset Selector */}
                <div className="flex items-center space-x-1.5">
                  <label htmlFor="narrative-presets" className="text-slate-400 text-[11px]">Preset:</label>
                  <select
                    id="narrative-presets"
                    data-testid="narrative-presets"
                    value={selectedCaseId}
                    onChange={(e) => handleCaseChange(e.target.value)}
                    className="bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1 text-slate-200 text-xs focus:outline-none focus:border-sky-500 font-medium cursor-pointer max-w-[180px] sm:max-w-[220px] truncate"
                  >
                    {SAMPLE_CASES.map((c) => (
                      <option key={c.id} value={c.id} className="bg-slate-900 text-slate-200">
                        {c.title} ({c.specialty})
                      </option>
                    ))}
                  </select>
                </div>
                <span id="char-counter" className="text-[11px] font-mono text-slate-400 shrink-0">
                  {narrativeText.length.toLocaleString()} / 10,000
                </span>
              </div>
            </div>

            {/* Document ID Input */}
            <div className="space-y-1">
              <label htmlFor="doc-id-input" className="text-[11px] text-slate-400 font-medium">
                Document Identifier
              </label>
              <input
                id="doc-id-input"
                type="text"
                value={docId}
                onChange={(e) => setDocId(e.target.value)}
                placeholder="DOC-001"
                className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-sky-500"
              />
            </div>

            <textarea
              id="narrative-input"
              data-testid="narrative-input"
              rows={8}
              value={narrativeText}
              onChange={(e) => setNarrativeText(e.target.value)}
              placeholder="Paste clinical note, discharge summary, or electronic health record..."
              className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs leading-relaxed text-slate-200 focus:outline-none focus:border-sky-500 font-sans"
              required
            />

            {/* Pipeline Execution Toggles */}
            <div className="grid grid-cols-2 gap-3 pt-1">
              <label className="flex items-center space-x-2 text-xs text-slate-300 p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/80 cursor-pointer">
                <input
                  id="chk-deid"
                  type="checkbox"
                  checked={enableDeid}
                  onChange={(e) => setEnableDeid(e.target.checked)}
                  className="rounded border-slate-700 text-sky-600 focus:ring-sky-500 bg-slate-900"
                />
                <ShieldCheck className="w-3.5 h-3.5 text-sky-400 shrink-0" />
                <span className="text-[11px]">HIPAA Safe Harbor De-ID</span>
              </label>

              <label className="flex items-center space-x-2 text-xs text-slate-300 p-2.5 rounded-lg bg-slate-950/60 border border-slate-800/80 cursor-pointer">
                <input
                  id="chk-persist"
                  type="checkbox"
                  checked={persistToGraph}
                  onChange={(e) => setPersistToGraph(e.target.checked)}
                  className="rounded border-slate-700 text-sky-600 focus:ring-sky-500 bg-slate-900"
                />
                <Database className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                <span className="text-[11px]">Commit to Neo4j Graph</span>
              </label>
            </div>

            {/* Action Buttons */}
            <div className="flex items-center space-x-3 pt-1">
              <button
                id="btn-process-narrative"
                type="submit"
                disabled={processMutation.isPending || !narrativeText.trim()}
                className="w-4/5 py-2.5 px-4 bg-sky-700 hover:bg-sky-600 disabled:bg-slate-800 text-white rounded-lg font-semibold text-xs shadow transition flex items-center justify-center space-x-2 cursor-pointer disabled:cursor-not-allowed"
              >
                {processMutation.isPending ? (
                  <Loader2 id="process-spinner" className="w-4 h-4 animate-spin" />
                ) : (
                  <Play className="w-3.5 h-3.5" />
                )}
                <span>
                  {processMutation.isPending
                    ? 'Extracting Graph IR & Resolving Ontologies...'
                    : 'Execute Clinical Pipeline'}
                </span>
              </button>

              <button
                id="btn-clear-narrative"
                type="button"
                onClick={handleClear}
                title="Clear input and reset extraction state"
                className="w-1/5 py-2.5 px-3 bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-slate-100 rounded-lg text-xs font-medium transition flex items-center justify-center space-x-1.5 cursor-pointer border border-slate-700/60"
              >
                <RotateCcw className="w-3.5 h-3.5 text-slate-400" />
                <span>Reset</span>
              </button>
            </div>

            {/* Pipeline Status Indicator */}
            <div className="flex items-center justify-between pt-1 text-xs">
              <span className="text-slate-400">Status:</span>
              <span
                id="pipeline-status-text"
                className={`font-mono font-medium ${
                  processMutation.isPending
                    ? 'text-sky-400 animate-pulse'
                    : isCompleted
                    ? 'text-emerald-400'
                    : processMutation.isError
                    ? 'text-rose-400'
                    : 'text-slate-400'
                }`}
              >
                {processMutation.isPending
                  ? 'Processing Narrative...'
                  : isCompleted
                  ? 'Pipeline Execution Completed Successfully'
                  : processMutation.isError
                  ? 'Pipeline Execution Failed'
                  : 'Idle - Ready for Narrative'}
              </span>
            </div>
          </form>

          {/* Latency & De-ID Summary */}
          {result && (
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 text-xs space-y-3">
              <div className="font-semibold text-slate-300 flex items-center space-x-1.5">
                <Sparkles className="w-4 h-4 text-sky-400" />
                <span>Execution Performance</span>
              </div>
              <div className="grid grid-cols-3 gap-2 text-center">
                <div className="p-2 bg-slate-950 rounded-lg border border-slate-800/60">
                  <div className="text-[10px] text-slate-400">Duration</div>
                  <div className="font-mono text-sky-400 font-semibold mt-0.5">
                    {result.duration_ms ? `${Math.round(result.duration_ms)}ms` : '< 50ms'}
                  </div>
                </div>
                <div className="p-2 bg-slate-950 rounded-lg border border-slate-800/60">
                  <div className="text-[10px] text-slate-400">Mean Confidence</div>
                  <div className="font-mono text-emerald-400 font-semibold mt-0.5">
                    {Math.round((result.confidence_summary?.mean_confidence ?? 0.95) * 100)}%
                  </div>
                </div>
                <div className="p-2 bg-slate-950 rounded-lg border border-slate-800/60">
                  <div className="text-[10px] text-slate-400">Neo4j Status</div>
                  <div className="font-mono text-slate-200 font-semibold mt-0.5 uppercase text-[10px]">
                    {result.neo4j_status || 'COMMITTED'}
                  </div>
                </div>
              </div>

              {result.deidentified_text && enableDeid && (
                <div className="space-y-1 pt-1">
                  <span className="text-[11px] text-slate-400">Sanitized De-identified Narrative:</span>
                  <div className="p-2.5 bg-slate-950 rounded-lg border border-slate-800/80 font-mono text-[11px] text-slate-300 max-h-28 overflow-y-auto">
                    {result.deidentified_text}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right Column: Extracted Entities, Relations, and Graph Visualizer */}
        <div className="lg:col-span-7 space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4 shadow-lg min-h-[550px] flex flex-col">
            {/* View Tabs & View in Graph Action */}
            <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3 border-b border-slate-800 pb-3">
              <div className="flex space-x-2">
                <button
                  type="button"
                  onClick={() => setActiveTab('entities')}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
                    activeTab === 'entities'
                      ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Extracted Entities ({result?.nodes?.length ?? 0})
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab('relations')}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition cursor-pointer ${
                    activeTab === 'relations'
                      ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Clinical Relations ({result?.edges?.length ?? 0})
                </button>
                <button
                  type="button"
                  onClick={() => setActiveTab('graph')}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium transition flex items-center space-x-1.5 cursor-pointer ${
                    activeTab === 'graph'
                      ? 'bg-sky-500/20 text-sky-300 border border-sky-500/40'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Eye className="w-3.5 h-3.5" />
                  <span>Graph Topology</span>
                </button>
              </div>

              <div className="flex items-center space-x-3">
                {result && (
                  <span className="text-[11px] font-mono text-slate-400">
                    Doc ID: {result.document_id}
                  </span>
                )}
                <button
                  id="btn-view-in-graph"
                  type="button"
                  disabled={!isCompleted}
                  onClick={handleViewInGraph}
                  className="px-3 py-1.5 bg-sky-600/20 hover:bg-sky-600/30 text-sky-300 border border-sky-500/30 disabled:border-slate-800 disabled:text-slate-400 disabled:bg-slate-900 rounded-lg text-xs font-medium transition flex items-center space-x-1.5 cursor-pointer disabled:cursor-not-allowed"
                >
                  <ExternalLink className="w-3.5 h-3.5" />
                  <span>View in Graph Explorer</span>
                </button>
              </div>
            </div>

            {/* Tab 1: Entities Table */}
            <div className={activeTab === 'entities' ? 'flex-1 overflow-y-auto' : 'hidden'}>
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                    <th className="py-2.5 px-3">Type</th>
                    <th className="py-2.5 px-3">Clinical Mention</th>
                    <th className="py-2.5 px-3">Canonical Concept</th>
                    <th className="py-2.5 px-3 text-right">Confidence</th>
                  </tr>
                </thead>
                <tbody id="entities-tbody" className="divide-y divide-slate-800/60 font-sans">
                  {!result || entities.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="py-12 text-center text-slate-400">
                        No entities extracted yet. Select a preset and execute clinical pipeline.
                      </td>
                    </tr>
                  ) : (
                    entities.map((node) => {
                      const confPct = Math.round(node.confidence_score * 100);
                      return (
                        <tr
                          key={node.id}
                          onClick={() => {
                            setSelectedNode({
                              id: node.id,
                              name: node.name,
                              label: node.label,
                              canonical_id: node.canonical_id,
                              confidence_score: node.confidence_score,
                              provenance_offsets: node.provenance_offsets,
                              properties: node.properties || {},
                            });
                            setActiveTab('graph');
                          }}
                          className="hover:bg-slate-800/40 cursor-pointer transition"
                        >
                          <td className="py-2.5 px-3">
                            <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-sky-950 text-sky-400 border border-sky-800">
                              {node.label}
                            </span>
                          </td>
                          <td className="py-2.5 px-3 font-medium text-slate-200">
                            {node.name}
                          </td>
                          <td className="py-2.5 px-3 font-mono text-[11px] text-slate-400">
                            {node.canonical_id || (
                              <span className="text-amber-500/80">Pending Adjudication</span>
                            )}
                          </td>
                          <td className="py-2.5 px-3 text-right font-mono">
                            <span
                              className={`px-1.5 py-0.5 rounded text-[10px] ${
                                confPct >= 85
                                  ? 'text-emerald-400 bg-emerald-950/60 border border-emerald-900'
                                  : 'text-amber-400 bg-amber-950/60 border border-amber-900'
                              }`}
                            >
                              {confPct}%
                            </span>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>

            {/* Tab 2: Relations Table */}
            <div className={activeTab === 'relations' ? 'flex-1 overflow-y-auto' : 'hidden'}>
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
                    <th className="py-2.5 px-3">Source Concept</th>
                    <th className="py-2.5 px-3 text-center">Relationship</th>
                    <th className="py-2.5 px-3">Target Concept</th>
                    <th className="py-2.5 px-3 text-right">Confidence</th>
                  </tr>
                </thead>
                <tbody id="relations-tbody" className="divide-y divide-slate-800/60">
                  {!result || relations.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="py-12 text-center text-slate-400">
                        No clinical relations available yet.
                      </td>
                    </tr>
                  ) : (
                    relations.map((edge, idx) => (
                      <tr key={idx} className="hover:bg-slate-800/40">
                        <td className="py-2.5 px-3 font-mono text-sky-300">{edge.source_id}</td>
                        <td className="py-2.5 px-3 text-center">
                          <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-purple-950 text-purple-300 border border-purple-800">
                            {edge.relation_type}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 font-mono text-emerald-300">{edge.target_id}</td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-400">
                          {Math.round(edge.confidence * 100)}%
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>

            {/* Tab 3: Interactive Cytoscape Visualizer */}
            {activeTab === 'graph' && (
              <div className="flex-1 relative flex overflow-hidden rounded-lg border border-slate-800">
                <CytoscapeCanvas
                  nodes={graphNodes}
                  edges={graphEdges}
                  layout="grid"
                  onSelectNode={setSelectedNode}
                  selectedNodeId={selectedNode?.id}
                  className="w-full h-full min-h-[440px]"
                />
                {selectedNode && (
                  <NodeInspectorDrawer
                    node={selectedNode}
                    onClose={() => setSelectedNode(null)}
                  />
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
