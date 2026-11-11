'use client';

import React, { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import {
  Sparkles,
  Bot,
  Terminal,
  Network,
  RotateCcw,
  Copy,
  Check,
  ChevronDown,
  ChevronUp,
  AlertTriangle,
  ZoomIn,
  ZoomOut,
  Maximize2,
  BookOpen,
  ShieldCheck,
  Activity,
} from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import { ragApi, type RAGQueryResponse } from '@/services/api-client';
import { CytoscapeCanvas } from '@/components/graph/CytoscapeCanvas';
import type { SubgraphEdge, SubgraphNode } from '@/types/graph';

const CLINICAL_PRESETS = [
  {
    id: 'preset-1',
    label: 'Contraindications: Acute Bronchitis',
    query: 'What medications are contraindicated with Acute Bronchitis?',
  },
  {
    id: 'preset-2',
    label: 'Associated Symptoms: Pneumonia',
    query: 'What symptoms are associated with Pneumonia?',
  },
  {
    id: 'preset-3',
    label: 'Treatments: Type 2 Diabetes',
    query: 'Which treatments are used for Type 2 Diabetes?',
  },
  {
    id: 'preset-4',
    label: 'Patient Cohort: Pneumonia & Fatigue',
    query: 'Find patients diagnosed with Pneumonia having severe fatigue',
  },
];

export default function ClinicalGraphRAGPage() {
  const { tenantId } = useAuthStore();
  const [queryText, setQueryText] = useState(CLINICAL_PRESETS[0].query);
  const [selectedPresetId, setSelectedPresetId] = useState(CLINICAL_PRESETS[0].id);
  const [maxHops, setMaxHops] = useState<number>(1);
  const [isCypherExpanded, setIsCypherExpanded] = useState<boolean>(true);
  const [isCopied, setIsCopied] = useState<boolean>(false);

  // Fallback demo graph when empty
  const [activeResult, setActiveResult] = useState<RAGQueryResponse | null>(null);

  const ragMutation = useMutation({
    mutationFn: (text: string) =>
      ragApi.query(
        {
          query: text,
          max_hops: maxHops,
          include_subgraph: true,
        },
        tenantId || 'tenant_hospital_a'
      ),
    onSuccess: (data) => {
      setActiveResult(data);
    },
    onError: () => {
      setActiveResult(null);
    },
  });

  const handlePresetChange = (presetId: string) => {
    setSelectedPresetId(presetId);
    const found = CLINICAL_PRESETS.find((p) => p.id === presetId);
    if (found) {
      setQueryText(found.query);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!queryText.trim()) return;
    ragMutation.mutate(queryText.trim());
  };

  const handleClear = () => {
    setQueryText('');
    setSelectedPresetId('');
    setActiveResult(null);
    ragMutation.reset();
  };

  const handleCopyCypher = () => {
    if (!activeResult?.cypher_query) return;
    navigator.clipboard.writeText(activeResult.cypher_query);
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 2000);
  };

  const nodes: readonly SubgraphNode[] = activeResult?.evidence_graph?.nodes || [];
  const edges: readonly SubgraphEdge[] = activeResult?.evidence_graph?.edges || [];

  const isSecurityViolation =
    ragMutation.isError &&
    ((ragMutation.error as unknown as { status?: number })?.status === 422 ||
      (ragMutation.error as unknown as { code?: string })?.code === 'UNSAFE_PROMPT_INJECTION' ||
      (ragMutation.error as unknown as { code?: string })?.code === 'UNSAFE_CYPHER' ||
      /security violation|prohibited|injection|mutating keyword|statement chaining/i.test(
        ragMutation.error?.message || ''
      ));

  return (
    <div className="space-y-6 pb-12">
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-4 border-b border-slate-800">
        <div>
          <div className="flex items-center space-x-2.5">
            <div className="p-2 rounded-lg bg-sky-500/10 border border-sky-500/20 text-sky-400">
              <Sparkles className="w-5 h-5" />
            </div>
            <h1 className="text-xl font-bold text-slate-100">Clinical GraphRAG Assistant</h1>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Active Clinical Knowledge Retrieval, Safe Text2Cypher Engine & Grounded Evidence Graph.
          </p>
        </div>
        <div className="flex items-center space-x-2">
          <span className="inline-flex items-center px-2.5 py-1 rounded-md text-[11px] font-medium bg-slate-900 border border-slate-800 text-sky-400 font-mono">
            Tenant: {tenantId || 'tenant_hospital_a'}
          </span>
          <span className="inline-flex items-center px-2.5 py-1 rounded-md text-[11px] font-medium bg-emerald-950/70 border border-emerald-800 text-emerald-400">
            <ShieldCheck className="w-3.5 h-3.5 mr-1" />
            Zero Mutation & Zero PHI
          </span>
        </div>
      </div>

      {/* Query Form */}
      <form onSubmit={handleSubmit} className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label htmlFor="rag-query-input" className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center space-x-1.5">
            <Bot className="w-4 h-4 text-sky-400" />
            <span>Clinical Knowledge Question</span>
          </label>
          <div className="flex flex-wrap items-center gap-3 text-xs">
            {/* Presets dropdown */}
            <div className="flex items-center space-x-1.5">
              <label htmlFor="rag-presets-select" className="text-slate-400 text-[11px]">Preset:</label>
              <select
                id="rag-presets-select"
                data-testid="rag-presets-select"
                value={selectedPresetId}
                onChange={(e) => handlePresetChange(e.target.value)}
                className="bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1 text-slate-200 text-xs focus:outline-none focus:border-sky-500 cursor-pointer max-w-[220px] sm:max-w-[260px] truncate"
              >
                <option value="">Custom Clinical Query</option>
                {CLINICAL_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>

            {/* Hop selector */}
            <div className="flex items-center space-x-1.5">
              <label htmlFor="rag-hops-select" className="text-slate-400 text-[11px]">Depth:</label>
              <select
                id="rag-hops-select"
                data-testid="rag-hops-select"
                value={maxHops}
                onChange={(e) => setMaxHops(Number(e.target.value))}
                className="bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1 text-slate-200 text-xs focus:outline-none focus:border-sky-500 cursor-pointer"
              >
                <option value={1}>1-Hop (Direct)</option>
                <option value={2}>2-Hop (Expanded)</option>
              </select>
            </div>
          </div>
        </div>

        {/* Textarea */}
        <textarea
          id="rag-query-input"
          data-testid="rag-query-input"
          rows={3}
          value={queryText}
          onChange={(e) => setQueryText(e.target.value)}
          placeholder="Ask a clinical question or describe patient symptoms/conditions..."
          className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-sky-500 focus:ring-1 focus:ring-sky-500 font-sans"
        />

        {/* Action Buttons: 80% / 20% visual hierarchy */}
        <div className="flex flex-col sm:flex-row items-center gap-3 pt-1">
          <button
            type="submit"
            id="btn-rag-submit"
            data-testid="btn-rag-submit"
            disabled={ragMutation.isPending || !queryText.trim()}
            className="w-full sm:flex-[4] flex items-center justify-center space-x-2 px-5 py-2.5 bg-sky-600 hover:bg-sky-500 disabled:bg-slate-800 disabled:text-slate-600 text-white rounded-lg text-sm font-semibold tracking-wide transition shadow-md shadow-sky-950/40 cursor-pointer disabled:cursor-not-allowed"
          >
            {ragMutation.isPending ? (
              <>
                <Activity id="rag-spinner" className="w-4 h-4 animate-spin text-white" />
                <span>Translating & Retrieving...</span>
              </>
            ) : (
              <>
                <Sparkles className="w-4 h-4" />
                <span>Ask Clinical Assistant</span>
              </>
            )}
          </button>

          <button
            type="button"
            id="btn-rag-clear"
            data-testid="btn-rag-clear"
            onClick={handleClear}
            disabled={ragMutation.isPending || !queryText}
            className="w-full sm:flex-1 flex items-center justify-center space-x-1.5 px-4 py-2.5 bg-slate-950 hover:bg-slate-800 border border-slate-800 disabled:opacity-50 text-slate-300 rounded-lg text-sm font-medium transition cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Clear</span>
          </button>
        </div>
      </form>

      {/* Error / Security Alert Banner */}
      {ragMutation.isError && (
        <div
          id={isSecurityViolation ? 'rag-security-banner' : 'rag-error-banner'}
          data-testid={isSecurityViolation ? 'rag-security-banner' : 'rag-error-banner'}
          role="alert"
          className="p-4 rounded-xl bg-rose-950/90 border border-rose-600 text-rose-200 text-xs shadow-xl flex items-start space-x-3.5 animate-in fade-in duration-200"
        >
          <div className="p-2 rounded-lg bg-rose-900/60 border border-rose-700/60 text-rose-400 shrink-0 mt-0.5">
            <AlertTriangle className="w-5 h-5 text-rose-400" />
          </div>
          <div className="flex-1">
            <div className="font-bold text-sm text-rose-100 flex items-center space-x-2">
              <span>{isSecurityViolation ? 'Security Violation Blocked' : 'GraphRAG Execution Blocked'}</span>
              <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-rose-900 text-rose-300 border border-rose-700">
                {isSecurityViolation ? 'HTTP 422' : `HTTP ${(ragMutation.error as unknown as { status?: number })?.status || 500}`}
              </span>
            </div>
            <div className="text-rose-200 text-xs mt-1.5 leading-relaxed font-sans font-medium">
              {ragMutation.error instanceof Error
                ? ragMutation.error.message
                : 'Security Violation: Clinical query contains prohibited mutation or injection syntax.'}
            </div>
            {isSecurityViolation && (
              <div className="text-rose-400/90 text-[11px] mt-1 font-mono">
                The query was blocked before execution. MedText2KG enforces zero mutation and strictly prohibits Cypher injection vectors.
              </div>
            )}
          </div>
          <button
            type="button"
            id="btn-dismiss-security-alert"
            data-testid="btn-dismiss-security-alert"
            onClick={() => ragMutation.reset()}
            className="text-rose-300 hover:text-rose-100 text-xs font-semibold px-2.5 py-1 rounded bg-rose-900/50 hover:bg-rose-900 border border-rose-700/60 transition cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Results Section */}
      {activeResult && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Left Column: Answer Synthesis & Cypher Inspector (7 cols) */}
          <div className="lg:col-span-7 space-y-6">
            {/* Answer Panel */}
            <div
              id="rag-answer-panel"
              data-testid="rag-answer-panel"
              className="bg-slate-900 border border-slate-800 rounded-xl p-5 shadow-lg space-y-4"
            >
              <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                <div className="flex items-center space-x-2 text-sky-400 font-semibold text-sm">
                  <BookOpen className="w-4 h-4" />
                  <span>Clinical Knowledge Synthesis</span>
                </div>
                <span className="text-[11px] text-slate-400 font-mono">
                  {activeResult.execution_time_ms} ms
                </span>
              </div>

              {/* Render Markdown-like text */}
              <div className="text-slate-200 text-sm leading-relaxed whitespace-pre-wrap space-y-2 prose-invert">
                {activeResult.answer}
              </div>

              {/* Grounded Ontology Citations */}
              {activeResult.citations.length > 0 && (
                <div className="pt-3 border-t border-slate-800/80">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold mb-2">
                    Verified Citations & Evidence Identifiers
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {activeResult.citations.map((c) => {
                      const isSnomed = c.includes('SNOMED');
                      const isRxNorm = c.includes('RxNorm');
                      const isDoc = c.startsWith('Document:');

                      const badgeStyle = isSnomed
                        ? 'bg-sky-950/80 border-sky-700 text-sky-300'
                        : isRxNorm
                        ? 'bg-emerald-950/80 border-emerald-700 text-emerald-300'
                        : isDoc
                        ? 'bg-purple-950/80 border-purple-700 text-purple-300'
                        : 'bg-amber-950/80 border-amber-700 text-amber-300';

                      return (
                        <span
                          key={c}
                          data-testid="rag-citation-badge"
                          className={`inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono border ${badgeStyle}`}
                        >
                          {c}
                        </span>
                      );
                    })}
                  </div>
                </div>
              )}
            </div>

            {/* Cypher Inspector */}
            <div
              id="rag-cypher-inspector"
              data-testid="rag-cypher-inspector"
              className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-lg"
            >
              <div
                onClick={() => setIsCypherExpanded(!isCypherExpanded)}
                className="flex items-center justify-between px-5 py-3.5 bg-slate-950/60 hover:bg-slate-950 transition cursor-pointer select-none border-b border-slate-800"
              >
                <div className="flex items-center space-x-2 text-slate-200 text-xs font-semibold uppercase tracking-wider">
                  <Terminal className="w-4 h-4 text-emerald-400" />
                  <span>Executed Safe Cypher Query</span>
                </div>
                <div className="flex items-center space-x-3">
                  <button
                    type="button"
                    id="btn-copy-cypher"
                    data-testid="btn-copy-cypher"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleCopyCypher();
                    }}
                    className="flex items-center space-x-1 text-xs text-slate-400 hover:text-slate-100 px-2 py-1 bg-slate-900 border border-slate-800 rounded transition cursor-pointer"
                  >
                    {isCopied ? (
                      <>
                        <Check className="w-3 h-3 text-emerald-400" />
                        <span className="text-emerald-400 font-mono text-[10px]">Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy className="w-3 h-3" />
                        <span className="font-mono text-[10px]">Copy</span>
                      </>
                    )}
                  </button>
                  {isCypherExpanded ? (
                    <ChevronUp className="w-4 h-4 text-slate-400" />
                  ) : (
                    <ChevronDown className="w-4 h-4 text-slate-400" />
                  )}
                </div>
              </div>

              {isCypherExpanded && (
                <div className="p-4 bg-slate-950 text-slate-300 font-mono text-xs overflow-x-auto leading-relaxed border-t border-slate-800/60">
                  <pre className="whitespace-pre-wrap">{activeResult.cypher_query}</pre>
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Evidence Subgraph Cytoscape (5 cols) */}
          <div className="lg:col-span-5 space-y-4">
            <div
              id="rag-cytoscape-canvas"
              data-testid="rag-cytoscape-canvas"
              className="bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-lg flex flex-col h-[520px]"
            >
              <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800 bg-slate-950/50 shrink-0">
                <div className="flex items-center space-x-2 text-xs font-semibold text-slate-200">
                  <Network className="w-4 h-4 text-sky-400" />
                  <span>Evidence Knowledge Subgraph</span>
                </div>
                <div className="flex items-center space-x-1.5 text-[11px] font-mono text-slate-400">
                  <span>{nodes.length} nodes</span>
                  <span>•</span>
                  <span>{edges.length} edges</span>
                </div>
              </div>

              {/* Cytoscape Container */}
              <div className="relative flex-1 bg-slate-950 overflow-hidden">
                {nodes.length > 0 ? (
                  <CytoscapeCanvas
                    nodes={nodes}
                    edges={edges}
                    layout="cose"
                    className="w-full h-full min-h-[440px]"
                  />
                ) : (
                  <div className="h-full flex flex-col items-center justify-center text-slate-500 p-6 text-center space-y-2">
                    <Network className="w-8 h-8 text-slate-600" />
                    <p className="text-xs">No graph topology nodes returned for this query.</p>
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
