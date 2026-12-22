'use client';

import React from 'react';
import { X, Tag, Sparkles, Binary, CheckCircle2, AlertCircle } from 'lucide-react';
import type { SelectedNodeDetail } from '@/types/graph';

interface NodeInspectorDrawerProps {
  node: SelectedNodeDetail | null;
  onClose: () => void;
}

export function NodeInspectorDrawer({ node, onClose }: NodeInspectorDrawerProps) {
  if (!node) return null;

  const confidencePct = Math.round((node.confidence_score ?? 1.0) * 100);
  const isHighConfidence = confidencePct >= 85;
  const isMediumConfidence = confidencePct >= 70 && confidencePct < 85;

  return (
    <div className="w-80 bg-slate-900 border-l border-slate-800 p-5 flex flex-col justify-between shrink-0 h-full overflow-y-auto">
      <div className="space-y-5">
        {/* Header */}
        <div className="flex items-start justify-between pb-3 border-b border-slate-800">
          <div>
            <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded bg-sky-950 text-sky-400 border border-sky-800">
              {node.label}
            </span>
            <h3 className="text-base font-semibold text-slate-100 mt-1.5 leading-snug">
              {node.name}
            </h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-md text-slate-400 hover:text-slate-200 hover:bg-slate-800 transition"
            title="Close Inspector"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Canonical Concept Resolution */}
        <div className="space-y-1.5">
          <div className="flex items-center space-x-1.5 text-xs text-slate-400">
            <Tag className="w-3.5 h-3.5 text-sky-400" />
            <span className="font-medium">Canonical Ontology ID</span>
          </div>
          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800/80 font-mono text-xs text-sky-300 break-all select-all">
            {node.canonical_id || 'UNRESOLVED_MENTION'}
          </div>
        </div>

        {/* Resolution Confidence */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="text-slate-400 font-medium flex items-center space-x-1">
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
              <span>Confidence Score</span>
            </span>
            <span className="font-mono font-semibold text-slate-200">{confidencePct}%</span>
          </div>
          <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
            <div
              className={`h-full transition-all duration-300 ${
                isHighConfidence
                  ? 'bg-emerald-500'
                  : isMediumConfidence
                  ? 'bg-amber-500'
                  : 'bg-rose-500'
              }`}
              style={{ width: `${confidencePct}%` }}
            />
          </div>
          <div className="flex items-center space-x-1.5 text-[11px] text-slate-400">
            {isHighConfidence ? (
              <>
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 inline" />
                <span className="text-emerald-400">High Confidence (Auto-admitted)</span>
              </>
            ) : (
              <>
                <AlertCircle className="w-3.5 h-3.5 text-amber-400 inline" />
                <span className="text-amber-400">Flagged for Physician Verification</span>
              </>
            )}
          </div>
        </div>

        {/* Provenance Offsets */}
        <div className="space-y-1.5">
          <div className="flex items-center space-x-1.5 text-xs text-slate-400">
            <Binary className="w-3.5 h-3.5 text-purple-400" />
            <span className="font-medium">Provenance Text Offsets</span>
          </div>
          <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800/80 font-mono text-xs text-slate-300">
            {node.provenance_offsets
              ? `[Char ${node.provenance_offsets[0]} - ${node.provenance_offsets[1]}]`
              : 'Offsets unavailable'}
          </div>
        </div>

        {/* Observed Properties */}
        {node.properties && Object.keys(node.properties).length > 0 && (
          <div className="space-y-1.5">
            <span className="text-xs text-slate-400 font-medium">Concept Properties</span>
            <div className="bg-slate-950 p-3 rounded-lg border border-slate-800/80 space-y-1 text-xs">
              {Object.entries(node.properties).map(([k, v]) => (
                <div key={k} className="flex justify-between font-mono">
                  <span className="text-slate-400">{k}:</span>
                  <span className="text-slate-200">{String(v)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="pt-4 border-t border-slate-800 text-[11px] text-slate-400 text-center">
        Node ID: <span className="font-mono">{node.id}</span>
      </div>
    </div>
  );
}

