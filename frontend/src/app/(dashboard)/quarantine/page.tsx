'use client';

import React, { useEffect, useRef, useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  AlertTriangle,
  CheckCircle2,
  XCircle,
  Clock,
  Filter,
  Check,
  X,
  FileText,
  UserCheck,
  RefreshCw,
  ShieldAlert,
  Edit3,
  ExternalLink,
} from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import { ApiError, quarantineApi, runtimeApi } from '@/services/api-client';
import type { QuarantineItem } from '@/types/quarantine';

export default function QuarantinePage() {
  const queryClient = useQueryClient();
  const { hasRole, user, tenantId, token } = useAuthStore();
  const adjudicationController = useRef<AbortController | null>(null);

  useEffect(() => () => adjudicationController.current?.abort(), [tenantId, token]);
  const [statusFilter, setStatusFilter] = useState<string>('PENDING_REVIEW');
  const [selectedRecord, setSelectedRecord] = useState<QuarantineItem | null>(null);
  const [reviewNotes, setReviewNotes] = useState('');
  const [remapCode, setRemapCode] = useState('');
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [actionSuccessMessage, setActionSuccessMessage] = useState<string | null>(null);
  const [actionErrorMessage, setActionErrorMessage] = useState<string | null>(null);

  const isPhysician =
    hasRole('REVIEWER', 'SYSTEM_ADMIN') ||
    user?.roles?.includes('REVIEWER') ||
    user?.roles?.includes('PHYSICIAN_REVIEWER') ||
    user?.roles?.includes('SYSTEM_ADMIN');

  const [showHistory, setShowHistory] = useState(false);
  const [offset, setOffset] = useState(0);
  const { data, isLoading, error: loadError, refetch } = useQuery({
    queryKey: ['quarantine-items', statusFilter, tenantId, showHistory, offset],
    queryFn: ({ signal }) => showHistory
      ? quarantineApi.listHistory({ limit: 50, offset, signal })
      : quarantineApi.listItems({ status: statusFilter, limit: 50, offset, signal }),
    retry: false,
  });
  const records = data?.items ?? [];
  const { data: health, error: healthError } = useQuery({
    queryKey: ['runtime-mode'],
    queryFn: ({ signal }) => runtimeApi.getHealth(signal),
  });

  useEffect(() => {
    setSelectedRecord(null);
    setReviewNotes('');
    setRemapCode('');
    setOffset(0);
    setActionSuccessMessage(null);
    setActionErrorMessage(null);
  }, [tenantId, token, statusFilter, showHistory]);

  const reviewMutation = useMutation({
    mutationFn: async ({
      recordId,
      action,
      notes,
      recordTenant,
      signal,
    }: {
      recordId: string;
      action: 'APPROVE' | 'REJECT';
      notes: string;
      recordTenant: string;
      signal: AbortSignal;
    }) => {
      const result = await quarantineApi.adjudicate({
        item_id: recordId,
        action,
        rationale: notes,
        tenant_id: recordTenant,
      }, signal);
      return { itemId: result.item_id, action: result.action, message: result.message };
    },
    onSuccess: (res, vars) => {
      if (vars.signal.aborted) return;
      setActionSuccessMessage(
        `Action ${res.action} completed for ${res.itemId}. ${res.message}`
      );
      setActionErrorMessage(null);
      setSelectedRecord(null);
      setReviewNotes('');
      setRemapCode('');
      queryClient.invalidateQueries({ queryKey: ['quarantine-items'] });
    },
    onError: (err: Error, vars) => {
      if (vars.signal.aborted) return;
      if (err instanceof ApiError && err.status === 409) {
        setSelectedRecord(null);
        queryClient.invalidateQueries({ queryKey: ['quarantine-items'] });
      }
      setActionErrorMessage(
        err.message || 'Record has already been adjudicated or conflict occurred.'
      );
      setActionSuccessMessage(null);
    },
  });

  const remapMutation = useMutation({
    mutationFn: async ({
      itemId,
      code,
      rationale,
      recordTenant,
      signal,
    }: {
      itemId: string;
      code: string;
      rationale: string;
      recordTenant: string;
      signal: AbortSignal;
    }) => {
      return await quarantineApi.adjudicate({
        item_id: itemId,
        action: 'REMAP',
        new_concept_code: code,
        rationale,
        tenant_id: recordTenant,
      }, signal);
    },
    onSuccess: (res, vars) => {
      if (vars.signal.aborted) return;
      setActionSuccessMessage(
        `Action REMAP completed for ${vars.itemId}. ${res.message}`
      );
      setActionErrorMessage(null);
      setSelectedRecord(null);
      setReviewNotes('');
      setRemapCode('');
      queryClient.invalidateQueries({ queryKey: ['quarantine-items'] });
    },
    onError: (err: Error, vars) => {
      if (vars.signal.aborted) return;
      if (err instanceof ApiError && err.status === 409) {
        setSelectedRecord(null);
        queryClient.invalidateQueries({ queryKey: ['quarantine-items'] });
      }
      setActionErrorMessage(
        err.message || 'Remap adjudication failed.'
      );
      setActionSuccessMessage(null);
    },
  });

  const handleSelectRecord = (record: QuarantineItem) => {
    setSelectedRecord(record);
    setRemapCode(record.suggested_code !== 'UNRESOLVED' ? record.suggested_code : '');
  };

  const handleApprove = () => {
    if (!selectedRecord) return;
    const controller = new AbortController();
    adjudicationController.current = controller;
    reviewMutation.mutate({
      recordId: selectedRecord.item_id,
      recordTenant: selectedRecord.tenant_id,
      signal: controller.signal,
      action: 'APPROVE',
      notes: reviewNotes.trim() || 'Verified concept matches clinical documentation context.',
    });
  };

  const handleReject = () => {
    if (!selectedRecord) return;
    const controller = new AbortController();
    adjudicationController.current = controller;
    reviewMutation.mutate({
      recordId: selectedRecord.item_id,
      recordTenant: selectedRecord.tenant_id,
      signal: controller.signal,
      action: 'REJECT',
      notes: reviewNotes.trim() || 'Ambiguous clinical mention rejected.',
    });
  };

  const handleRemap = () => {
    if (!selectedRecord) return;
    if (!remapCode.trim()) {
      setActionErrorMessage('Please provide a valid standard ontology code (SNOMED/RxNorm) for Remap.');
      return;
    }
    const controller = new AbortController();
    adjudicationController.current = controller;
    remapMutation.mutate({
      itemId: selectedRecord.item_id,
      recordTenant: selectedRecord.tenant_id,
      signal: controller.signal,
      code: remapCode.trim(),
      rationale: reviewNotes.trim() || `Remapped to standard concept ${remapCode.trim()}`,
    });
  };

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {(health?.demo_mode || data?.demo_mode) && <div role="status" className="p-3 bg-amber-950 border border-amber-800 text-amber-300 rounded-lg text-sm">DEMO MODE — synthetic inference; not for clinical decisions.</div>}
      {healthError && <div role="alert">Runtime mode unavailable: {healthError.message}</div>}
      <button id="btn-quarantine-history" type="button" className="px-3 py-2 border border-slate-700 rounded text-sm" onClick={() => setShowHistory(!showHistory)}>
        {showHistory ? 'Pending queue' : 'Adjudication history'}
      </button>
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 pb-4 border-b border-slate-800">
        <div>
          <h1 className="text-xl font-bold text-slate-100 flex items-center space-x-2">
            <AlertTriangle className="w-5 h-5 text-amber-400" />
            <span>Quarantine HITL Adjudication Lifecycle</span>
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            Clinical expert verification, approval, rejection, and SNOMED/RxNorm remapping for low-confidence entities.
          </p>
        </div>

        {/* Filter Controls & Refresh */}
        <div className="flex items-center space-x-3">
          <div className="flex items-center space-x-2 bg-slate-900 border border-slate-800 px-3 py-1.5 rounded-lg text-xs">
            <Filter className="w-3.5 h-3.5 text-slate-400" />
            <label htmlFor="quarantine-filter-status" className="text-slate-400">Status:</label>
            <select
              id="quarantine-filter-status"
              data-testid="quarantine-filter-status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="bg-transparent text-slate-200 font-medium focus:outline-none cursor-pointer"
            >
              <option value="ALL" className="bg-slate-800 text-slate-200">ALL</option>
              <option value="PENDING_REVIEW" className="bg-slate-800 text-slate-200">PENDING_REVIEW</option>
              <option value="MANUAL_APPROVED" className="bg-slate-800 text-slate-200">MANUAL_APPROVED</option>
              <option value="ADJUDICATED_REJECTED" className="bg-slate-800 text-slate-200">ADJUDICATED_REJECTED</option>
              <option value="REMAPPED" className="bg-slate-800 text-slate-200">REMAPPED</option>
            </select>
          </div>

          <button
            id="btn-refresh-quarantine"
            data-testid="btn-refresh-quarantine"
            onClick={() => refetch()}
            className="p-2 bg-slate-900 hover:bg-slate-800 border border-slate-800 rounded-lg text-slate-300 transition cursor-pointer"
            title="Refresh quarantine queue"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </div>

      {actionSuccessMessage && (
        <div className="p-3.5 rounded-xl bg-emerald-950/60 border border-emerald-800/80 text-emerald-300 text-xs flex justify-between items-center">
          <div className="flex items-center space-x-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            <span>{actionSuccessMessage}</span>
          </div>
          <button
            onClick={() => setActionSuccessMessage(null)}
            className="text-emerald-400 hover:text-emerald-200 text-xs font-mono cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {actionErrorMessage && (
        <div
          id="quarantine-action-conflict"
          role="alert"
          className="toast error p-3.5 rounded-xl bg-rose-950/80 border border-rose-800 text-rose-300 text-xs flex justify-between items-center shadow-lg"
        >
          <div className="flex items-center space-x-2">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>Adjudication error: {actionErrorMessage}</span>
          </div>
          <button
            onClick={() => setActionErrorMessage(null)}
            className="text-rose-400 hover:text-rose-200 text-xs font-mono cursor-pointer"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Main Grid: Queue Table & Detail Panel */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Records Table */}
        <div className="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-xl overflow-hidden shadow-xl">
          <div className="p-4 border-b border-slate-800 font-semibold text-xs text-slate-200 flex justify-between items-center">
            <span>{showHistory ? 'Adjudicated entities' : 'Quarantine entities'} ({data?.total_count ?? 0})</span>
            <span className="text-[11px] font-mono text-slate-400">Tenant Scoped</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px] bg-slate-950/50">
                  <th className="py-3 px-3">Entity / Concept</th>
                  <th className="py-3 px-3">Quarantine Reason</th>
                  <th className="py-3 px-3">Conf</th>
                  <th className="py-3 px-3">Status</th>
                  <th className="py-3 px-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody id="quarantine-tbody" className="divide-y divide-slate-800/60 font-sans">
                {isLoading ? (
                  <tr><td colSpan={5} className="py-12 text-center">Loading quarantine items...</td></tr>
                ) : loadError ? (
                  <tr><td colSpan={5} role="alert" className="py-12 text-center text-rose-300">{loadError.message}</td></tr>
                ) : records.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="py-12 text-center text-slate-400">
                      No quarantined records found matching filter &quot;{statusFilter}&quot;.
                    </td>
                  </tr>
                ) : (
                  records.map((r) => {
                    const conf = Math.round(r.confidence_score * 100);
                    const isSelected = selectedRecord?.item_id === r.item_id;
                    return (
                      <tr
                        key={r.item_id}
                        data-item-id={r.item_id}
                        className={`hover:bg-slate-800/40 transition cursor-pointer ${
                          isSelected ? 'bg-slate-800/60' : ''
                        }`}
                      >
                        <td className="py-3 px-3">
                          <div className="font-semibold text-slate-200">{r.entity_mention}</div>
                          <div className="text-[11px] text-slate-400 font-mono">
                            {r.suggested_label} • {r.suggested_code}
                          </div>
                        </td>
                        <td className="py-3 px-3 max-w-xs">
                          <div className="text-slate-300 font-medium leading-snug line-clamp-2">
                            {r.quarantine_reason}
                          </div>
                          <div className="text-[10px] text-slate-400 font-mono mt-0.5">{r.document_ids.length} document(s)</div>
                        </td>
                        <td className="py-3 px-3 font-mono">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] ${
                              conf >= 70
                                ? 'text-amber-400 bg-amber-950/50 border border-amber-900'
                                : 'text-rose-400 bg-rose-950/50 border border-rose-900'
                            }`}
                          >
                            {conf}%
                          </span>
                        </td>
                        <td className="py-3 px-3">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-mono uppercase ${
                              r.status.toUpperCase().includes('APPROVED')
                                ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                                : r.status.toUpperCase().includes('REJECT')
                                ? 'bg-rose-950 text-rose-400 border border-rose-800'
                                : 'bg-amber-950 text-amber-400 border border-amber-800'
                            }`}
                          >
                            {r.status}
                          </span>
                        </td>
                        <td className="py-3 px-3 text-right">
                          <button
                            type="button"
                            onClick={() => handleSelectRecord(r)}
                            className="px-2.5 py-1 bg-sky-600/20 hover:bg-sky-600/30 text-sky-300 border border-sky-500/30 rounded-lg text-xs font-medium transition cursor-pointer"
                          >
                            Review
                          </button>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
          <div className="flex justify-between p-3 text-xs">
            <button type="button" disabled={offset === 0 || isLoading} onClick={() => { setSelectedRecord(null); setOffset(Math.max(0, offset - 50)); }}>Previous</button>
            <span>{offset + records.length} / {data?.total_count ?? 0} entities</span>
            <button type="button" disabled={isLoading || offset + 50 >= (data?.total_count ?? 0)} onClick={() => { setSelectedRecord(null); setOffset(offset + 50); }}>Next</button>
          </div>
        </div>

        {/* Right Column: Detail View & Decision Form */}
        <div className="lg:col-span-5 space-y-4">
          <div
            id="quarantine-detail-view"
            className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4 shadow-xl"
          >
            <div className="flex justify-between items-center pb-3 border-b border-slate-800">
              <h3 className="font-semibold text-xs text-slate-200 flex items-center space-x-2">
                <FileText className="w-4 h-4 text-sky-400" />
                <span>Adjudication Detail View</span>
              </h3>
              {selectedRecord && (
                <button
                  onClick={() => setSelectedRecord(null)}
                  className="text-slate-400 hover:text-slate-200"
                >
                  <X className="w-4 h-4" />
                </button>
              )}
            </div>

            {/* Record ID and Doc ID Display */}
            <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 space-y-1.5 font-mono text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Record ID:</span>
                <span id="q-detail-id" className="text-slate-200 font-semibold">
                  {selectedRecord ? selectedRecord.item_id : '-'}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Document ID:</span>
                <span className="text-sky-400">
                  {selectedRecord ? selectedRecord.document_ids.join(', ') : '-'}
                </span>
              </div>
              <div className="pt-1 text-slate-300 font-sans text-xs">
                <span className="text-slate-400">Trigger Reason:</span>{' '}
                {selectedRecord ? selectedRecord.quarantine_reason : 'No record selected.'}
              </div>
            </div>

            {/* Structured Preview (Zero PHI) */}
            <div className="space-y-1.5">
              <span className="text-[11px] font-semibold text-slate-300 uppercase tracking-wider">
                Selected Entity Metadata
              </span>
              <pre
                id="q-detail-payload"
                className="p-3 bg-slate-950 rounded-lg border border-slate-800 text-[10px] font-mono text-emerald-300 max-h-32 overflow-y-auto leading-relaxed"
              >
                {selectedRecord
                  ? JSON.stringify(
                      {
                        record_id: selectedRecord.item_id,
                        document_id: selectedRecord.document_ids.join(', '),
                        extracted_concepts: [
                          {
                            canonical_id: selectedRecord.suggested_code,
                            concept_type: selectedRecord.suggested_label,
                            confidence: selectedRecord.confidence_score,
                          },
                        ],
                        tenant_id: selectedRecord.tenant_id,
                      },
                      null,
                      2
                    )
                  : JSON.stringify({ status: 'Awaiting record selection' }, null, 2)}
              </pre>
            </div>

            {/* Clinical Evidence Text Span */}
            {selectedRecord && (
              <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 space-y-1 text-xs">
                <span className="text-[11px] font-semibold text-slate-400 block uppercase">
                  Contextual Clinical Span:
                </span>
                <p id="q-raw-text-span" className="text-slate-200 italic leading-relaxed">
                  &ldquo;{selectedRecord.context_span}&rdquo;
                </p>
                <div className="flex items-center space-x-3 pt-1 text-[11px] font-mono text-slate-400">
                  <span>
                    Confidence:{' '}
                    <strong id="q-confidence-score" className="text-amber-400">
                      {Math.round(selectedRecord.confidence_score * 100)}%
                    </strong>
                  </span>
                  <span>
                    Code:{' '}
                    <strong id="q-suggested-code" className="text-sky-400">
                      {selectedRecord.suggested_code}
                    </strong>
                  </span>
                </div>
              </div>
            )}

            {/* Remap Standard Concept Code */}
            {selectedRecord && (
              <div className="space-y-1.5">
                <label htmlFor="q-remap-code-input" className="block text-xs font-medium text-slate-300">
                  Remap Concept Code (SNOMED / RxNorm / ICD-10):
                </label>
                <input
                  id="q-remap-code-input"
                  data-testid="q-remap-code-input"
                  type="text"
                  value={remapCode}
                  onChange={(e) => setRemapCode(e.target.value)}
                  placeholder="e.g. SNOMED:32398004 or RxNorm:20481"
                  className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-sky-500"
                />
              </div>
            )}

            {/* RBAC Authorization Notice for non-physicians */}
            {!isPhysician && (
              <div
                id="quarantine-auth-notice"
                className="p-3 bg-amber-950/60 border border-amber-800/80 rounded-lg text-amber-300 text-xs flex items-start space-x-2"
              >
                <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                <span>
                  Physician review credentials required for adjudication. Clinical researchers have read-only inspection access.
                </span>
              </div>
            )}

            {/* Adjudication Notes */}
            <div className="space-y-1.5">
              <label htmlFor="q-reject-reason" className="block text-xs font-medium text-slate-300">
                Adjudication Rationale / Review Notes (Immutable Audit Entry)
              </label>
              <textarea
                id="q-reject-reason"
                data-testid="q-reject-reason"
                rows={2}
                value={reviewNotes}
                onChange={(e) => setReviewNotes(e.target.value)}
                placeholder="State clinical rationale for approving, rejecting, or remapping this concept..."
                className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2.5 text-xs text-slate-200 focus:outline-none focus:border-sky-500 font-sans"
              />
            </div>

            {/* Action Buttons */}
            <div className="grid grid-cols-3 gap-2 pt-1">
              <button
                id="btn-approve-quarantine"
                data-testid="btn-approve-quarantine"
                type="button"
                disabled={!selectedRecord || selectedRecord.status !== 'PENDING_REVIEW' || !isPhysician || reviewMutation.isPending || remapMutation.isPending}
                onClick={handleApprove}
                className="py-2 px-2.5 bg-emerald-600 hover:bg-emerald-500 disabled:bg-slate-800 disabled:text-slate-400 text-white rounded-lg text-xs font-medium transition flex items-center justify-center space-x-1 cursor-pointer disabled:cursor-not-allowed"
                title="Promote entity to verified Neo4j Knowledge Graph"
              >
                <Check className="w-3.5 h-3.5" />
                <span>Approve KG</span>
              </button>

              <button
                id="btn-modal-remap"
                data-testid="btn-modal-remap"
                type="button"
                disabled={!selectedRecord || selectedRecord.status !== 'PENDING_REVIEW' || !isPhysician || reviewMutation.isPending || remapMutation.isPending || !remapCode.trim()}
                onClick={handleRemap}
                className="py-2 px-2.5 bg-sky-600 hover:bg-sky-500 disabled:bg-slate-800 disabled:text-slate-400 text-white rounded-lg text-xs font-medium transition flex items-center justify-center space-x-1 cursor-pointer disabled:cursor-not-allowed"
                title="Remap concept code and promote to KG"
              >
                <Edit3 className="w-3.5 h-3.5" />
                <span>Remap &amp; KG</span>
              </button>

              <button
                id="btn-reject-quarantine"
                data-testid="btn-reject-quarantine"
                type="button"
                disabled={!selectedRecord || selectedRecord.status !== 'PENDING_REVIEW' || !isPhysician || reviewMutation.isPending || remapMutation.isPending}
                onClick={handleReject}
                className="py-2 px-2.5 bg-rose-600 hover:bg-rose-500 disabled:bg-slate-800 disabled:text-slate-400 text-white rounded-lg text-xs font-medium transition flex items-center justify-center space-x-1 cursor-pointer disabled:cursor-not-allowed"
                title="Exclude concept from Knowledge Graph"
              >
                <X className="w-3.5 h-3.5" />
                <span>Reject</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
