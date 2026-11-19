'use client';

import React, { useState, useEffect, useRef } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  Layers,
  Play,
  CheckCircle2,
  AlertCircle,
  Clock,
  Cpu,
  Search,
  RefreshCw,
  FileText,
  UploadCloud,
  Download,
  Terminal,
  ShieldCheck,
  AlertTriangle,
} from 'lucide-react';
import { useAuthStore } from '@/stores/auth-store';
import { batchApi, runtimeApi } from '@/services/api-client';
import { TERMINAL_JOB_STATUSES } from '@/types/batch';
import type { BatchTelemetryLog, BatchTelemetryResponse } from '@/types/batch';

interface SessionJob {
  jobId: string;
  status: string;
  progress: number;
  totalDocs: number;
  createdAt: string;
}

const DEFAULT_BATCH_JSON = JSON.stringify(
  [
    'Patient diagnosed with Acute Bronchitis and prescribed Amoxicillin 500mg TID.',
    'Subject presented with severe migraine headaches. Prescribed Sumatriptan 50mg.',
    'Laboratory confirmed Type 1 Diabetes Mellitus. Patient started on subcutaneous Insulin Lispro.',
  ],
  null,
  2
);

export default function BatchPage() {
  const { tenantId, token } = useAuthStore();
  const [batchTextsInput, setBatchTextsInput] = useState(DEFAULT_BATCH_JSON);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [inspectJobId, setInspectJobId] = useState('');
  const [manualInspectResult, setManualInspectResult] = useState<BatchTelemetryResponse | null>(null);
  const [isInspectingManual, setIsInspectingManual] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [sessionJobs, setSessionJobs] = useState<SessionJob[]>([]);

  // Telemetry state
  const [telemetry, setTelemetry] = useState<BatchTelemetryResponse | null>(null);
  const [isUploadingFile, setIsUploadingFile] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const terminalRef = useRef<HTMLDivElement>(null);

  // Auto-scroll terminal console
  useEffect(() => {
    if (terminalRef.current) {
      terminalRef.current.scrollTop = terminalRef.current.scrollHeight;
    }
  }, [telemetry?.logs]);

  const queryClient = useQueryClient();
  const [isVisible, setIsVisible] = useState(true);
  const [streamError, setStreamError] = useState<string | null>(null);
  const controllers = useRef(new Set<AbortController>());
  const { data: health, error: healthError } = useQuery({
    queryKey: ['runtime-mode'],
    queryFn: ({ signal }) => runtimeApi.getHealth(signal),
  });

  useEffect(() => {
    const handleVisibilityChange = () => {
      setIsVisible(!document.hidden);
      if (!document.hidden && activeJobId) {
        void queryClient.invalidateQueries({
          queryKey: ['batch-telemetry', activeJobId, tenantId, token],
        });
      }
    };
    handleVisibilityChange();
    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => document.removeEventListener('visibilitychange', handleVisibilityChange);
  }, [activeJobId, tenantId, token, queryClient]);

  useEffect(() => {
    const pending = controllers.current;
    setActiveJobId(null);
    setTelemetry(null);
    setManualInspectResult(null);
    setSessionJobs([]);
    setSubmitError(null);
    setIsUploadingFile(false);
    setIsInspectingManual(false);
    return () => {
      pending.forEach((controller) => controller.abort());
      pending.clear();
    };
  }, [tenantId, token]);

  // Submit Job Mutation (JSON text payload)
  const submitMutation = useMutation({
    mutationFn: async (vars: { texts: string[]; tenantId: string; token: string | null; controller: AbortController }) => {
      try {
        return await batchApi.submit({ texts: vars.texts }, vars.tenantId, vars.controller.signal);
      } finally {
        controllers.current.delete(vars.controller);
      }
    },
    onSuccess: (res, vars) => {
      const current = useAuthStore.getState();
      if (vars.controller.signal.aborted || current.tenantId !== vars.tenantId || current.token !== vars.token) return;
      setActiveJobId(res.job_id);
      setInspectJobId(res.job_id);
      setSubmitError(null);

      const newJob: SessionJob = {
        jobId: res.job_id,
        status: res.status,
        progress: 0,
        totalDocs: vars.texts.length,
        createdAt: new Date().toLocaleTimeString(),
      };

      setSessionJobs((prev) => [newJob, ...prev]);
    },
    onError: (err: Error, vars) => {
      const current = useAuthStore.getState();
      if (vars.controller.signal.aborted || current.tenantId !== vars.tenantId || current.token !== vars.token) return;
      setSubmitError(err.message);
    },
  });

  const { data: polledTelemetry, error: telemetryError, isFetching: isPolling } = useQuery<BatchTelemetryResponse>({
    queryKey: ['batch-telemetry', activeJobId, tenantId, token],
    queryFn: ({ signal }) => batchApi.getTelemetry(activeJobId!, signal),
    enabled: !!activeJobId && isVisible,
    retry: false,
    refetchInterval: (query) => {
      if (!isVisible || query.state.error ||
          (query.state.data && TERMINAL_JOB_STATUSES.includes(query.state.data.status))) return false;
      return 1500;
    },
  });

  const isTerminal = !!polledTelemetry && TERMINAL_JOB_STATUSES.includes(polledTelemetry.status);
  useEffect(() => {
    if (!activeJobId || !isVisible || isTerminal) return;
    const controller = new AbortController();
    setStreamError(null);
    void batchApi.streamTelemetry(activeJobId, (snapshot) => {
      if (!controller.signal.aborted) {
        queryClient.setQueryData(['batch-telemetry', activeJobId, tenantId, token], snapshot);
      }
    }, controller.signal).catch((error: unknown) => {
      if (!controller.signal.aborted) {
        setStreamError(error instanceof Error ? error.message : 'Telemetry stream failed.');
      }
    });
    return () => {
      controller.abort();
      void queryClient.cancelQueries({ queryKey: ['batch-telemetry', activeJobId, tenantId, token] });
    };
  }, [activeJobId, tenantId, token, isVisible, isTerminal, queryClient]);

  useEffect(() => {
    setTelemetry(polledTelemetry ?? null);
  }, [polledTelemetry]);

  // Keep session jobs list in sync with polled status
  useEffect(() => {
    if (!telemetry || !activeJobId) return;

    setSessionJobs((prev) =>
      prev.map((job) => {
        if (job.jobId === activeJobId) {
          return {
            ...job,
            status: telemetry.status,
            progress: telemetry.progress_percent,
          };
        }
        return job;
      })
    );
  }, [telemetry, activeJobId]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = batchTextsInput.trim();
    let texts: string[];
    if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
      try {
        const parsed: unknown = JSON.parse(trimmed);
        if (!Array.isArray(parsed) || !parsed.length ||
            !parsed.every((text): text is string => typeof text === 'string' && !!text.trim())) {
          throw new Error('Enter a non-empty JSON array of non-empty strings.');
        }
        texts = parsed;
      } catch (error: unknown) {
        setSubmitError(error instanceof Error ? error.message : 'Invalid JSON payload.');
        return;
      }
    } else {
      texts = trimmed.split('\n---\n').map((text) => text.trim());
      if (texts.some((text) => !text)) {
        setSubmitError('Each clinical narrative must contain text.');
        return;
      }
    }
    const controller = new AbortController();
    controllers.current.add(controller);
    submitMutation.mutate({ texts, tenantId, token, controller });
  };

  const handleFileUpload = async (file: File) => {
    const controller = new AbortController();
    controllers.current.add(controller);
    setIsUploadingFile(true);
    setSubmitError(null);
    setManualInspectResult(null);
    try {
      const res = await batchApi.uploadFile(file, tenantId, controller.signal);
      const current = useAuthStore.getState();
      if (controller.signal.aborted || current.tenantId !== tenantId || current.token !== token) return;
      setActiveJobId(res.job_id);
      setInspectJobId(res.job_id);

      const newJob: SessionJob = {
        jobId: res.job_id,
        status: res.status,
        progress: 0,
        totalDocs: res.total_docs,
        createdAt: new Date().toLocaleTimeString(),
      };
      setSessionJobs((prev) => [newJob, ...prev]);
    } catch (error: unknown) {
      if (!controller.signal.aborted) {
        setSubmitError(error instanceof Error ? error.message : 'File upload failed.');
      }
    } finally {
      controllers.current.delete(controller);
      if (!controller.signal.aborted) {
        setIsUploadingFile(false);
        if (fileInputRef.current) fileInputRef.current.value = '';
      }
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      const file = e.dataTransfer.files[0];
      handleFileUpload(file);
    }
  };

  const handleDownloadSample = async () => {
    const controller = new AbortController();
    controllers.current.add(controller);
    try {
      const sample = await batchApi.getSample(controller.signal);
      const current = useAuthStore.getState();
      if (controller.signal.aborted || current.tenantId !== tenantId || current.token !== token) return;
      const blob = new Blob([JSON.stringify(sample.records, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'clinical_batch_sample.json';
      a.click();
      URL.revokeObjectURL(url);
    } catch (error: unknown) {
      if (!controller.signal.aborted) {
        setSubmitError(error instanceof Error ? error.message : 'Failed to download sample data.');
      }
    } finally {
      controllers.current.delete(controller);
    }
  };

  const handleInspectManual = async () => {
    if (!inspectJobId.trim()) return;
    const controller = new AbortController();
    controllers.current.add(controller);
    setManualInspectResult(null);
    setIsInspectingManual(true);
    setSubmitError(null);
    try {
      const result = await batchApi.getTelemetry(inspectJobId.trim(), controller.signal);
      const current = useAuthStore.getState();
      if (controller.signal.aborted || current.tenantId !== tenantId || current.token !== token) return;
      setManualInspectResult(result);
    } catch (error: unknown) {
      if (!controller.signal.aborted) {
        setSubmitError(error instanceof Error ? error.message : 'Job inspection failed.');
      }
    } finally {
      controllers.current.delete(controller);
      if (!controller.signal.aborted) setIsInspectingManual(false);
    }
  };

  const displayInspectResult = manualInspectResult;

  return (
    <div className="space-y-6 max-w-7xl mx-auto">
      {health?.demo_mode && <div role="status" className="p-3 bg-amber-950 border border-amber-800 text-amber-300 rounded-lg text-sm">DEMO MODE — synthetic inference; not for clinical decisions.</div>}
      {healthError && <div role="alert">Runtime mode unavailable: {healthError.message}</div>}
      {telemetryError && <div role="alert" className="text-rose-300">{telemetryError.message}</div>}
      {streamError && <div role="alert" className="text-amber-300">Live stream unavailable: {streamError}. Status is checked through the API.</div>}
      {/* Page Header */}
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4 pb-4 border-b border-slate-800">
        <div>
          <h1 className="text-xl font-bold text-slate-100 flex items-center space-x-2">
            <Layers className="w-5 h-5 text-sky-400" />
            <span>Asynchronous Batch Ingestion Telemetry</span>
          </h1>
          <p className="text-xs text-slate-400 mt-1">
            High-throughput pipeline ingestion with worker pool concurrency and real-time quarantine triage.
          </p>
        </div>

        <div className="flex items-center space-x-2">
          <button
            id="btn-download-sample"
            data-testid="btn-download-sample"
            type="button"
            onClick={handleDownloadSample}
            className="flex items-center space-x-1.5 px-3 py-1.5 bg-slate-900 hover:bg-slate-800 border border-slate-800 rounded-lg text-xs text-slate-300 font-medium transition cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 text-sky-400" />
            <span>Download Sample JSON</span>
          </button>
        </div>
      </div>

      {/* Real-time Telemetry Dashboard if active job is present */}
      {telemetry && (
        <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4 shadow-lg">
          <div className="flex justify-between items-center">
            <div className="flex items-center space-x-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Active Job:
              </span>
              <span className="text-xs font-mono text-sky-400 font-semibold">{telemetry.job_id}</span>
              <span
                className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase ${
                  telemetry.status.includes('COMPLETED') || telemetry.status.includes('SUCCESS')
                    ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                    : telemetry.status.includes('FAILED')
                    ? 'bg-rose-950 text-rose-400 border border-rose-800'
                    : 'bg-sky-950 text-sky-400 border border-sky-800'
                }`}
              >
                {telemetry.status}
              </span>
            </div>

            <div className="text-xs font-mono text-slate-400">
              <span id="batch-progress-percent" className="font-semibold text-slate-200">
                {Math.round(telemetry.progress_percent)}%
              </span>{' '}
              Completed
            </div>
          </div>

          {/* Progress Bar */}
          <div className="w-full bg-slate-950 rounded-full h-2.5 overflow-hidden border border-slate-800">
            <div
              id="batch-progress-bar"
              className="bg-sky-500 h-2.5 rounded-full transition-all duration-300"
              style={{ width: `${Math.min(100, Math.max(0, telemetry.progress_percent))}%` }}
            />
          </div>

          {/* Telemetry Metric Badges */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2">
            <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
              <span className="text-[10px] uppercase font-semibold text-slate-400 block">Docs Processed</span>
              <span id="badge-processed-docs" className="text-base font-bold text-slate-100 font-mono">
                {telemetry.processed_docs} / {telemetry.total_docs}
              </span>
            </div>

            <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
              <span className="text-[10px] uppercase font-semibold text-slate-400 block flex items-center space-x-1">
                <ShieldCheck className="w-3 h-3 text-emerald-400" />
                <span>Committed to KG</span>
              </span>
              <span id="badge-committed-kg" className="text-base font-bold text-emerald-400 font-mono">
                {telemetry.committed_docs} docs
              </span>
            </div>

            <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
              <span className="text-[10px] uppercase font-semibold text-slate-400 block flex items-center space-x-1">
                <AlertTriangle className="w-3 h-3 text-amber-400" />
                <span>Quarantine HITL</span>
              </span>
              <span id="badge-quarantine-docs" className="text-base font-bold text-amber-400 font-mono">
                {telemetry.quarantined_entities} entities
              </span>
            </div>

            <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
              <span className="text-[10px] uppercase font-semibold text-slate-400 block">Throughput</span>
              <span id="badge-throughput" className="text-base font-bold text-sky-400 font-mono">
                {telemetry.speed_docs_per_sec.toFixed(1)} docs/sec
              </span>
            </div>
          </div>

          {/* Auto-scrolling Terminal Console */}
          <div className="space-y-1.5 pt-1">
            <div className="flex items-center space-x-1.5 text-slate-400 text-[11px] font-mono">
              <Terminal className="w-3.5 h-3.5 text-slate-400" />
              <span>Real-Time Worker Telemetry Stream</span>
            </div>
            <div
              id="batch-terminal-log"
              ref={terminalRef}
              className="bg-slate-950 border border-slate-800 rounded-lg p-3 h-36 overflow-y-auto font-mono text-xs space-y-1 text-slate-300 shadow-inner"
            >
              {(!telemetry.logs || telemetry.logs.length === 0) ? (
                <div className="text-slate-400 text-xs italic">Awaiting worker logs...</div>
              ) : (
                telemetry.logs.map((log: BatchTelemetryLog, idx: number) => (
                  <div key={idx} className="flex space-x-2 text-[11px]">
                    <span className="text-slate-400 shrink-0">[{log.timestamp}]</span>
                    <span
                      className={`font-semibold shrink-0 uppercase text-[10px] px-1 rounded ${
                        log.level === 'ERROR'
                          ? 'bg-rose-950 text-rose-400 border border-rose-900'
                          : log.level === 'WARN'
                          ? 'bg-amber-950 text-amber-400 border border-amber-900'
                          : 'text-sky-400'
                      }`}
                    >
                      {log.level}
                    </span>
                    <span className="text-slate-200">{log.message}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Batch Submission */}
        <div className="lg:col-span-5 space-y-4">
          {/* Drag & Drop File Upload Card */}
          <div
            id="batch-file-dropzone"
            data-testid="batch-file-dropzone"
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={handleDrop}
            className={`border-2 border-dashed rounded-xl p-5 text-center transition cursor-pointer ${
              isDragOver
                ? 'border-sky-500 bg-sky-950/20'
                : 'border-slate-800 bg-slate-900/60 hover:border-slate-700'
            }`}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              id="batch-file-input"
              data-testid="batch-file-input"
              ref={fileInputRef}
              type="file"
              accept=".json,.csv,.jsonl"
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files[0]) {
                  handleFileUpload(e.target.files[0]);
                }
              }}
            />
            <UploadCloud className="w-8 h-8 text-sky-400 mx-auto mb-2" />
            <p className="text-xs font-semibold text-slate-200">
              Drag & Drop Clinical Batch File (.json, .csv)
            </p>
            <p className="text-[11px] text-slate-400 mt-1">
              or click to browse local files for scalable background ingestion
            </p>
            <button
              id="btn-upload-file"
              data-testid="btn-upload-file"
              type="button"
              disabled={isUploadingFile}
              className="mt-3 px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-xs text-sky-300 font-medium rounded-lg transition"
            >
              {isUploadingFile ? 'Uploading & Enqueuing...' : 'Choose File to Upload'}
            </button>
          </div>

          <form
            onSubmit={handleSubmit}
            className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4 shadow-lg"
          >
            <div className="flex justify-between items-center">
              <label htmlFor="batch-input" className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                Direct Document Narrative Payload
              </label>
              <span className="text-[11px] text-slate-400">JSON array or &apos;---&apos; separated</span>
            </div>

            <textarea
              id="batch-input"
              data-testid="batch-input"
              rows={8}
              value={batchTextsInput}
              onChange={(e) => setBatchTextsInput(e.target.value)}
              placeholder='["Patient note 1...", "Patient note 2..."]'
              className="w-full bg-slate-950 border border-slate-800 rounded-lg p-3 text-xs leading-relaxed text-slate-200 focus:outline-none focus:border-sky-500 font-mono"
              required
            />

            <button
              id="btn-submit-batch"
              data-testid="btn-submit-batch"
              type="submit"
              disabled={submitMutation.isPending || !batchTextsInput.trim()}
              className="w-full py-2.5 px-4 bg-sky-700 hover:bg-sky-600 disabled:bg-slate-800 text-white rounded-lg font-semibold text-xs shadow transition flex items-center justify-center space-x-2 cursor-pointer disabled:cursor-not-allowed"
            >
              <Play className="w-3.5 h-3.5" />
              <span>
                {submitMutation.isPending ? 'Enqueuing Batch...' : 'Submit Batch Ingestion Task'}
              </span>
            </button>
          </form>

          {submitError && (
            <div className="p-3 rounded-lg bg-rose-950/50 border border-rose-800/80 text-rose-300 text-xs">
              {submitError}
            </div>
          )}

          {/* Inspect Job by ID Card */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4 shadow-lg">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center space-x-2">
              <Search className="w-4 h-4 text-sky-400" />
              <span>Inspect Job by ID</span>
            </h3>

            <div className="flex space-x-2">
              <input
                id="inspect-job-id"
                data-testid="inspect-job-id"
                type="text"
                value={inspectJobId}
                onChange={(e) => setInspectJobId(e.target.value)}
                placeholder="job-xxxxxxxx-xxxx"
                className="flex-1 bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-sky-500"
              />
              <button
                id="btn-inspect-job"
                data-testid="btn-inspect-job"
                type="button"
                onClick={() => handleInspectManual()}
                disabled={isInspectingManual || !inspectJobId.trim()}
                className="px-3.5 py-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 rounded-lg text-xs font-medium transition cursor-pointer"
              >
                Inspect
              </button>
            </div>

            {/* Inspect Result */}
            {displayInspectResult && (
              <div
                id="job-inspect-result"
                className="p-3.5 bg-slate-950 border border-slate-800 rounded-lg text-xs font-mono space-y-2 text-slate-300"
              >
                <div className="flex justify-between items-center pb-1.5 border-b border-slate-800">
                  <span className="text-slate-400">Job Identifier:</span>
                  <span className="text-sky-400 font-semibold">{displayInspectResult.job_id}</span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-400">Status:</span>
                  <span className="px-2 py-0.5 rounded text-[10px] bg-emerald-950 text-emerald-400 border border-emerald-800 font-semibold uppercase">
                    {displayInspectResult.status}
                  </span>
                </div>
                <div className="flex justify-between items-center">
                  <span className="text-slate-400">Documents Processed:</span>
                  <span>{displayInspectResult.processed_docs} / {displayInspectResult.total_docs}</span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Execution Progress & Session Jobs Table */}
        <div className="lg:col-span-7 space-y-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-5 shadow-lg min-h-[500px] flex flex-col">
            <div className="flex justify-between items-center pb-3 border-b border-slate-800">
              <h2 className="text-sm font-semibold text-slate-200 flex items-center space-x-2">
                <Cpu className="w-4 h-4 text-sky-400" />
                <span>Session Batch Jobs</span>
              </h2>
              {isPolling && (
                <div className="flex items-center space-x-1.5 text-xs text-sky-400 font-mono">
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  <span>Polling Active Task</span>
                </div>
              )}
            </div>

            {/* Table of Batch Jobs */}
            <div className="flex-1 overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px] bg-slate-950/40">
                    <th className="py-2.5 px-3">Job ID</th>
                    <th className="py-2.5 px-3">Status</th>
                    <th className="py-2.5 px-3">Documents</th>
                    <th className="py-2.5 px-3 text-right">Submitted At</th>
                  </tr>
                </thead>
                <tbody id="batch-jobs-tbody" className="divide-y divide-slate-800/60 font-mono">
                  {sessionJobs.length === 0 ? (
                    <tr>
                      <td colSpan={4} className="py-16 text-center text-slate-400 font-sans">
                        No batch jobs in current session. Submit a payload to begin.
                      </td>
                    </tr>
                  ) : (
                    sessionJobs.map((job) => (
                      <tr
                        key={job.jobId}
                        onClick={() => {
                          setInspectJobId(job.jobId);
                          setActiveJobId(job.jobId);
                        }}
                        className="hover:bg-slate-800/40 cursor-pointer transition"
                      >
                        <td className="py-3 px-3 font-semibold text-sky-400">
                          {job.jobId}
                        </td>
                        <td className="py-3 px-3">
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] uppercase font-semibold ${
                              job.status.includes('SUCCESS') || job.status.includes('COMPLETED')
                                ? 'bg-emerald-950 text-emerald-400 border border-emerald-800'
                                : job.status.includes('FAILED')
                                ? 'bg-rose-950 text-rose-400 border border-rose-800'
                                : 'bg-sky-950 text-sky-400 border border-sky-800'
                            }`}
                          >
                            {job.status}
                          </span>
                        </td>
                        <td className="py-3 px-3 text-slate-300">
                          {job.totalDocs} notes
                        </td>
                        <td className="py-3 px-3 text-right text-slate-400 text-[11px]">
                          {job.createdAt}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
