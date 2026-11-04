/**
 * MedText2KG Clinical Workstation — ES6 Frontend Application Logic
 * Integrates directly with FastAPI v4 REST Endpoints.
 * Zero external CDN dependencies.
 */

// Application State
const state = {
  activeToken: 'test_token_physician',
  cy: null,
  sessionDocsProcessed: 0,
  lastPipelineLatencyMs: null,
  selectedQuarantineRecord: null,
};

// Preset Clinical Cases for Workbench
const CLINICAL_PRESETS = {
  bronchitis: {
    docId: 'DOC-BRONCHITIS-001',
    text: 'A 54-year-old male presents with persistent cough, fatigue, and chest discomfort for 4 days. Diagnosed with acute bronchitis. Prescribed amoxicillin 500mg and rest.'
  },
  pneumonia: {
    docId: 'DOC-PNEUMONIA-002',
    text: 'Patient exhibits high fever of 39.2C, productive cough with purulent sputum, and dyspnea. Chest radiography confirms bacterial pneumonia. Patient initiated on azithromycin.'
  },
  influenza: {
    docId: 'DOC-FLU-003',
    text: 'The patient complains of sudden onset of chills, body ache, severe headache, and sore throat. Clinical impression: Influenza. Advised oseltamivir and hydration.'
  },
  phi_test: {
    docId: 'DOC-PHI-TEST-004',
    text: 'Patient John Doe (DOB: 1982-05-14, SSN: 000-12-3456, Phone: 555-0199) was admitted to St. Jude Hospital on 2026-10-12 complaining of fever and acute fatigue.'
  }
};

// Initialization on DOM Ready
document.addEventListener('DOMContentLoaded', () => {
  initHealthChecker();
  initAuthRoleSelector();
  initTabNavigation();
  initWorkbench();
  initQuarantine();
  initBatchQueue();
  initGraphExplorer();
  initProfiling();
});

// -------------------------------------------------------------
// HTTP Client Utility
// -------------------------------------------------------------
async function apiFetch(endpoint, options = {}) {
  const headers = {
    'Content-Type': 'application/json',
    'Authorization': `Bearer ${state.activeToken}`,
    ...(options.headers || {})
  };

  try {
    const response = await fetch(endpoint, { ...options, headers });
    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      const errorMsg = data?.detail?.message || data?.detail || `HTTP Error ${response.status}`;
      throw new Error(typeof errorMsg === 'string' ? errorMsg : JSON.stringify(errorMsg));
    }
    return data;
  } catch (err) {
    // Note: Do NOT log raw payload or PHI to console
    console.error(`[API Error] Request failed on ${endpoint}:`, err.message);
    throw err;
  }
}

// -------------------------------------------------------------
// Live Health Checker (/health/ready)
// -------------------------------------------------------------
function initHealthChecker() {
  async function checkHealth() {
    const dotApi = document.getElementById('dot-api');
    const valApi = document.getElementById('val-api');
    const dotNeo = document.getElementById('dot-neo4j');
    const valNeo = document.getElementById('val-neo4j');
    const dotRed = document.getElementById('dot-redis');
    const valRed = document.getElementById('val-redis');

    try {
      const res = await fetch('/health/ready');
      const data = await res.json();

      if (res.ok && data.status === 'ready') {
        dotApi.className = 'status-dot ok';
        valApi.textContent = 'ONLINE';

        const neo = data.components?.neo4j;
        if (neo?.status === 'ok') {
          dotNeo.className = 'status-dot ok';
          valNeo.textContent = `${neo.latency_ms} ms`;
        } else {
          dotNeo.className = 'status-dot error';
          valNeo.textContent = 'DOWN';
        }

        const red = data.components?.redis;
        if (red?.status === 'ok') {
          dotRed.className = 'status-dot ok';
          valRed.textContent = `${red.latency_ms} ms`;
        } else {
          dotRed.className = 'status-dot error';
          valRed.textContent = 'DOWN';
        }
      } else {
        dotApi.className = 'status-dot error';
        valApi.textContent = 'DEGRADED';
      }
    } catch {
      dotApi.className = 'status-dot error';
      valApi.textContent = 'UNREACHABLE';
    }
  }

  checkHealth();
  setInterval(checkHealth, 8000);
}

// -------------------------------------------------------------
// Authentication / Role Selector
// -------------------------------------------------------------
function initAuthRoleSelector() {
  const roleSelect = document.getElementById('role-select');
  const reviewerBadge = document.getElementById('active-reviewer-badge');

  roleSelect.addEventListener('change', (e) => {
    state.activeToken = e.target.value;
    const selectedText = e.target.options[e.target.selectedIndex].text;
    showToast(`Role switched to: ${selectedText.split(' (')[0]}`, 'info');

    if (reviewerBadge) {
      reviewerBadge.textContent = `Reviewer: ${e.target.value.replace('test_token_', '').toUpperCase()}`;
    }
  });
}

// -------------------------------------------------------------
// Tab Navigation
// -------------------------------------------------------------
function initTabNavigation() {
  const buttons = document.querySelectorAll('.tab-btn');
  const panels = document.querySelectorAll('.tab-panel');

  buttons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetTab = btn.getAttribute('data-tab');

      buttons.forEach(b => b.classList.remove('active'));
      panels.forEach(p => p.classList.remove('active'));

      btn.classList.add('active');
      const panel = document.getElementById(`tab-${targetTab}`);
      if (panel) panel.classList.add('active');

      if (targetTab === 'graph' && state.cy) {
        setTimeout(() => {
          state.cy.resize();
          state.cy.fit();
        }, 100);
      } else if (targetTab === 'quarantine') {
        loadQuarantineQueue();
      }
    });
  });
}

// -------------------------------------------------------------
// Tab 1: Clinical Narrative Workbench
// -------------------------------------------------------------
function initWorkbench() {
  const narrativeInput = document.getElementById('narrative-input');
  const docIdInput = document.getElementById('doc-id-input');
  const presetsSelect = document.getElementById('narrative-presets');
  const btnProcess = document.getElementById('btn-process-narrative');
  const btnClear = document.getElementById('btn-clear-narrative');
  const spinner = document.getElementById('process-spinner');
  const deidPreview = document.getElementById('deid-preview');
  const entitiesTbody = document.getElementById('entities-tbody');
  const btnViewInGraph = document.getElementById('btn-view-in-graph');
  const provenanceSummary = document.getElementById('provenance-summary');
  const statusText = document.getElementById('pipeline-status-text');

  presetsSelect.addEventListener('change', (e) => {
    const preset = CLINICAL_PRESETS[e.target.value];
    if (preset) {
      docIdInput.value = preset.docId;
      narrativeInput.value = preset.text;
    }
  });

  btnClear.addEventListener('click', () => {
    narrativeInput.value = '';
    docIdInput.value = `DOC-${Date.now().toString().slice(-4)}`;
    deidPreview.textContent = 'No narrative processed yet.';
    entitiesTbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 1.5rem;">No entities extracted yet.</td></tr>';
    btnViewInGraph.disabled = true;
    provenanceSummary.textContent = 'Provenance: N/A';
    statusText.textContent = 'Awaiting pipeline execution';
  });

  btnProcess.addEventListener('click', async () => {
    const text = narrativeInput.value.trim();
    const docId = docIdInput.value.trim() || `DOC-${Date.now()}`;
    const deidentify = document.getElementById('chk-deid').checked;
    const persist = document.getElementById('chk-persist').checked;

    if (!text) {
      showToast('Please enter a clinical narrative to process.', 'warning');
      return;
    }

    btnProcess.disabled = true;
    spinner.style.display = 'inline-block';
    statusText.textContent = 'Executing end-to-end clinical pipeline...';

    const t0 = performance.now();

    try {
      const result = await apiFetch('/api/v1/pipeline/process', {
        method: 'POST',
        body: JSON.stringify({
          text,
          document_id: docId,
          deidentify,
          persist
        })
      });

      const latencyMs = Math.round(performance.now() - t0);
      state.lastPipelineLatencyMs = latencyMs;
      state.sessionDocsProcessed += 1;
      updateProfilingStats();

      // Populate De-ID Preview
      deidPreview.textContent = result.deidentified_text || '(Original text retained)';

      // Populate Entities Table
      const entities = result.entities || [];
      if (entities.length === 0) {
        entitiesTbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 1.5rem;">No entities identified.</td></tr>';
      } else {
        entitiesTbody.innerHTML = entities.map(e => `
          <tr>
            <td><strong>${escapeHtml(e.surface_form || e.name || '-')}</strong></td>
            <td><span class="badge badge-${getBadgeColor(e.type)}">${escapeHtml(e.type || 'Entity')}</span></td>
            <td><code>${escapeHtml(e.canonical_id || e.canonical_name || '-')}</code></td>
            <td>${Math.round((e.confidence_score || 1.0) * 100)}%</td>
            <td>${e.start_offset !== null && e.end_offset !== null ? `[${e.start_offset}:${e.end_offset}]` : 'N/A'}</td>
          </tr>
        `).join('');
      }

      provenanceSummary.textContent = `Provenance: ${entities.length} entities, ${result.relations?.length || 0} relations • Latency: ${latencyMs} ms`;
      statusText.textContent = `Completed in ${latencyMs} ms ${persist ? '• Persisted to Neo4j' : ''}`;
      btnViewInGraph.disabled = false;
      showToast(`Successfully processed document ${docId}`, 'success');

    } catch (err) {
      statusText.textContent = `Pipeline failed: ${err.message}`;
      showToast(`Pipeline execution failed: ${err.message}`, 'error');
    } finally {
      btnProcess.disabled = false;
      spinner.style.display = 'none';
    }
  });

  btnViewInGraph.addEventListener('click', () => {
    const docId = docIdInput.value.trim();
    if (!docId) return;

    // Switch to graph tab and trigger search
    const graphTabBtn = document.querySelector('[data-tab="graph"]');
    if (graphTabBtn) graphTabBtn.click();

    document.getElementById('graph-doc-id').value = docId;
    document.getElementById('btn-fetch-graph').click();
  });
}

// -------------------------------------------------------------
// Tab 2: Quarantine & Safety Review (HITL)
// -------------------------------------------------------------
async function loadQuarantineQueue() {
  const tbody = document.getElementById('quarantine-tbody');
  const countBadge = document.getElementById('quarantine-count');

  try {
    const data = await apiFetch('/api/v1/quarantine/');
    const records = data.records || [];
    state.quarantineRecords = records;
    countBadge.textContent = records.length;

    if (records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--text-muted); padding: 2rem;">No quarantined records found.</td></tr>';
      return;
    }

    tbody.innerHTML = records.map(r => `
      <tr>
        <td><code>${escapeHtml(r.record_id)}</code></td>
        <td>${escapeHtml(r.document_id || '-')}</td>
        <td><span style="color: var(--accent-rose); font-size: 0.78rem;">${escapeHtml(r.reason || 'Safety Violation')}</span></td>
        <td>${Math.round((r.confidence_score || 0) * 100)}%</td>
        <td><span class="badge badge-${r.status === 'PENDING' ? 'amber' : r.status === 'APPROVED' ? 'emerald' : 'rose'}">${escapeHtml(r.status)}</span></td>
        <td>
          <button class="btn btn-secondary btn-select-quarantine" data-id="${r.record_id}" style="font-size: 0.72rem; padding: 2px 8px;">
            Review
          </button>
        </td>
      </tr>
    `).join('');

    // Attach click listeners to review buttons
    document.querySelectorAll('.btn-select-quarantine').forEach(b => {
      b.addEventListener('click', () => {
        const recordId = b.getAttribute('data-id');
        const rec = state.quarantineRecords.find(x => x.record_id === recordId);
        if (rec) selectQuarantineRecord(rec);
      });
    });

  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--accent-rose); padding: 1.5rem;">Failed to fetch quarantine queue: ${err.message}</td></tr>`;
  }
}

function selectQuarantineRecord(rec) {
  state.selectedQuarantineRecord = rec;
  document.getElementById('quarantine-detail-empty').style.display = 'none';
  const detailView = document.getElementById('quarantine-detail-view');
  detailView.style.display = 'flex';

  document.getElementById('q-detail-id').textContent = rec.record_id;
  document.getElementById('q-detail-status').textContent = rec.status;
  document.getElementById('q-detail-doc').textContent = rec.document_id || 'N/A';
  document.getElementById('q-detail-score').textContent = `${Math.round((rec.confidence_score || 0) * 100)}%`;
  document.getElementById('q-detail-reason').textContent = rec.reason;

  const payloadPreview = rec.draft_payload ? JSON.stringify(rec.draft_payload, null, 2) : 'No payload details available.';
  document.getElementById('q-detail-payload').textContent = payloadPreview;
  document.getElementById('q-reject-reason').value = '';
}

function initQuarantine() {
  document.getElementById('btn-refresh-quarantine').addEventListener('click', loadQuarantineQueue);

  // Reviewer anti-spoofing in action: We do NOT send reviewer_id from client!
  document.getElementById('btn-approve-quarantine').addEventListener('click', async () => {
    if (!state.selectedQuarantineRecord) return;
    const recId = state.selectedQuarantineRecord.record_id;

    try {
      await apiFetch(`/api/v1/quarantine/${recId}/review`, {
        method: 'POST',
        body: JSON.stringify({ action: 'approve' })
      });
      showToast(`Record ${recId} approved and ingested into Knowledge Graph!`, 'success');
      loadQuarantineQueue();
      document.getElementById('quarantine-detail-view').style.display = 'none';
      document.getElementById('quarantine-detail-empty').style.display = 'block';
    } catch (err) {
      showToast(`Failed to approve record: ${err.message}`, 'error');
    }
  });

  document.getElementById('btn-reject-quarantine').addEventListener('click', async () => {
    if (!state.selectedQuarantineRecord) return;
    const recId = state.selectedQuarantineRecord.record_id;
    const notes = document.getElementById('q-reject-reason').value.trim();

    try {
      await apiFetch(`/api/v1/quarantine/${recId}/review`, {
        method: 'POST',
        body: JSON.stringify({
          action: 'reject',
          notes: notes || 'Rejected during clinical adjudication'
        })
      });
      showToast(`Record ${recId} rejected and routed to audit log.`, 'info');
      loadQuarantineQueue();
      document.getElementById('quarantine-detail-view').style.display = 'none';
      document.getElementById('quarantine-detail-empty').style.display = 'block';
    } catch (err) {
      showToast(`Failed to reject record: ${err.message}`, 'error');
    }
  });
}

// -------------------------------------------------------------
// Tab 3: Batch & Task Queue Monitor
// -------------------------------------------------------------
function initBatchQueue() {
  const batchInput = document.getElementById('batch-input');
  const btnSubmit = document.getElementById('btn-submit-batch');
  const prioritySelect = document.getElementById('batch-priority');
  const prefixInput = document.getElementById('batch-doc-prefix');
  const inspectInput = document.getElementById('inspect-job-id');
  const btnInspect = document.getElementById('btn-inspect-job');
  const inspectResult = document.getElementById('job-inspect-result');

  btnSubmit.addEventListener('click', async () => {
    let raw = batchInput.value.trim();
    if (!raw) {
      showToast('Please provide batch items to enqueue.', 'warning');
      return;
    }

    let items = [];
    try {
      items = JSON.parse(raw);
      if (!Array.isArray(items)) items = [items];
    } catch {
      items = raw.split('\n').map(s => s.trim()).filter(s => s.length > 0);
    }

    const payloadItems = items.map((item, idx) => {
      if (typeof item === 'string') {
        return {
          document_id: `${prefixInput.value || 'BATCH-'}${Date.now()}-${idx + 1}`,
          text: item
        };
      }
      return item;
    });

    try {
      const res = await apiFetch('/api/v1/jobs/submit', {
        method: 'POST',
        body: JSON.stringify({
          items: payloadItems,
          priority: prioritySelect.value
        })
      });

      showToast(`Batch job submitted successfully: ${res.job_id}`, 'success');
      inspectInput.value = res.job_id;
      inspectJob(res.job_id);

      // Increment pending count visually
      const pendingEl = document.getElementById('val-queue-pending');
      pendingEl.textContent = parseInt(pendingEl.textContent || '0') + 1;
    } catch (err) {
      showToast(`Batch job submission failed: ${err.message}`, 'error');
    }
  });

  async function inspectJob(jobId) {
    if (!jobId) return;
    inspectResult.innerHTML = '<span class="spinner"></span> Polling job status...';

    try {
      const data = await apiFetch(`/api/v1/jobs/${jobId}`);
      inspectResult.innerHTML = `
        <div style="display: flex; justify-content: space-between; margin-bottom: 4px;">
          <strong>Job ID:</strong> <code>${escapeHtml(data.job_id)}</code>
          <span class="badge badge-${data.status === 'COMPLETED' ? 'emerald' : data.status === 'FAILED' ? 'rose' : 'amber'}">${escapeHtml(data.status)}</span>
        </div>
        <div>Progress: ${data.processed_items || 0} / ${data.total_items || 0} items processed</div>
        ${data.error_message ? `<div style="color: var(--accent-rose); margin-top: 4px;">Error: ${escapeHtml(data.error_message)}</div>` : ''}
      `;
    } catch (err) {
      inspectResult.innerHTML = `<span style="color: var(--accent-rose);">Failed to inspect job: ${err.message}</span>`;
    }
  }

  btnInspect.addEventListener('click', () => {
    inspectJob(inspectInput.value.trim());
  });

  document.getElementById('btn-poll-jobs').addEventListener('click', () => {
    if (inspectInput.value.trim()) {
      inspectJob(inspectInput.value.trim());
    }
    showToast('Task queue refreshed.', 'info');
  });
}

// -------------------------------------------------------------
// Tab 4: Knowledge Graph Explorer (Cytoscape.js)
// -------------------------------------------------------------
function initGraphExplorer() {
  const container = document.getElementById('cy');
  if (!container || typeof cytoscape === 'undefined') return;

  state.cy = cytoscape({
    container,
    style: [
      {
        selector: 'node',
        style: {
          'label': 'data(label_text)',
          'color': '#f8fafc',
          'font-size': '11px',
          'text-valign': 'center',
          'text-halign': 'center',
          'background-color': '#8b5cf6',
          'width': '52px',
          'height': '52px',
          'border-width': '2px',
          'border-color': 'rgba(255, 255, 255, 0.2)'
        }
      },
      {
        selector: 'node[type = "Disease"]',
        style: { 'background-color': '#f43f5e' }
      },
      {
        selector: 'node[type = "Symptom"]',
        style: { 'background-color': '#f59e0b' }
      },
      {
        selector: 'node[type = "Drug"]',
        style: { 'background-color': '#10b981' }
      },
      {
        selector: 'node[type = "Patient"]',
        style: { 'background-color': '#06b6d4' }
      },
      {
        selector: 'edge',
        style: {
          'width': 2,
          'line-color': '#475569',
          'target-arrow-color': '#475569',
          'target-arrow-shape': 'triangle',
          'curve-style': 'bezier',
          'label': 'data(relation)',
          'font-size': '9px',
          'color': '#94a3b8',
          'text-rotation': 'autorotate'
        }
      },
      {
        selector: ':selected',
        style: {
          'border-color': '#06b6d4',
          'border-width': '4px',
          'line-color': '#06b6d4',
          'target-arrow-color': '#06b6d4'
        }
      }
    ],
    elements: [],
    layout: { name: 'cose' }
  });

  // Node selection inspector
  state.cy.on('tap', 'node', (evt) => {
    const node = evt.target;
    const d = node.data();
    const detailPanel = document.getElementById('graph-node-detail');

    detailPanel.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <h3 style="font-size: 1.1rem; color: var(--text-primary);">${escapeHtml(d.name || d.id)}</h3>
        <span class="badge badge-${getBadgeColor(d.type)}">${escapeHtml(d.type || 'Entity')}</span>
      </div>
      <div style="font-size: 0.82rem; display: flex; flex-direction: column; gap: 0.4rem;">
        <div><strong>Node ID:</strong> <code>${escapeHtml(d.id)}</code></div>
        <div><strong>Canonical Concept:</strong> <code>${escapeHtml(d.canonical_id || 'Unmapped')}</code></div>
        <div><strong>Extraction Confidence:</strong> ${Math.round((d.confidence_score || 1.0) * 100)}%</div>
      </div>
    `;
  });

  // Controls
  document.getElementById('graph-btn-zoom-in').addEventListener('click', () => {
    state.cy.zoom(state.cy.zoom() * 1.2);
  });

  document.getElementById('graph-btn-zoom-out').addEventListener('click', () => {
    state.cy.zoom(state.cy.zoom() * 0.8);
  });

  document.getElementById('graph-btn-fit').addEventListener('click', () => {
    state.cy.fit();
  });

  // Fetch Subgraph
  document.getElementById('btn-fetch-graph').addEventListener('click', async () => {
    const docId = document.getElementById('graph-doc-id').value.trim();
    const depth = document.getElementById('graph-depth').value;
    const maxNodes = document.getElementById('graph-max-nodes').value;

    const queryParams = new URLSearchParams({
      depth,
      limit_nodes: maxNodes
    });

    const endpoint = docId
      ? `/api/v1/graph/subgraph/${encodeURIComponent(docId)}?${queryParams.toString()}`
      : `/api/v1/graph/subgraph?${queryParams.toString()}`;

    try {
      const data = await apiFetch(endpoint);
      renderGraphElements(data);
      const truncNote = data.truncated ? ' (truncated by safety limits)' : '';
      showToast(`Loaded ${data.nodes?.length || 0} nodes, ${data.edges?.length || 0} relationships${truncNote}.`, 'success');
    } catch (err) {
      showToast(`Failed to load knowledge graph: ${err.message}`, 'error');
    }
  });
}

function renderGraphElements(subgraphData) {
  if (!state.cy) return;

  const elements = [];

  (subgraphData.nodes || []).forEach(n => {
    elements.push({
      data: {
        id: n.id,
        name: n.name || n.id,
        label_text: n.name || n.id,
        type: n.label || 'Entity',
        canonical_id: n.canonical_id,
        confidence_score: n.confidence_score
      }
    });
  });

  (subgraphData.edges || []).forEach((e, idx) => {
    elements.push({
      data: {
        id: `e_${idx}`,
        source: e.source,
        target: e.target,
        relation: e.relation_type,
        confidence: e.confidence
      }
    });
  });

  state.cy.elements().remove();
  state.cy.add(elements);
  state.cy.layout({ name: 'cose', animate: false }).run();
  state.cy.fit();
}

// -------------------------------------------------------------
// Tab 5: System Profiling & Benchmark
// -------------------------------------------------------------
function initProfiling() {
  updateProfilingStats();
}

function updateProfilingStats() {
  const liveLatEl = document.getElementById('prof-live-latency');
  const sessionDocsEl = document.getElementById('prof-session-docs');

  if (state.lastPipelineLatencyMs !== null) {
    liveLatEl.textContent = `${state.lastPipelineLatencyMs} ms`;
  }
  sessionDocsEl.textContent = state.sessionDocsProcessed.toString();
}

// -------------------------------------------------------------
// Utility Functions
// -------------------------------------------------------------
function getBadgeColor(type) {
  switch (type) {
    case 'Disease': return 'rose';
    case 'Symptom': return 'amber';
    case 'Drug': return 'emerald';
    case 'Patient': return 'cyan';
    default: return 'purple';
  }
}

function escapeHtml(str) {
  if (typeof str !== 'string') return str;
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = message;

  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(100%)';
    toast.style.transition = 'all 0.3s ease-in';
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}
