/**
 * MedText2KG Clinical Workstation — ES6 Frontend Application Logic
 * Integrates directly with FastAPI v4 REST Endpoints.
 * Zero external CDN dependencies.
 */

// Application State
const state = {
  activeToken: 'test_token_physician',
  cy: null,
  lastProcessedDocId: null, // G-DATA-02: Synchronized document ID for Graph Explorer
  sessionDocsProcessed: 0,
  lastPipelineLatencyMs: null,
  selectedQuarantineRecord: null,
  quarantineFilter: 'PENDING',
  quarantineOffset: 0,
  quarantineLimit: 20,
  quarantineTotal: 0,
  quarantineRecords: [],
  sessionJobs: [],
  sessionJobsSubmitted: 0,
  sessionCompletedJobIds: new Set(),
  sessionFailedJobIds: new Set(),
  sessionNotFoundJobIds: new Set(),
  batchPollingIntervalId: null,
  isBatchPollingRunning: false,
  isSubmittingBatch: false,
  consecutiveBatchPollErrors: 0,
  batchStatusFilter: 'ALL',
  dashboardPollingIntervalId: null,
  isDashboardPollingRunning: false,
  consecutiveDashboardPollErrors: 0,
  healthPollingIntervalId: null,
};

if (typeof window !== 'undefined') {
  window.state = state;
}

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

// Initialization on DOM Ready (guarded for Node / test environments)
if (typeof window !== 'undefined' && typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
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
}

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
      const err = new Error(typeof errorMsg === 'string' ? errorMsg : JSON.stringify(errorMsg));
      err.status = response.status;
      throw err;
    }
    return data;
  } catch (err) {
    // Note: Do NOT log raw payload or PHI to console
    console.error(`[API Error] Request failed on ${endpoint}:`, err.message);
    throw err;
  }
}

// -------------------------------------------------------------
// Live Health Checker (/health/ready) — G-UX-03 Visibility Lifecycle
// -------------------------------------------------------------
function initHealthChecker() {
  let intervalId = null;
  let isHealthChecking = false;

  async function checkHealth() {
    // G-UX-03: Pause polling while browser tab is hidden/backgrounded
    if (typeof document !== 'undefined' && document.hidden) {
      return;
    }
    // Prevent overlapping network requests
    if (isHealthChecking) return;
    isHealthChecking = true;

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
        if (dotApi) dotApi.className = 'status-dot ok';
        if (valApi) valApi.textContent = 'ONLINE';

        const neo = data.components?.neo4j;
        if (neo?.status === 'ok') {
          if (dotNeo) dotNeo.className = 'status-dot ok';
          if (valNeo) valNeo.textContent = `${neo.latency_ms} ms`;
        } else {
          if (dotNeo) dotNeo.className = 'status-dot error';
          if (valNeo) valNeo.textContent = 'DOWN';
        }

        const red = data.components?.redis;
        if (red?.status === 'ok') {
          if (dotRed) dotRed.className = 'status-dot ok';
          if (valRed) valRed.textContent = `${red.latency_ms} ms`;
        } else {
          if (dotRed) dotRed.className = 'status-dot error';
          if (valRed) valRed.textContent = 'DOWN';
        }
      } else {
        if (dotApi) dotApi.className = 'status-dot error';
        if (valApi) valApi.textContent = 'DEGRADED';
      }
    } catch {
      if (dotApi) dotApi.className = 'status-dot error';
      if (valApi) valApi.textContent = 'UNREACHABLE';
    } finally {
      isHealthChecking = false;
    }
  }

  function startHealthPolling() {
    if (typeof document !== 'undefined' && document.hidden) {
      return;
    }
    if (intervalId !== null) {
      return;
    }
    intervalId = setInterval(checkHealth, 8000);
    state.healthPollingIntervalId = intervalId;
  }

  function stopHealthPolling() {
    if (intervalId !== null) {
      clearInterval(intervalId);
      intervalId = null;
      state.healthPollingIntervalId = null;
    }
  }

  // Initial lifecycle evaluation
  const isInitiallyHidden = typeof document !== 'undefined' && document.hidden;
  if (!isInitiallyHidden) {
    checkHealth();
    startHealthPolling();
  }

  // G-UX-03: Explicit pause/resume on visibility change
  if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        stopHealthPolling();
      } else {
        checkHealth();
        startHealthPolling();
      }
    });
  }

  return {
    checkHealth,
    startHealthPolling,
    stopHealthPolling,
    getIntervalId: () => intervalId,
    getIsHealthChecking: () => isHealthChecking
  };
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

    // Refresh telemetry and audit trail with new credentials
    loadSystemHealth();
    loadGraphStats();
    loadAuditRecords();

    // If Quarantine Tab is active, refresh queue and update adjudication controls
    const quarantineTab = document.getElementById('tab-quarantine');
    if (quarantineTab && quarantineTab.classList.contains('active')) {
      loadQuarantineQueue();
    }
    if (state.selectedQuarantineRecord) {
      updateQuarantineAuthorization(state.selectedQuarantineRecord);
    }
  });
}

// -------------------------------------------------------------
// Tab Navigation & Routing (G-UX-01, G-A11Y-01)
// -------------------------------------------------------------
const TAB_HASH_MAP = {
  workbench: '#workbench',
  quarantine: '#quarantine',
  batch: '#batch-monitor',
  graph: '#graph-explorer',
  profiling: '#system-dashboard'
};

const TAB_TITLE_MAP = {
  workbench: 'MedText2KG — Clinical Narrative Workbench',
  quarantine: 'MedText2KG — Quarantine & Safety Review',
  batch: 'MedText2KG — Batch & Task Queue Monitor',
  graph: 'MedText2KG — Knowledge Graph Explorer',
  profiling: 'MedText2KG — System Profiling & Benchmark'
};

const HASH_TAB_MAP = {
  '#workbench': 'workbench',
  '#quarantine': 'quarantine',
  '#batch-monitor': 'batch',
  '#batch': 'batch',
  '#graph-explorer': 'graph',
  '#graph': 'graph',
  '#system-dashboard': 'profiling',
  '#profiling': 'profiling'
};

function switchTab(targetTab, options = {}) {
  const {
    updateHash = true,
    triggerSideEffects = true,
    setFocus = false,
    isInitialRestore = false
  } = options;

  const buttons = document.querySelectorAll('.tab-btn');
  const panels = document.querySelectorAll('.tab-panel');

  // Verify target tab exists; fallback to 'workbench' if invalid
  const VALID_TABS = ['workbench', 'quarantine', 'batch', 'graph', 'profiling'];
  let validTab = VALID_TABS.includes(targetTab) ? targetTab : 'workbench';
  let targetBtn = document.querySelector(`.tab-btn[data-tab="${validTab}"]`);
  if (!targetBtn) {
    validTab = 'workbench';
    targetBtn = document.querySelector(`.tab-btn[data-tab="workbench"]`);
  }

  state.activeTab = validTab;

  // Synchronize document title with active tab (G-UX-04)
  if (typeof document !== 'undefined' && TAB_TITLE_MAP[validTab]) {
    document.title = TAB_TITLE_MAP[validTab];
  }

  // Update button active class, tabindex, and WAI-ARIA states
  buttons.forEach(btn => {
    const isTarget = btn === targetBtn;
    if (isTarget) {
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      btn.setAttribute('tabindex', '0');
      if (setFocus && typeof btn.focus === 'function') {
        btn.focus();
      }
    } else {
      btn.classList.remove('active');
      btn.setAttribute('aria-selected', 'false');
      btn.setAttribute('tabindex', '-1');
    }
  });

  // Update tab panel visibility
  panels.forEach(panel => {
    if (panel.id === `tab-${validTab}`) {
      panel.classList.add('active');
    } else {
      panel.classList.remove('active');
    }
  });

  // Synchronize URL hash without full reload
  if (updateHash && typeof window !== 'undefined' && window.location) {
    const targetHash = TAB_HASH_MAP[validTab] || `#${validTab}`;
    if (window.location.hash !== targetHash) {
      if (isInitialRestore) {
        if (window.history && typeof window.history.replaceState === 'function') {
          window.history.replaceState(null, '', targetHash);
        } else {
          window.location.hash = targetHash;
        }
      } else {
        window.location.hash = targetHash;
      }
    }
  }

  // Handle side-effects (polling, dynamic data loads, Cytoscape redraw)
  // G-UX-01 requirement: Never trigger unsolicited mutations/API calls on initial page restore
  if (triggerSideEffects && !isInitialRestore) {
    if (validTab === 'graph' && state.cy) {
      setTimeout(() => {
        state.cy.resize();
        state.cy.fit();
      }, 100);
    } else if (validTab === 'quarantine') {
      loadQuarantineQueue();
    } else if (validTab === 'batch') {
      renderBatchJobsTable();
      startBatchPolling();
    } else if (validTab === 'profiling') {
      updateProfilingStats();
      loadSystemHealth();
      loadGraphStats();
      loadAuditRecords();
      startDashboardPolling();
    }

    if (targetTab !== 'batch') {
      stopBatchPolling();
    }
    if (targetTab !== 'profiling') {
      stopDashboardPolling();
    }
  } else if (validTab === 'graph' && state.cy) {
    setTimeout(() => {
      if (state.cy) {
        state.cy.resize();
        state.cy.fit();
      }
    }, 100);
  }
}

function initTabNavigation() {
  const buttons = document.querySelectorAll('.tab-btn');

  buttons.forEach(btn => {
    // Click navigation
    btn.addEventListener('click', () => {
      const targetTab = btn.getAttribute('data-tab');
      switchTab(targetTab, { updateHash: true, triggerSideEffects: true, setFocus: false });
    });

    // Keyboard navigation (WAI-ARIA APG Tabs with Automatic Activation)
    btn.addEventListener('keydown', (e) => {
      const tabs = Array.from(document.querySelectorAll('.tab-btn'));
      const currentIndex = tabs.indexOf(btn);
      let targetIndex = -1;

      if (e.key === 'ArrowRight') {
        e.preventDefault();
        targetIndex = (currentIndex + 1) % tabs.length;
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        targetIndex = (currentIndex - 1 + tabs.length) % tabs.length;
      } else if (e.key === 'Home') {
        e.preventDefault();
        targetIndex = 0;
      } else if (e.key === 'End') {
        e.preventDefault();
        targetIndex = tabs.length - 1;
      }

      if (targetIndex !== -1 && tabs[targetIndex]) {
        const nextTabBtn = tabs[targetIndex];
        const targetTab = nextTabBtn.getAttribute('data-tab');
        switchTab(targetTab, { updateHash: true, triggerSideEffects: true, setFocus: true });
      }
    });
  });

  // Browser Back/Forward navigation listener
  if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
    window.addEventListener('hashchange', () => {
      const currentHash = window.location.hash;
      const targetTab = HASH_TAB_MAP[currentHash] || 'workbench';
      if (state.activeTab !== targetTab) {
        switchTab(targetTab, { updateHash: false, triggerSideEffects: true, setFocus: false });
      }
    });
  }

  // Restore active tab from initial URL hash on page load
  let initialTab = 'workbench';
  if (typeof window !== 'undefined' && window.location && window.location.hash) {
    const rawHash = window.location.hash;
    if (HASH_TAB_MAP[rawHash]) {
      initialTab = HASH_TAB_MAP[rawHash];
    }
  }

  switchTab(initialTab, {
    updateHash: false,
    triggerSideEffects: false,
    setFocus: false,
    isInitialRestore: true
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
  const relationsTbody = document.getElementById('relations-tbody');
  const relationsCountBadge = document.getElementById('relations-count-badge');
  const quarantineBanner = document.getElementById('quarantine-warning-banner');
  const quarantineReason = document.getElementById('quarantine-warning-reason');
  const btnGotoQuarantine = document.getElementById('btn-goto-quarantine');
  const btnViewInGraph = document.getElementById('btn-view-in-graph');
  if (btnViewInGraph) {
    btnViewInGraph.disabled = true;
  }
  const provenanceSummary = document.getElementById('provenance-summary');
  const statusText = document.getElementById('pipeline-status-text');
  const statusBadges = document.getElementById('status-badges');
  const charCounter = document.getElementById('char-counter');
  const validationMsg = document.getElementById('narrative-validation-msg');

  function updateCharCounter() {
    const rawVal = narrativeInput.value || '';
    const len = rawVal.length;
    if (charCounter) {
      charCounter.textContent = `${len.toLocaleString()} / 10,000`;
      if (len > 10000) {
        charCounter.classList.add('limit-exceeded');
      } else {
        charCounter.classList.remove('limit-exceeded');
      }
    }

    if (len > 10000) {
      if (validationMsg) {
        validationMsg.textContent = `Character limit exceeded: ${len.toLocaleString()} characters (maximum 10,000 allowed). Please shorten your clinical note.`;
        validationMsg.classList.remove('hidden');
      }
      btnProcess.disabled = true;
    } else {
      if (validationMsg && !validationMsg.dataset.backendError) {
        validationMsg.textContent = '';
        validationMsg.classList.add('hidden');
      }
      btnProcess.disabled = false;
    }
  }

  narrativeInput.addEventListener('input', updateCharCounter);

  presetsSelect.addEventListener('change', (e) => {
    const preset = CLINICAL_PRESETS[e.target.value];
    if (preset) {
      docIdInput.value = preset.docId;
      narrativeInput.value = preset.text;
      updateCharCounter();
    }
  });

  btnClear.addEventListener('click', () => {
    narrativeInput.value = '';
    docIdInput.value = `DOC-${Date.now().toString().slice(-4)}`;
    // G-UX-02: Reset preset selector on Clear
    if (presetsSelect) {
      presetsSelect.value = '';
    }
    if (validationMsg) {
      validationMsg.textContent = '';
      validationMsg.classList.add('hidden');
    }
    updateCharCounter();
    deidPreview.textContent = 'No narrative processed yet.';
    entitiesTbody.innerHTML = '<tr><td colspan="5" class="table-empty-cell">No entities extracted yet.</td></tr>';
    if (relationsTbody) {
      relationsTbody.innerHTML = '<tr><td colspan="5" class="table-empty-cell">No relationships extracted yet.</td></tr>';
    }
    if (relationsCountBadge) {
      relationsCountBadge.textContent = '0 relations';
    }
    if (quarantineBanner) {
      quarantineBanner.classList.add('hidden');
    }
    if (statusBadges) {
      statusBadges.innerHTML = '';
    }
    // G-DATA-02: Reset processed document state on clear
    state.lastProcessedDocId = null;
    btnViewInGraph.disabled = true;
    provenanceSummary.textContent = 'Provenance: N/A';
    statusText.textContent = 'Awaiting pipeline execution';
  });

  if (btnGotoQuarantine) {
    btnGotoQuarantine.addEventListener('click', () => {
      const quarantineTabBtn = document.querySelector('[data-tab="quarantine"]');
      if (quarantineTabBtn) quarantineTabBtn.click();
    });
  }

  btnProcess.addEventListener('click', async () => {
    const rawVal = narrativeInput.value || '';
    const text = rawVal.trim();
    const docId = docIdInput.value.trim() || `DOC-${Date.now()}`;
    const deidentify = document.getElementById('chk-deid').checked;
    const persist = document.getElementById('chk-persist').checked;

    if (!text) {
      if (validationMsg) {
        validationMsg.textContent = 'Clinical narrative cannot be blank. Please enter clinical notes.';
        validationMsg.classList.remove('hidden');
      }
      showToast('Please enter a clinical narrative to process.', 'warning');
      narrativeInput.focus();
      return;
    }

    if (rawVal.length > 10000) {
      if (validationMsg) {
        validationMsg.textContent = `Input length (${rawVal.length.toLocaleString()} characters) exceeds maximum limit of 10,000 characters.`;
        validationMsg.classList.remove('hidden');
      }
      showToast('Narrative exceeds 10,000 character limit.', 'error');
      return;
    }

    if (validationMsg) {
      validationMsg.textContent = '';
      validationMsg.classList.add('hidden');
      delete validationMsg.dataset.backendError;
    }

    btnProcess.disabled = true;
    btnViewInGraph.disabled = true;
    spinner.style.display = 'inline-block';
    statusText.textContent = 'Executing end-to-end clinical pipeline...';
    if (statusBadges) {
      statusBadges.innerHTML = '<span class="badge badge-cyan">PROCESSING</span>';
    }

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
      deidPreview.textContent = result.deidentified_text || result.sanitized_text || '(Original text retained)';

      // Populate Entities Table
      const entities = result.entities || result.nodes || [];
      if (entities.length === 0) {
        entitiesTbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 1.25rem;">No entities identified.</td></tr>';
      } else {
        entitiesTbody.innerHTML = entities.map(e => {
          const label = e.label || e.type || 'Entity';
          const span = e.provenance_offsets ? `[${e.provenance_offsets[0]}:${e.provenance_offsets[1]}]` : (e.start_offset !== undefined && e.start_offset !== null ? `[${e.start_offset}:${e.end_offset}]` : 'N/A');
          const conf = formatConfidence(e.confidence_score);
          return `
            <tr>
              <td><strong>${escapeHtml(e.surface_form || e.name || '-')}</strong></td>
              <td><span class="badge badge-${getBadgeColor(label)}">${escapeHtml(label)}</span></td>
              <td><code>${escapeHtml(e.canonical_id || e.canonical_name || '-')}</code></td>
              <td>${conf}</td>
              <td>${span}</td>
            </tr>
          `;
        }).join('');
      }

      // Populate Extracted Relationships Table
      const relations = result.relations || result.edges || [];
      const nodeMap = new Map(entities.map(e => [e.id, e.name || e.surface_form || e.id]));
      if (relationsCountBadge) {
        relationsCountBadge.textContent = `${relations.length} ${relations.length === 1 ? 'relation' : 'relations'}`;
      }
      if (relationsTbody) {
        if (relations.length === 0) {
          relationsTbody.innerHTML = '<tr><td colspan="5" style="text-align: center; color: var(--text-muted); padding: 1.25rem;">No clinical relationships extracted.</td></tr>';
        } else {
          relationsTbody.innerHTML = relations.map(r => {
            const srcName = nodeMap.get(r.source_id) || r.source_id;
            const tgtName = nodeMap.get(r.target_id) || r.target_id;
            const span = r.provenance_offsets ? `[${r.provenance_offsets[0]}:${r.provenance_offsets[1]}]` : 'N/A';
            const conf = formatConfidence(r.confidence);
            return `
              <tr>
                <td><strong>${escapeHtml(srcName)}</strong> <span style="font-size: 0.72rem; color: var(--text-muted);">(${escapeHtml(r.source_id)})</span></td>
                <td><span class="badge badge-purple">${escapeHtml(r.relation_type)}</span></td>
                <td><strong>${escapeHtml(tgtName)}</strong> <span style="font-size: 0.72rem; color: var(--text-muted);">(${escapeHtml(r.target_id)})</span></td>
                <td>${conf}</td>
                <td>${span}</td>
              </tr>
            `;
          }).join('');
        }
      }

      // Handle Quarantine Warning & Pipeline Status
      const confSummary = result.confidence_summary || {};
      const isQuarantined = Boolean(confSummary.quarantine_required);
      const meanConf = formatConfidence(confSummary.mean_confidence);

      if (isQuarantined) {
        if (quarantineBanner) quarantineBanner.classList.remove('hidden');
        if (quarantineReason) {
          quarantineReason.textContent = `Confidence summary triggered safety rule (Mean Confidence: ${meanConf}). Document ID ${docId} has been isolated in the Quarantine Graph and will NOT be committed to Main Knowledge Graph until approved by a Physician Reviewer.`;
        }
        if (statusBadges) {
          statusBadges.innerHTML = '<span class="badge badge-amber">QUARANTINED</span>';
        }
        statusText.textContent = `Document QUARANTINED for Physician Review (${latencyMs} ms)`;
        showToast(`Document ${docId} quarantined due to low extraction confidence (${meanConf}).`, 'warning');
      } else {
        if (quarantineBanner) quarantineBanner.classList.add('hidden');
        if (statusBadges) {
          statusBadges.innerHTML = persist ? '<span class="badge badge-emerald">INGESTED</span>' : '<span class="badge badge-cyan">PROCESSED</span>';
        }
        statusText.textContent = `Completed in ${latencyMs} ms ${persist ? '• Ingested to Main Neo4j KG' : '• Skipped Graph Ingestion'}`;
        showToast(`Successfully processed document ${docId}`, 'success');
      }

      provenanceSummary.textContent = `Provenance: ${entities.length} entities, ${relations.length} relations • Mean Confidence: ${meanConf} • Latency: ${latencyMs} ms`;

      // G-DATA-02: Only update lastProcessedDocId upon confirmed pipeline success with canonical document ID from backend
      const canonicalDocId = (result && typeof result.document_id === 'string' && result.document_id.trim())
        ? result.document_id.trim()
        : null;

      if (canonicalDocId) {
        state.lastProcessedDocId = canonicalDocId;
        btnViewInGraph.disabled = false;
      } else {
        state.lastProcessedDocId = null;
        btnViewInGraph.disabled = true;
      }

    } catch (err) {
      // G-DATA-02: Invalidate lastProcessedDocId on pipeline failure
      state.lastProcessedDocId = null;
      btnViewInGraph.disabled = true;

      if (statusBadges) {
        statusBadges.innerHTML = '<span class="badge badge-rose">ERROR</span>';
      }
      statusText.textContent = `Pipeline failed: ${err.message}`;
      if (validationMsg) {
        validationMsg.textContent = `Pipeline execution error: ${err.message}`;
        validationMsg.dataset.backendError = 'true';
        validationMsg.classList.remove('hidden');
      }
      showToast(`Pipeline execution failed: ${err.message}`, 'error');
    } finally {
      btnProcess.disabled = false;
      spinner.style.display = 'none';
      updateCharCounter();
    }
  });

  btnViewInGraph.addEventListener('click', () => {
    // G-DATA-02: Synchronize with successfully processed doc ID only, not mutable input
    const docId = state.lastProcessedDocId;
    if (!docId) {
      showToast('No successfully processed document available to view in graph.', 'warning');
      return;
    }

    // Switch to graph tab and trigger search
    const graphTabBtn = document.querySelector('[data-tab="graph"]');
    if (graphTabBtn) graphTabBtn.click();

    const graphDocInput = document.getElementById('graph-doc-id');
    if (graphDocInput) graphDocInput.value = docId;
    const btnFetchGraph = document.getElementById('btn-fetch-graph');
    if (btnFetchGraph) btnFetchGraph.click();
  });
}

// -------------------------------------------------------------
// Tab 2: Quarantine & Safety Review (HITL)
// -------------------------------------------------------------
async function loadQuarantineQueue() {
  const tbody = document.getElementById('quarantine-tbody');
  const countBadge = document.getElementById('quarantine-count');
  const errorContainer = document.getElementById('quarantine-error');
  const errorMsg = document.getElementById('quarantine-error-msg');
  const loadingIndicator = document.getElementById('quarantine-loading');
  const paginationInfo = document.getElementById('quarantine-pagination-info');
  const btnPrev = document.getElementById('btn-quarantine-prev');
  const btnNext = document.getElementById('btn-quarantine-next');

  // Reset error banner and show loading state
  if (!tbody) return;
  if (errorContainer) errorContainer.classList.add('hidden');
  if (loadingIndicator) loadingIndicator.style.display = 'block';

  tbody.innerHTML = '<tr><td colspan="6" style="text-align: center; color: var(--text-secondary); padding: 2rem;"><span class="spinner"></span> Querying quarantine store...</td></tr>';

  try {
    const params = new URLSearchParams({
      status: state.quarantineFilter || 'PENDING',
      limit: String(state.quarantineLimit || 20),
      offset: String(state.quarantineOffset || 0),
    });

    const data = await apiFetch(`/api/v1/quarantine/?${params.toString()}`);
    const records = data.records || [];
    state.quarantineRecords = records;
    state.quarantineTotal = typeof data.total_records === 'number' ? data.total_records : records.length;

    // Badge reflects count of pending records or current query total
    if (countBadge) {
      countBadge.textContent = state.quarantineTotal;
    }

    if (records.length === 0) {
      const filterLabel = state.quarantineFilter === 'ALL' ? 'quarantined' : state.quarantineFilter.toLowerCase();
      tbody.innerHTML = `<tr><td colspan="6" class="table-empty-cell">No ${escapeHtml(filterLabel)} records found.</td></tr>`;
    } else {
      tbody.innerHTML = records.map(r => {
        const statusBadgeColor = r.status === 'PENDING' ? 'amber' : r.status === 'APPROVED' ? 'emerald' : 'rose';
        return `
          <tr>
            <td><code>${escapeHtml(r.record_id)}</code></td>
            <td>${escapeHtml(r.document_id || '-')}</td>
            <td><span style="color: var(--accent-rose); font-size: 0.78rem;">${escapeHtml(r.quarantine_reason || r.reason || 'Safety Threshold Violation')}</span></td>
            <td>${formatConfidence(r.confidence_score)}</td>
            <td><span class="badge badge-${statusBadgeColor}">${escapeHtml(r.status)}</span></td>
            <td>
              <button class="btn btn-secondary btn-sm btn-select-quarantine" data-id="${escapeHtml(r.record_id)}" aria-label="Review quarantine record ${escapeHtml(r.record_id)}">
                Review
              </button>
            </td>
          </tr>
        `;
      }).join('');

      // Attach click listeners to review buttons
      tbody.querySelectorAll('.btn-select-quarantine').forEach(b => {
        b.addEventListener('click', () => {
          const recordId = b.getAttribute('data-id');
          const rec = state.quarantineRecords.find(x => x.record_id === recordId);
          if (rec) selectQuarantineRecord(rec);
        });
      });
    }

    // Update Pagination Info
    const currentPage = Math.floor(state.quarantineOffset / state.quarantineLimit) + 1;
    const totalPages = Math.max(1, Math.ceil(state.quarantineTotal / state.quarantineLimit));

    if (paginationInfo) {
      paginationInfo.textContent = `Page ${currentPage} of ${totalPages} (Total: ${state.quarantineTotal} records)`;
    }
    if (btnPrev) {
      btnPrev.disabled = (state.quarantineOffset <= 0);
    }
    if (btnNext) {
      btnNext.disabled = (state.quarantineOffset + state.quarantineLimit >= state.quarantineTotal);
    }

  } catch (err) {
    let msg = `Failed to retrieve quarantine records: ${err.message}`;
    if (err.message && (err.message.includes('403') || err.message.toLowerCase().includes('forbidden'))) {
      msg = 'Access Denied (HTTP 403): You must be a Physician Reviewer or System Admin to access the quarantine queue.';
    } else if (err.message && (err.message.includes('401') || err.message.toLowerCase().includes('unauthorized'))) {
      msg = 'Authentication Required (HTTP 401): Please authenticate with valid credentials.';
    }

    if (errorContainer && errorMsg) {
      errorMsg.textContent = msg;
      errorContainer.classList.remove('hidden');
    }

    tbody.innerHTML = `
      <tr>
        <td colspan="6" style="text-align: center; color: var(--accent-rose); padding: 1.5rem;">
          <div>${escapeHtml(msg)}</div>
          <button id="btn-retry-quarantine-tbody" class="btn btn-secondary" style="margin-top: 0.5rem; font-size: 0.75rem; padding: 3px 12px;">Retry</button>
        </td>
      </tr>
    `;

    const retryTbody = document.getElementById('btn-retry-quarantine-tbody');
    if (retryTbody) {
      retryTbody.addEventListener('click', loadQuarantineQueue);
    }

    if (paginationInfo) {
      paginationInfo.textContent = 'Pagination unavailable';
    }
    if (btnPrev) btnPrev.disabled = true;
    if (btnNext) btnNext.disabled = true;

  } finally {
    if (loadingIndicator) loadingIndicator.style.display = 'none';
  }
}

function updateQuarantineAuthorization(rec) {
  const authNotice = document.getElementById('quarantine-auth-notice');
  const btnApprove = document.getElementById('btn-approve-quarantine');
  const btnReject = document.getElementById('btn-reject-quarantine');

  const isAuthorized = (state.activeToken === 'test_token_physician' || state.activeToken === 'test_token_admin');
  const isPending = (rec && (rec.status === 'PENDING' || rec.status === 'NEEDS_REVIEW'));

  if (!isAuthorized) {
    if (authNotice) {
      authNotice.textContent = 'Adjudication restricted: Only Physician Reviewers or System Administrators are authorized to approve or reject quarantine records. Read-only view.';
      authNotice.classList.remove('hidden');
    }
    if (btnApprove) btnApprove.disabled = true;
    if (btnReject) btnReject.disabled = true;
  } else if (!isPending) {
    if (authNotice) {
      authNotice.textContent = `Adjudication completed: This record has already been marked as ${rec ? rec.status : 'RESOLVED'}. Actions are disabled.`;
      authNotice.classList.remove('hidden');
    }
    if (btnApprove) btnApprove.disabled = true;
    if (btnReject) btnReject.disabled = true;
  } else {
    if (authNotice) {
      authNotice.classList.add('hidden');
    }
    if (btnApprove) btnApprove.disabled = false;
    if (btnReject) btnReject.disabled = false;
  }
}

function selectQuarantineRecord(rec) {
  state.selectedQuarantineRecord = rec;
  const emptyView = document.getElementById('quarantine-detail-empty');
  const detailView = document.getElementById('quarantine-detail-view');
  const conflictMsg = document.getElementById('quarantine-action-conflict');

  if (emptyView) emptyView.style.display = 'none';
  if (detailView) detailView.style.display = 'flex';
  if (conflictMsg) conflictMsg.classList.add('hidden');

  const idEl = document.getElementById('q-detail-id');
  if (idEl) idEl.textContent = (rec && rec.record_id) || '-';

  const statusBadge = document.getElementById('q-detail-status');
  if (statusBadge) {
    const statusVal = (rec && rec.status) || 'PENDING';
    statusBadge.textContent = statusVal;
    statusBadge.className = `badge badge-${statusVal === 'PENDING' ? 'amber' : statusVal === 'APPROVED' ? 'emerald' : 'rose'}`;
  }

  const docEl = document.getElementById('q-detail-doc');
  if (docEl) docEl.textContent = (rec && rec.document_id) || 'N/A';

  const scoreEl = document.getElementById('q-detail-score');
  if (scoreEl) scoreEl.textContent = formatConfidence(rec.confidence_score);

  const reasonEl = document.getElementById('q-detail-reason');
  if (reasonEl) reasonEl.textContent = (rec && (rec.quarantine_reason || rec.reason)) || 'Safety Threshold Violation';

  // Sanitized Draft Payload - strictly Zero PHI, formatted JSON (G-DATA-03)
  const sanitizedPayload = sanitizeQuarantineDraftPayload(rec ? rec.draft_payload : null, rec);
  const payloadEl = document.getElementById('q-detail-payload');
  if (payloadEl) {
    payloadEl.textContent = JSON.stringify(sanitizedPayload, null, 2);
  }
  const rejectReasonEl = document.getElementById('q-reject-reason');
  if (rejectReasonEl) rejectReasonEl.value = '';

  updateQuarantineAuthorization(rec);
}

function initQuarantine() {
  const btnRefresh = document.getElementById('btn-refresh-quarantine');
  const filterSelect = document.getElementById('quarantine-filter-status');
  const btnPrev = document.getElementById('btn-quarantine-prev');
  const btnNext = document.getElementById('btn-quarantine-next');
  const btnRetry = document.getElementById('btn-retry-quarantine');
  const btnApprove = document.getElementById('btn-approve-quarantine');
  const btnReject = document.getElementById('btn-reject-quarantine');
  const approveSpinner = document.getElementById('approve-spinner');
  const rejectSpinner = document.getElementById('reject-spinner');
  const conflictMsg = document.getElementById('quarantine-action-conflict');

  if (btnRefresh) {
    btnRefresh.addEventListener('click', loadQuarantineQueue);
  }

  if (btnRetry) {
    btnRetry.addEventListener('click', loadQuarantineQueue);
  }

  if (filterSelect) {
    filterSelect.addEventListener('change', (e) => {
      state.quarantineFilter = e.target.value;
      state.quarantineOffset = 0; // Reset pagination to page 1
      loadQuarantineQueue();
    });
  }

  if (btnPrev) {
    btnPrev.addEventListener('click', () => {
      if (state.quarantineOffset > 0) {
        state.quarantineOffset = Math.max(0, state.quarantineOffset - state.quarantineLimit);
        loadQuarantineQueue();
      }
    });
  }

  if (btnNext) {
    btnNext.addEventListener('click', () => {
      if (state.quarantineOffset + state.quarantineLimit < state.quarantineTotal) {
        state.quarantineOffset += state.quarantineLimit;
        loadQuarantineQueue();
      }
    });
  }

  // Physician Review Actions (Anti-Spoofing: Reviewer ID is derived on backend only!)
  if (btnApprove) {
    btnApprove.addEventListener('click', async () => {
      if (!state.selectedQuarantineRecord) return;
      const recId = state.selectedQuarantineRecord.record_id;

      // Prevent duplicate submissions
      btnApprove.disabled = true;
      btnReject.disabled = true;
      if (approveSpinner) approveSpinner.style.display = 'inline-block';
      if (conflictMsg) conflictMsg.classList.add('hidden');

      try {
        await apiFetch(`/api/v1/quarantine/${encodeURIComponent(recId)}/review`, {
          method: 'POST',
          body: JSON.stringify({ action: 'approve' }),
        });

        showToast(`Record ${recId} approved and promoted to Main KG!`, 'success');
        await loadQuarantineQueue();

        // Reset detail panel to empty selection
        state.selectedQuarantineRecord = null;
        const detailView = document.getElementById('quarantine-detail-view');
        const emptyView = document.getElementById('quarantine-detail-empty');
        if (detailView) detailView.style.display = 'none';
        if (emptyView) emptyView.style.display = 'block';

      } catch (err) {
        let msg = err.message;
        if ((msg && msg.includes('409')) || err.status === 409) {
          msg = 'Conflict (HTTP 409): Record status has changed or was already adjudicated.';
          if (conflictMsg) {
            conflictMsg.textContent = msg;
            conflictMsg.classList.remove('hidden');
          }
          await loadQuarantineQueue();
        } else if ((msg && msg.includes('403')) || err.status === 403) {
          msg = 'Forbidden (HTTP 403): Only authorized Physician Reviewers may approve quarantine records.';
        } else if ((msg && msg.includes('404')) || err.status === 404) {
          msg = `Record ${recId} not found in quarantine store (HTTP 404).`;
        }
        showToast(`Failed to approve record: ${msg}`, 'error');
      } finally {
        if (approveSpinner) approveSpinner.style.display = 'none';
        if (state.selectedQuarantineRecord) {
          updateQuarantineAuthorization(state.selectedQuarantineRecord);
        } else {
          btnApprove.disabled = false;
          btnReject.disabled = false;
        }
      }
    });
  }

  if (btnReject) {
    btnReject.addEventListener('click', async () => {
      if (!state.selectedQuarantineRecord) return;
      const recId = state.selectedQuarantineRecord.record_id;
      const notes = (document.getElementById('q-reject-reason').value || '').trim();

      // Prevent duplicate submissions
      btnApprove.disabled = true;
      btnReject.disabled = true;
      if (rejectSpinner) rejectSpinner.style.display = 'inline-block';
      if (conflictMsg) conflictMsg.classList.add('hidden');

      try {
        await apiFetch(`/api/v1/quarantine/${encodeURIComponent(recId)}/review`, {
          method: 'POST',
          body: JSON.stringify({
            action: 'reject',
            notes: notes || 'Rejected during clinical adjudication',
          }),
        });

        showToast(`Record ${recId} rejected and archived to audit log.`, 'info');
        await loadQuarantineQueue();

        // Reset detail panel to empty selection
        state.selectedQuarantineRecord = null;
        const detailView = document.getElementById('quarantine-detail-view');
        const emptyView = document.getElementById('quarantine-detail-empty');
        if (detailView) detailView.style.display = 'none';
        if (emptyView) emptyView.style.display = 'block';

      } catch (err) {
        let msg = err.message;
        if ((msg && msg.includes('409')) || err.status === 409) {
          msg = 'Conflict (HTTP 409): Record status has changed or was already adjudicated.';
          if (conflictMsg) {
            conflictMsg.textContent = msg;
            conflictMsg.classList.remove('hidden');
          }
          await loadQuarantineQueue();
        } else if ((msg && msg.includes('403')) || err.status === 403) {
          msg = 'Forbidden (HTTP 403): Only authorized Physician Reviewers may reject quarantine records.';
        } else if ((msg && msg.includes('404')) || err.status === 404) {
          msg = `Record ${recId} not found in quarantine store (HTTP 404).`;
        }
        showToast(`Failed to reject record: ${msg}`, 'error');
      } finally {
        if (rejectSpinner) rejectSpinner.style.display = 'none';
        if (state.selectedQuarantineRecord) {
          updateQuarantineAuthorization(state.selectedQuarantineRecord);
        } else {
          btnApprove.disabled = false;
          btnReject.disabled = false;
        }
      }
    });
  }
}

// -------------------------------------------------------------
// Tab 3: Batch & Task Queue Monitor
// -------------------------------------------------------------

function updateBatchMetricsUI() {
  const pendingEl = document.getElementById('val-queue-pending');
  const completedEl = document.getElementById('val-queue-completed');
  const dlqEl = document.getElementById('val-queue-dlq');
  const notFoundEl = document.getElementById('val-queue-notfound');

  // Active session jobs: PENDING or PROCESSING
  const activeCount = state.sessionJobs.filter(
    j => j.status === 'PENDING' || j.status === 'PROCESSING'
  ).length;
  const completedCount = state.sessionCompletedJobIds.size;
  const failedCount = state.sessionFailedJobIds.size;
  const notFoundCount = state.sessionNotFoundJobIds.size;

  if (pendingEl) pendingEl.textContent = activeCount.toString();
  if (completedEl) completedEl.textContent = completedCount.toString();
  if (dlqEl) dlqEl.textContent = failedCount.toString();
  if (notFoundEl) notFoundEl.textContent = notFoundCount.toString();
}

function getBatchStatusBadge(status) {
  const s = (status || '').toUpperCase();
  if (s === 'SUCCESS' || s === 'COMPLETED') {
    return '<span class="badge badge-emerald">SUCCESS</span>';
  } else if (s === 'FAILED') {
    return '<span class="badge badge-rose">FAILED</span>';
  } else if (s === 'PROCESSING') {
    return '<span class="badge badge-amber"><span class="spinner" style="width: 8px; height: 8px; margin-right: 4px;"></span>PROCESSING</span>';
  } else if (s === 'PENDING') {
    return '<span class="badge" style="background: rgba(148, 163, 184, 0.15); color: #94a3b8;">PENDING</span>';
  } else if (s === 'NOT_FOUND') {
    return '<span class="badge" style="background: rgba(245, 158, 11, 0.18); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.4);">NOT FOUND</span>';
  } else {
    return `<span class="badge" style="background: rgba(100, 116, 139, 0.2); color: #94a3b8;">${escapeHtml(s || 'UNKNOWN')}</span>`;
  }
}

function renderJobInspector(data) {
  const inspectResult = document.getElementById('job-inspect-result');
  if (!inspectResult) return;

  const total = data.total_items || data.total_documents || 0;
  const processed = data.processed_items || data.processed_documents || 0;
  const progressPct = data.progress_pct != null ? data.progress_pct : (total > 0 ? (processed / total) * 100 : 0);
  const statusBadge = getBatchStatusBadge(data.status);
  const throughput = data.throughput_docs_per_sec ? `${data.throughput_docs_per_sec.toFixed(1)} docs/sec` : null;
  const duration = data.duration_seconds ? `${data.duration_seconds.toFixed(2)}s` : null;

  let errorsHtml = '';
  if (data.status === 'NOT_FOUND') {
    errorsHtml = `
      <div style="margin-top: 8px; padding: 8px 12px; background: rgba(245, 158, 11, 0.12); border: 1px solid var(--accent-amber); border-radius: var(--radius-sm); color: var(--accent-amber); font-size: 0.78rem;">
        <strong>Job Not Found (HTTP 404):</strong> This Job ID was not found on the backend. This can happen if the API process restarted (resetting in-memory job state) or if the Job ID was entered incorrectly. This is not confirmed as an execution failure.
      </div>
    `;
  } else if (data.errors && data.errors.length > 0) {
    const errorItems = data.errors.map(err => {
      const msg = typeof err === 'string' ? err : (err.error || JSON.stringify(err));
      return `<li>${escapeHtml(msg)}</li>`;
    }).join('');
    errorsHtml = `
      <div style="margin-top: 8px; padding: 6px 10px; background: rgba(244, 63, 94, 0.1); border: 1px solid var(--accent-rose); border-radius: var(--radius-sm); color: var(--accent-rose);">
        <strong>Errors (${data.errors.length}):</strong>
        <ul style="margin: 4px 0 0 16px; padding: 0;">${errorItems}</ul>
      </div>
    `;
  }

  inspectResult.innerHTML = `
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; flex-wrap: wrap; gap: 4px;">
      <div><strong>Job ID:</strong> <code>${escapeHtml(data.job_id)}</code></div>
      <div>${statusBadge}</div>
    </div>
    <div style="margin-bottom: 6px;">
      <div style="display: flex; justify-content: space-between; font-size: 0.78rem; margin-bottom: 2px;">
        <span>Progress: ${processed} / ${total} items</span>
        <span>${progressPct.toFixed(0)}%</span>
      </div>
      <div style="background: var(--bg-surface); border-radius: 4px; height: 6px; width: 100%; overflow: hidden;">
        <div style="background: var(--accent-cyan); width: ${Math.min(100, Math.max(0, progressPct))}%; height: 100%; transition: width 0.3s ease;"></div>
      </div>
    </div>
    <div style="display: flex; gap: 12px; font-size: 0.76rem; color: var(--text-muted); flex-wrap: wrap;">
      ${duration ? `<span>Duration: ${escapeHtml(duration)}</span>` : ''}
      ${throughput ? `<span>Throughput: ${escapeHtml(throughput)}</span>` : ''}
    </div>
    ${errorsHtml}
  `;
}

function renderBatchJobsTable() {
  const tbody = document.getElementById('batch-jobs-tbody');
  if (!tbody) return;

  const filter = state.batchStatusFilter || 'ALL';
  const filteredJobs = state.sessionJobs.filter(job => {
    if (filter === 'ALL') return true;
    if (filter === 'ACTIVE') return job.status === 'PENDING' || job.status === 'PROCESSING';
    if (filter === 'SUCCESS') return job.status === 'SUCCESS' || job.status === 'COMPLETED';
    if (filter === 'FAILED') return job.status === 'FAILED';
    if (filter === 'NOT_FOUND') return job.status === 'NOT_FOUND';
    return true;
  });

  if (state.sessionJobs.length === 0) {
    tbody.innerHTML = `
      <tr id="batch-jobs-empty">
        <td colspan="7" class="table-empty-cell">
          No batch jobs in current session. Enqueue a batch job above to track progress.
        </td>
      </tr>
    `;
    return;
  }

  if (filteredJobs.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="7" class="table-empty-cell">
          No batch jobs match the selected filter (${escapeHtml(filter)}).
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = filteredJobs.map(job => {
    const total = job.total_items || 0;
    const processed = job.processed_items || 0;
    const pct = job.progress_pct != null ? job.progress_pct : (total > 0 ? (processed / total) * 100 : 0);
    const duration = job.duration_seconds ? `${job.duration_seconds.toFixed(2)}s` : '-';
    const statusBadge = getBatchStatusBadge(job.status);
    const timeStr = job.submitted_at ? (job.submitted_at.includes('T') ? job.submitted_at.split('T')[1].slice(0, 8) : job.submitted_at) : '-';

    return `
      <tr data-job-id="${escapeHtml(job.job_id)}">
        <td>
          <code class="job-id-click" data-job-id="${escapeHtml(job.job_id)}" style="cursor: pointer; color: var(--accent-cyan); font-weight: 600;" title="Click to inspect">${escapeHtml(job.job_id)}</code>
        </td>
        <td style="font-size: 0.78rem; color: var(--text-secondary);">${escapeHtml(timeStr)}</td>
        <td><span class="badge badge-purple">${escapeHtml(job.priority || 'NORMAL')}</span></td>
        <td>
          <div style="font-size: 0.78rem;">${processed} / ${total} (${pct.toFixed(0)}%)</div>
          <div style="background: var(--bg-surface); border-radius: 3px; height: 4px; width: 80px; overflow: hidden; margin-top: 3px;">
            <div style="background: var(--accent-cyan); width: ${Math.min(100, Math.max(0, pct))}%; height: 100%;"></div>
          </div>
        </td>
        <td style="font-size: 0.78rem; color: var(--text-secondary);">${escapeHtml(duration)}</td>
        <td>${statusBadge}</td>
        <td>
          <button class="btn btn-secondary btn-sm btn-inspect-row" data-job-id="${escapeHtml(job.job_id)}" aria-label="Inspect batch job ${escapeHtml(job.job_id)}">
            Inspect
          </button>
        </td>
      </tr>
    `;
  }).join('');
}

async function inspectJob(jobId) {
  if (!jobId) return;
  const inspectInput = document.getElementById('inspect-job-id');
  const inspectResult = document.getElementById('job-inspect-result');

  if (inspectInput) inspectInput.value = jobId;
  if (inspectResult) {
    inspectResult.innerHTML = '<span class="spinner"></span> Polling job status...';
  }

  try {
    const data = await apiFetch(`/api/v1/jobs/${jobId}`);
    state.consecutiveBatchPollErrors = 0;

    let job = state.sessionJobs.find(j => j.job_id === data.job_id);
    const normStatus = (data.status || '').toUpperCase();
    let finalStatus = 'UNKNOWN';
    if (normStatus === 'SUCCESS' || normStatus === 'COMPLETED') {
      finalStatus = 'SUCCESS';
      state.sessionCompletedJobIds.add(data.job_id);
      state.sessionNotFoundJobIds.delete(data.job_id);
      state.sessionFailedJobIds.delete(data.job_id);
    } else if (normStatus === 'FAILED') {
      finalStatus = 'FAILED';
      state.sessionFailedJobIds.add(data.job_id);
      state.sessionNotFoundJobIds.delete(data.job_id);
    } else if (normStatus === 'PROCESSING') {
      finalStatus = 'PROCESSING';
    } else if (normStatus === 'PENDING') {
      finalStatus = 'PENDING';
    } else {
      finalStatus = normStatus || 'UNKNOWN';
    }

    if (!job) {
      job = {
        job_id: data.job_id,
        submitted_at: new Date().toISOString(),
        priority: 'NORMAL',
        total_items: data.total_items || data.total_documents || 0,
        processed_items: data.processed_items || data.processed_documents || 0,
        failed_items: data.failed_documents || 0,
        status: finalStatus,
        progress_pct: data.progress_pct || 0.0,
        duration_seconds: data.duration_seconds || 0.0,
        throughput_docs_per_sec: data.throughput_docs_per_sec || 0.0,
        errors: data.errors || [],
        last_polled_at: new Date().toISOString()
      };
      state.sessionJobs.unshift(job);
    } else {
      job.status = finalStatus;
      job.total_items = data.total_items ?? data.total_documents ?? job.total_items;
      job.processed_items = data.processed_items ?? data.processed_documents ?? job.processed_items;
      job.failed_items = data.failed_documents ?? job.failed_items;
      job.progress_pct = data.progress_pct ?? job.progress_pct;
      job.duration_seconds = data.duration_seconds ?? job.duration_seconds;
      job.throughput_docs_per_sec = data.throughput_docs_per_sec ?? job.throughput_docs_per_sec;
      job.errors = data.errors || [];
      job.last_polled_at = new Date().toISOString();
    }

    renderJobInspector(job);
    updateBatchMetricsUI();
    renderBatchJobsTable();

    // Start auto-polling if active
    if (finalStatus === 'PENDING' || finalStatus === 'PROCESSING') {
      startBatchPolling();
    }
  } catch (err) {
    if (err.status === 404 || (err.message && err.message.includes('404'))) {
      // HTTP 404 is NOT_FOUND, NOT FAILED, NOT DLQ!
      let job = state.sessionJobs.find(j => j.job_id === jobId);
      if (!job) {
        job = {
          job_id: jobId,
          submitted_at: new Date().toISOString(),
          priority: 'NORMAL',
          total_items: 0,
          processed_items: 0,
          failed_items: 0,
          status: 'NOT_FOUND',
          progress_pct: 0.0,
          duration_seconds: 0.0,
          throughput_docs_per_sec: 0.0,
          errors: [{ error: 'Job not found on server (HTTP 404). Backend state may have cleared or Job ID is invalid.' }],
          last_polled_at: new Date().toISOString()
        };
        state.sessionJobs.unshift(job);
      } else {
        job.status = 'NOT_FOUND';
        job.errors = [{ error: 'Job not found on server (HTTP 404). Backend state may have cleared or Job ID is invalid.' }];
      }
      state.sessionNotFoundJobIds.add(jobId);
      // Explicitly DO NOT add to sessionFailedJobIds!
      renderJobInspector(job);
      updateBatchMetricsUI();
      renderBatchJobsTable();
    } else {
      if (inspectResult) {
        inspectResult.innerHTML = `<span style="color: var(--accent-rose);">Failed to inspect job: ${escapeHtml(err.message)}</span>`;
      }
    }
  }
}

async function pollActiveBatchJobs() {
  if (state.isBatchPollingRunning) return; // Prevent concurrent overlapping requests
  state.isBatchPollingRunning = true;

  // ONLY poll active jobs (PENDING or PROCESSING). Never poll terminal or NOT_FOUND!
  const activeJobs = state.sessionJobs.filter(
    j => j.status === 'PENDING' || j.status === 'PROCESSING'
  );

  if (activeJobs.length === 0) {
    state.isBatchPollingRunning = false;
    stopBatchPolling();
    return;
  }

  try {
    for (const job of activeJobs) {
      try {
        const data = await apiFetch(`/api/v1/jobs/${job.job_id}`);
        state.consecutiveBatchPollErrors = 0;

        const normStatus = (data.status || '').toUpperCase();
        if (normStatus === 'SUCCESS' || normStatus === 'COMPLETED') {
          job.status = 'SUCCESS';
          state.sessionCompletedJobIds.add(job.job_id);
          state.sessionNotFoundJobIds.delete(job.job_id);
          state.sessionFailedJobIds.delete(job.job_id);
        } else if (normStatus === 'FAILED') {
          job.status = 'FAILED';
          state.sessionFailedJobIds.add(job.job_id);
          state.sessionNotFoundJobIds.delete(job.job_id);
        } else if (normStatus === 'PROCESSING') {
          job.status = 'PROCESSING';
        } else if (normStatus === 'PENDING') {
          job.status = 'PENDING';
        } else {
          job.status = normStatus || 'UNKNOWN';
        }

        job.total_items = data.total_items ?? data.total_documents ?? job.total_items;
        job.processed_items = data.processed_items ?? data.processed_documents ?? job.processed_items;
        job.failed_items = data.failed_documents ?? (data.errors ? data.errors.length : 0);
        job.progress_pct = data.progress_pct ?? 0.0;
        job.duration_seconds = data.duration_seconds ?? 0.0;
        job.throughput_docs_per_sec = data.throughput_docs_per_sec ?? 0.0;
        job.errors = data.errors || [];
        job.last_polled_at = new Date().toISOString();

        const inspectInput = document.getElementById('inspect-job-id');
        if (inspectInput && inspectInput.value.trim() === job.job_id) {
          renderJobInspector(job);
        }
      } catch (err) {
        if (err.status === 404 || (err.message && err.message.includes('404'))) {
          // HTTP 404 is NOT_FOUND, NOT FAILED, NOT DLQ!
          job.status = 'NOT_FOUND';
          job.errors = [{ error: 'Job not found on server (HTTP 404). Backend state may have cleared or Job ID is invalid.' }];
          state.sessionNotFoundJobIds.add(job.job_id);
          // Explicitly do not add to sessionFailedJobIds!
          const inspectInput = document.getElementById('inspect-job-id');
          if (inspectInput && inspectInput.value.trim() === job.job_id) {
            renderJobInspector(job);
          }
        } else if (err.status === 401 || err.status === 403) {
          // Authentication error - DO NOT MARK JOB AS FAILED
          state.consecutiveBatchPollErrors++;
        } else {
          // Network or 5xx error - DO NOT MARK JOB AS FAILED
          state.consecutiveBatchPollErrors++;
        }
      }
    }

    updateBatchMetricsUI();
    renderBatchJobsTable();

    const remainingActive = state.sessionJobs.filter(
      j => j.status === 'PENDING' || j.status === 'PROCESSING'
    );
    if (remainingActive.length === 0) {
      stopBatchPolling();
    } else if (state.consecutiveBatchPollErrors >= 5) {
      stopBatchPolling();
      const indicator = document.getElementById('batch-polling-indicator');
      if (indicator) {
        indicator.className = 'badge badge-amber';
        indicator.style.display = 'inline-flex';
        indicator.style.cursor = 'pointer';
        indicator.innerHTML = 'Polling Paused (Network Error - Click to Resume)';
        indicator.onclick = () => {
          state.consecutiveBatchPollErrors = 0;
          indicator.onclick = null;
          startBatchPolling();
          pollActiveBatchJobs();
        };
      }
      showToast('Batch auto-polling paused due to connection errors. Click indicator or refresh to resume.', 'warning');
    }
  } finally {
    state.isBatchPollingRunning = false;
  }
}

function startBatchPolling() {
  const activeJobs = state.sessionJobs.filter(
    j => j.status === 'PENDING' || j.status === 'PROCESSING'
  );
  if (activeJobs.length === 0) return;

  const indicator = document.getElementById('batch-polling-indicator');
  if (indicator) {
    indicator.className = 'badge badge-cyan';
    indicator.style.display = 'inline-flex';
    indicator.style.cursor = 'default';
    indicator.innerHTML = '<span class="spinner" style="width: 10px; height: 10px; margin-right: 4px;"></span> Polling (1.5s)';
    indicator.onclick = null;
  }

  // Prevent multiple duplicate intervals
  if (state.batchPollingIntervalId) {
    return;
  }

  state.batchPollingIntervalId = setInterval(() => {
    const batchTab = document.getElementById('tab-batch');
    if (batchTab && batchTab.classList.contains('active') && !document.hidden) {
      pollActiveBatchJobs();
    }
  }, 1500);
}

function stopBatchPolling() {
  if (state.batchPollingIntervalId) {
    clearInterval(state.batchPollingIntervalId);
    state.batchPollingIntervalId = null;
  }
  const indicator = document.getElementById('batch-polling-indicator');
  if (indicator) indicator.style.display = 'none';
}

function initBatchQueue() {
  const batchInput = document.getElementById('batch-input');
  const btnSubmit = document.getElementById('btn-submit-batch');
  const prioritySelect = document.getElementById('batch-priority');
  const prefixInput = document.getElementById('batch-doc-prefix');
  const inspectInput = document.getElementById('inspect-job-id');
  const btnInspect = document.getElementById('btn-inspect-job');
  const btnPollJobs = document.getElementById('btn-poll-jobs');
  const btnRefreshTable = document.getElementById('btn-refresh-batch-table');
  const statusFilter = document.getElementById('batch-status-filter');
  const tbody = document.getElementById('batch-jobs-tbody');

  // Submit Batch Job (Duplicate submission protected)
  btnSubmit.addEventListener('click', async () => {
    if (state.isSubmittingBatch) return;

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

    if (items.length === 0) {
      showToast('No valid batch items provided.', 'warning');
      return;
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

    state.isSubmittingBatch = true;
    btnSubmit.disabled = true;
    const originalText = btnSubmit.innerHTML;
    btnSubmit.innerHTML = '<span class="spinner"></span> Enqueuing Asynchronous Batch Job...';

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

      const newJob = {
        job_id: res.job_id,
        submitted_at: res.submitted_at || new Date().toISOString(),
        priority: (prioritySelect.value || 'normal').toUpperCase(),
        total_items: res.total_items || payloadItems.length,
        processed_items: 0,
        failed_items: 0,
        status: res.status || 'PENDING',
        progress_pct: 0.0,
        duration_seconds: 0.0,
        throughput_docs_per_sec: 0.0,
        errors: [],
        last_polled_at: new Date().toISOString()
      };

      state.sessionJobs.unshift(newJob);
      state.sessionJobsSubmitted++;
      updateBatchMetricsUI();
      renderBatchJobsTable();

      inspectJob(res.job_id);
      startBatchPolling();
    } catch (err) {
      showToast(`Batch job submission failed: ${err.message}`, 'error');
    } finally {
      state.isSubmittingBatch = false;
      btnSubmit.disabled = false;
      btnSubmit.innerHTML = originalText;
    }
  });

  // Handle Ctrl+Enter / Cmd+Enter submission
  batchInput.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      btnSubmit.click();
    }
  });

  // Manual Inspect
  btnInspect.addEventListener('click', () => {
    inspectJob(inspectInput.value.trim());
  });

  // Refresh controls
  btnPollJobs.addEventListener('click', () => {
    state.consecutiveBatchPollErrors = 0;
    pollActiveBatchJobs();
    if (inspectInput.value.trim()) {
      inspectJob(inspectInput.value.trim());
    }
    showToast('Task queue refreshed.', 'info');
  });

  if (btnRefreshTable) {
    btnRefreshTable.addEventListener('click', () => {
      state.consecutiveBatchPollErrors = 0;
      pollActiveBatchJobs();
      renderBatchJobsTable();
      startBatchPolling();
      showToast('Session jobs refreshed.', 'info');
    });
  }

  // Filter control
  if (statusFilter) {
    statusFilter.addEventListener('change', (e) => {
      state.batchStatusFilter = e.target.value;
      renderBatchJobsTable();
    });
  }

  // Table row click delegation
  if (tbody) {
    tbody.addEventListener('click', (e) => {
      const target = e.target.closest('.job-id-click, .btn-inspect-row');
      if (target) {
        const jobId = target.getAttribute('data-job-id');
        if (jobId) {
          inspectInput.value = jobId;
          inspectJob(jobId);
        }
      }
    });
  }

  // Visibility change handling
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      stopBatchPolling();
      stopDashboardPolling();
    } else {
      const batchTab = document.getElementById('tab-batch');
      if (batchTab && batchTab.classList.contains('active')) {
        startBatchPolling();
      }
      const profTab = document.getElementById('tab-profiling');
      if (profTab && profTab.classList.contains('active')) {
        startDashboardPolling();
      }
    }
  });
}

// -------------------------------------------------------------
// Tab 4: Knowledge Graph Explorer (Cytoscape.js)
// -------------------------------------------------------------
function resetGraphInspector() {
  const detailPanel = document.getElementById('graph-node-detail');
  const titleEl = document.getElementById('graph-inspector-title');
  const subtitleEl = document.getElementById('graph-inspector-subtitle');

  if (titleEl) titleEl.textContent = 'Concept & Relationship Inspector';
  if (subtitleEl) subtitleEl.textContent = 'Click any node or relationship edge to inspect details';

  if (detailPanel) {
    detailPanel.innerHTML = `
      <div id="graph-inspector-empty" class="empty-state">
        <div class="empty-state-title">No Concept Selected</div>
        <div class="empty-state-description">Click an entity node or relationship edge on the canvas to inspect ontology mapping and provenance.</div>
      </div>
    `;
  }
  if (state.cy) {
    state.cy.elements().unselect();
  }
}

function renderNodeInspector(d) {
  const detailPanel = document.getElementById('graph-node-detail');
  const titleEl = document.getElementById('graph-inspector-title');
  const subtitleEl = document.getElementById('graph-inspector-subtitle');

  if (titleEl) titleEl.textContent = d.name || d.id;
  if (subtitleEl) subtitleEl.textContent = `${d.type || 'Entity'} Node Details`;

  const confFormatted = formatConfidence(d.confidence_score);
  const provSpan = d.provenance_span ? String(d.provenance_span) : (d.provenance_offsets ? JSON.stringify(d.provenance_offsets) : 'Ontology Canonical Mapping');

  detailPanel.innerHTML = `
    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-subtle); padding-bottom: 0.5rem;">
      <h3 style="font-size: 1.05rem; color: var(--text-primary); margin: 0;">${escapeHtml(d.name || d.id)}</h3>
      <span class="badge badge-${getBadgeColor(d.type)}">${escapeHtml(d.type || 'Entity')}</span>
    </div>
    <div style="font-size: 0.82rem; display: flex; flex-direction: column; gap: 0.45rem;">
      <div><strong>Element:</strong> Graph Node (${escapeHtml(d.type || 'Entity')})</div>
      <div><strong>Node ID:</strong> <code>${escapeHtml(d.id)}</code></div>
      <div><strong>Canonical Concept:</strong> <code>${escapeHtml(d.canonical_id || 'Unmapped')}</code></div>
      ${d.preferred_label ? `<div><strong>Preferred Label:</strong> ${escapeHtml(d.preferred_label)}</div>` : ''}
      <div><strong>Extraction Confidence:</strong> ${confFormatted}</div>
      <div><strong>Provenance / Span:</strong> <code style="word-break: break-all;">${escapeHtml(provSpan)}</code></div>
      <div style="margin-top: 0.5rem; font-size: 0.72rem; color: var(--text-muted); border-top: 1px solid var(--border-subtle); padding-top: 0.5rem;">
        Safe Harbor Notice: Raw clinical narrative is de-identified and never exposed in the graph visualizer.
      </div>
    </div>
  `;
}

function renderEdgeInspector(d) {
  // FE-02: Complete Edge Inspector
  const detailPanel = document.getElementById('graph-node-detail');
  const titleEl = document.getElementById('graph-inspector-title');
  const subtitleEl = document.getElementById('graph-inspector-subtitle');

  const relType = d.relation || 'RELATED_TO';
  if (titleEl) titleEl.textContent = `Relationship: ${relType}`;
  if (subtitleEl) subtitleEl.textContent = 'Edge Provenance & Topology';

  const sourceName = state.cy ? (state.cy.$id(d.source).data('name') || d.source) : d.source;
  const targetName = state.cy ? (state.cy.$id(d.target).data('name') || d.target) : d.target;
  const confFormatted = formatConfidence(d.confidence);
  const provText = d.provenance_offsets ? JSON.stringify(d.provenance_offsets) : 'Knowledge Graph Assertion';

  detailPanel.innerHTML = `
    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid var(--border-subtle); padding-bottom: 0.5rem;">
      <h3 style="font-size: 1.05rem; color: var(--text-primary); margin: 0;">${escapeHtml(relType)}</h3>
      <span class="badge badge-purple">Relationship</span>
    </div>
    <div style="font-size: 0.82rem; display: flex; flex-direction: column; gap: 0.45rem;">
      <div><strong>Element:</strong> Graph Edge (Relationship)</div>
      <div><strong>Relationship Type:</strong> <code>${escapeHtml(relType)}</code></div>
      <div><strong>Source Node:</strong> <code>${escapeHtml(d.source)}</code> ${sourceName !== d.source ? `(${escapeHtml(sourceName)})` : ''}</div>
      <div><strong>Target Node:</strong> <code>${escapeHtml(d.target)}</code> ${targetName !== d.target ? `(${escapeHtml(targetName)})` : ''}</div>
      <div><strong>Association Confidence:</strong> ${confFormatted}</div>
      <div><strong>Provenance Offsets:</strong> <code>${escapeHtml(provText)}</code></div>
      <div style="margin-top: 0.5rem; font-size: 0.72rem; color: var(--text-muted); border-top: 1px solid var(--border-subtle); padding-top: 0.5rem;">
        Relationship topology inferred from normalized clinical entities. Zero PHI exposure in relationship attributes.
      </div>
    </div>
  `;
}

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
        selector: 'node[type = "Document"]',
        style: {
          'background-color': '#06b6d4',
          'shape': 'round-rectangle',
          'width': '64px',
          'height': '42px'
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
        selector: 'node[type = "Entity"]',
        style: { 'background-color': '#8b5cf6' }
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
        selector: 'node:selected',
        style: {
          'border-color': '#38bdf8',
          'border-width': '4px'
        }
      },
      {
        selector: 'edge:selected',
        style: {
          'width': 4,
          'line-color': '#38bdf8',
          'target-arrow-color': '#38bdf8',
          'color': '#38bdf8'
        }
      }
    ],
    elements: [],
    layout: { name: 'cose' }
  });

  // Node selection inspector
  state.cy.on('tap', 'node', (evt) => {
    const node = evt.target;
    renderNodeInspector(node.data());
  });

  // Edge selection inspector (FE-02)
  state.cy.on('tap', 'edge', (evt) => {
    const edge = evt.target;
    renderEdgeInspector(edge.data());
  });

  // Canvas background click resets inspector
  state.cy.on('tap', (evt) => {
    if (evt.target === state.cy) {
      resetGraphInspector();
    }
  });

  // Controls
  const btnZoomIn = document.getElementById('graph-btn-zoom-in');
  if (btnZoomIn) {
    btnZoomIn.addEventListener('click', () => {
      state.cy.zoom(state.cy.zoom() * 1.25);
    });
  }

  const btnZoomOut = document.getElementById('graph-btn-zoom-out');
  if (btnZoomOut) {
    btnZoomOut.addEventListener('click', () => {
      state.cy.zoom(state.cy.zoom() * 0.8);
    });
  }

  const btnFit = document.getElementById('graph-btn-fit');
  if (btnFit) {
    btnFit.addEventListener('click', () => {
      state.cy.fit();
    });
  }

  const btnReset = document.getElementById('graph-btn-reset');
  if (btnReset) {
    btnReset.addEventListener('click', () => {
      state.cy.reset();
      state.cy.fit();
      resetGraphInspector();
    });
  }

  const btnClearInspector = document.getElementById('btn-clear-inspector');
  if (btnClearInspector) {
    btnClearInspector.addEventListener('click', () => {
      resetGraphInspector();
    });
  }

  // Fetch Subgraph
  const btnFetch = document.getElementById('btn-fetch-graph');
  if (btnFetch) {
    btnFetch.addEventListener('click', async () => {
      await loadKnowledgeSubgraph();
    });
  }
}

async function loadKnowledgeSubgraph() {
  const docIdInput = document.getElementById('graph-doc-id');
  const depthInput = document.getElementById('graph-depth');
  const maxNodesInput = document.getElementById('graph-max-nodes');
  const btnFetch = document.getElementById('btn-fetch-graph');
  const banner = document.getElementById('graph-status-banner');

  const docId = docIdInput ? docIdInput.value.trim() : '';
  const depth = depthInput ? depthInput.value : '2';
  const maxNodes = maxNodesInput ? maxNodesInput.value : '50';

  // Reset inspector and banner on each fetch
  resetGraphInspector();
  if (banner) {
    banner.classList.add('hidden');
    banner.innerHTML = '';
  }

  if (btnFetch) {
    btnFetch.disabled = true;
    btnFetch.innerHTML = '<span class="spinner"></span> Loading Subgraph...';
  }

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

    const nodeCount = (data.nodes || []).length;
    const edgeCount = (data.edges || []).length;

    if (banner) {
      if (data.truncated) {
        banner.innerHTML = `
          <div style="padding: 0.75rem 1rem; background: var(--accent-amber-glow); border: 1px solid var(--accent-amber); border-radius: var(--radius-sm); color: var(--accent-amber); font-size: 0.85rem; display: flex; align-items: center; justify-content: space-between;">
            <span><strong>Safety Cap Applied:</strong> Subgraph traversal truncated at safety limit (Max Nodes: ${escapeHtml(maxNodes)}, Max Edges: 100). Displaying first ${nodeCount} nodes and ${edgeCount} relationships.</span>
          </div>
        `;
        banner.classList.remove('hidden');
      } else if (nodeCount === 0) {
        banner.innerHTML = `
          <div style="padding: 0.75rem 1rem; background: var(--bg-surface); border: 1px solid var(--border-subtle); border-radius: var(--radius-sm); color: var(--text-muted); font-size: 0.85rem; display: flex; align-items: center; justify-content: space-between;">
            <span>No knowledge graph elements found for ${docId ? `Document ID '<code>${escapeHtml(docId)}</code>'` : 'query'}. Try running the pipeline or clearing the filter.</span>
            <button id="btn-retry-graph-fetch" class="btn btn-secondary" style="font-size: 0.75rem; padding: 4px 10px;">Retry</button>
          </div>
        `;
        banner.classList.remove('hidden');
        const btnRetry = document.getElementById('btn-retry-graph-fetch');
        if (btnRetry) btnRetry.addEventListener('click', loadKnowledgeSubgraph);
      }
    }

    const truncNote = data.truncated ? ' (truncated by safety limits)' : '';
    showToast(`Loaded ${nodeCount} nodes, ${edgeCount} relationships${truncNote}.`, 'success');
  } catch (err) {
    if (state.cy) state.cy.elements().remove();

    let errorMsg = escapeHtml(err.message || 'Unknown graph service error');
    if (err.status === 404) {
      errorMsg = `Document '${escapeHtml(docId)}' not found in Knowledge Graph (HTTP 404). Ensure document was ingested with persist=true.`;
    } else if (err.status === 403) {
      errorMsg = `Access Denied (HTTP 403): You are not authorized to view Document '${escapeHtml(docId)}' owned by another researcher.`;
    } else if (err.status === 401) {
      errorMsg = 'Authentication required (HTTP 401). Please verify your token.';
    } else if (err.status === 500) {
      errorMsg = `Knowledge Graph service error (HTTP 500). Neo4j service may be starting or unavailable.`;
    }

    if (banner) {
      banner.innerHTML = `
        <div style="padding: 0.75rem 1rem; background: var(--accent-rose-glow); border: 1px solid var(--accent-rose); border-radius: var(--radius-sm); color: var(--accent-rose); font-size: 0.85rem; display: flex; align-items: center; justify-content: space-between;">
          <span>${errorMsg}</span>
          <button id="btn-retry-graph-fetch" class="btn btn-secondary" style="font-size: 0.75rem; padding: 4px 10px;">Retry</button>
        </div>
      `;
      banner.classList.remove('hidden');
      const btnRetry = document.getElementById('btn-retry-graph-fetch');
      if (btnRetry) btnRetry.addEventListener('click', loadKnowledgeSubgraph);
    }

    const detailPanel = document.getElementById('graph-node-detail');
    if (detailPanel) {
      detailPanel.innerHTML = `
        <div style="color: var(--accent-rose); text-align: center; padding: 2rem;">
          <p style="font-weight: 600; margin-bottom: 0.5rem;">Graph Load Error</p>
          <p style="font-size: 0.82rem; color: var(--text-muted);">${errorMsg}</p>
        </div>
      `;
    }

    showToast(`Failed to load knowledge graph: ${err.message}`, 'error');
  } finally {
    if (btnFetch) {
      btnFetch.disabled = false;
      btnFetch.textContent = 'Load Knowledge Subgraph';
    }
  }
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
        canonical_id: n.canonical_id || null,
        confidence_score: (typeof n.confidence_score === 'number' && Number.isFinite(n.confidence_score)) ? n.confidence_score : null,
        provenance_offsets: n.provenance_offsets || null,
        preferred_label: (n.properties && n.properties.preferred_label) || null,
        provenance_span: (n.properties && n.properties.provenance_span) || null
      }
    });
  });

  (subgraphData.edges || []).forEach((e, idx) => {
    elements.push({
      data: {
        id: `e_${idx}`,
        source: e.source,
        target: e.target,
        relation: e.relation_type || 'RELATED_TO',
        confidence: (typeof e.confidence === 'number' && Number.isFinite(e.confidence)) ? e.confidence : null,
        provenance_offsets: e.provenance_offsets || null
      }
    });
  });

  state.cy.elements().remove();
  state.cy.add(elements);
  state.cy.layout({ name: 'cose', animate: false }).run();
  state.cy.fit();
  resetGraphInspector();
}

// -------------------------------------------------------------
// Tab 5: System Profiling & Benchmark Dashboard
// -------------------------------------------------------------
function initProfiling() {
  updateProfilingStats();
  loadSystemHealth();
  loadGraphStats();
  loadAuditRecords();

  const btnRefreshHealth = document.getElementById('btn-refresh-system-health');
  if (btnRefreshHealth) {
    btnRefreshHealth.addEventListener('click', () => {
      loadSystemHealth();
      showToast('System infrastructure health refreshed.', 'info');
    });
  }

  const btnRetryHealth = document.getElementById('btn-retry-system-health');
  if (btnRetryHealth) {
    btnRetryHealth.addEventListener('click', loadSystemHealth);
  }

  const btnRefreshGraph = document.getElementById('btn-refresh-graph-stats');
  if (btnRefreshGraph) {
    btnRefreshGraph.addEventListener('click', () => {
      loadGraphStats();
      showToast('Graph statistics refreshed.', 'info');
    });
  }

  const btnRetryGraph = document.getElementById('btn-retry-graph-stats');
  if (btnRetryGraph) {
    btnRetryGraph.addEventListener('click', loadGraphStats);
  }

  const btnRefreshAudit = document.getElementById('btn-refresh-audit');
  if (btnRefreshAudit) {
    btnRefreshAudit.addEventListener('click', () => {
      loadAuditRecords();
      showToast('Audit trail refreshed.', 'info');
    });
  }

  const btnRetryAudit = document.getElementById('btn-retry-audit');
  if (btnRetryAudit) {
    btnRetryAudit.addEventListener('click', loadAuditRecords);
  }

  const filterAction = document.getElementById('audit-filter-action');
  if (filterAction) {
    filterAction.addEventListener('change', loadAuditRecords);
  }

  const filterDoc = document.getElementById('audit-filter-doc');
  if (filterDoc) {
    filterDoc.addEventListener('keyup', (e) => {
      if (e.key === 'Enter') {
        loadAuditRecords();
      }
    });
  }
}

function updateProfilingStats() {
  const liveLatEl = document.getElementById('prof-live-latency');
  const sessionDocsEl = document.getElementById('prof-session-docs');

  if (liveLatEl) {
    if (state.lastPipelineLatencyMs !== null) {
      liveLatEl.textContent = `${state.lastPipelineLatencyMs} ms`;
    } else {
      liveLatEl.textContent = '-- ms';
    }
  }
  if (sessionDocsEl) {
    sessionDocsEl.textContent = state.sessionDocsProcessed.toString();
  }
}

async function loadSystemHealth() {
  const loadingEl = document.getElementById('system-health-loading');
  const errorEl = document.getElementById('system-health-error');
  const errorMsgEl = document.getElementById('system-health-error-msg');
  const statusApi = document.getElementById('health-status-api');
  const statusNeo4j = document.getElementById('health-status-neo4j');
  const statusRedis = document.getElementById('health-status-redis');
  const overallReadiness = document.getElementById('health-overall-readiness');
  const timestampEl = document.getElementById('system-health-timestamp');

  if (loadingEl) loadingEl.style.display = 'block';
  if (errorEl) errorEl.classList.add('hidden');

  try {
    const res = await fetch('/health/ready');
    const data = await res.json().catch(() => ({}));

    if (timestampEl) {
      timestampEl.textContent = data.timestamp
        ? new Date(data.timestamp).toLocaleTimeString()
        : new Date().toLocaleTimeString();
    }

    // If HTTP response was received (even 503), the API server is alive
    if (statusApi) {
      statusApi.textContent = 'HEALTHY (ONLINE)';
      statusApi.className = 'badge badge-emerald';
    }

    // Neo4j component probe
    const neo = data.components?.neo4j;
    if (statusNeo4j) {
      if (neo?.status === 'ok') {
        statusNeo4j.textContent = `HEALTHY (${neo.latency_ms} ms)`;
        statusNeo4j.className = 'badge badge-emerald';
      } else if (neo?.status === 'error') {
        const rawErr = neo.error || 'Connection Failed';
        const displayErr = rawErr.length > 28 ? `${rawErr.slice(0, 28)}...` : rawErr;
        statusNeo4j.textContent = `UNHEALTHY (${displayErr})`;
        statusNeo4j.className = 'badge badge-rose';
      } else {
        statusNeo4j.textContent = 'UNKNOWN';
        statusNeo4j.className = 'badge badge-amber';
      }
    }

    // Redis component probe
    const red = data.components?.redis;
    if (statusRedis) {
      if (red?.status === 'ok') {
        statusRedis.textContent = `HEALTHY (${red.latency_ms} ms)`;
        statusRedis.className = 'badge badge-emerald';
      } else if (red?.status === 'error') {
        statusRedis.textContent = 'UNHEALTHY (DISCONNECTED)';
        statusRedis.className = 'badge badge-rose';
      } else {
        statusRedis.textContent = 'UNKNOWN';
        statusRedis.className = 'badge badge-amber';
      }
    }

    // Overall readiness
    if (overallReadiness) {
      if (res.ok && data.status === 'ready') {
        overallReadiness.textContent = 'READY';
        overallReadiness.className = 'badge badge-emerald';
      } else {
        overallReadiness.textContent = 'DEGRADED';
        overallReadiness.className = 'badge badge-rose';
      }
    }

    state.consecutiveDashboardPollErrors = 0;
  } catch (err) {
    if (errorEl) {
      errorEl.classList.remove('hidden');
      if (errorMsgEl) errorMsgEl.textContent = `System health probe unreachable: ${err.message}`;
    }
    if (statusApi) {
      statusApi.textContent = 'UNAVAILABLE';
      statusApi.className = 'badge badge-rose';
    }
    if (statusNeo4j) {
      statusNeo4j.textContent = 'NOT CONNECTED';
      statusNeo4j.className = 'badge badge-rose';
    }
    if (statusRedis) {
      statusRedis.textContent = 'NOT CONNECTED';
      statusRedis.className = 'badge badge-rose';
    }
    if (overallReadiness) {
      overallReadiness.textContent = 'UNREACHABLE';
      overallReadiness.className = 'badge badge-rose';
    }
    state.consecutiveDashboardPollErrors++;
    throw err;
  } finally {
    if (loadingEl) loadingEl.style.display = 'none';
  }
}

function startDashboardPolling() {
  if (state.dashboardPollingIntervalId !== null) {
    return;
  }
  state.consecutiveDashboardPollErrors = 0;
  state.dashboardPollingIntervalId = setInterval(pollDashboardLiveMetrics, 10000);
}

function stopDashboardPolling() {
  if (state.dashboardPollingIntervalId !== null) {
    clearInterval(state.dashboardPollingIntervalId);
    state.dashboardPollingIntervalId = null;
  }
  state.isDashboardPollingRunning = false;
}

async function pollDashboardLiveMetrics() {
  if (state.isDashboardPollingRunning) {
    return;
  }
  if (document.hidden) {
    return;
  }
  const profTab = document.getElementById('tab-profiling');
  if (!profTab || !profTab.classList.contains('active')) {
    stopDashboardPolling();
    return;
  }

  state.isDashboardPollingRunning = true;
  try {
    await Promise.allSettled([
      loadSystemHealth(),
      loadGraphStats()
    ]);
  } catch {
    // Handled in individual functions
  } finally {
    state.isDashboardPollingRunning = false;
  }

  if (state.consecutiveDashboardPollErrors >= 5) {
    stopDashboardPolling();
    showToast('Dashboard live polling paused due to consecutive connection failures. Click Refresh to retry.', 'warning');
  }
}

async function loadGraphStats() {
  const loadingEl = document.getElementById('graph-stats-loading');
  const errorEl = document.getElementById('graph-stats-error');
  const errorMsgEl = document.getElementById('graph-stats-error-msg');
  const emptyEl = document.getElementById('graph-stats-empty');
  const dbStatusEl = document.getElementById('graph-stat-db-status');
  const timestampEl = document.getElementById('graph-stat-timestamp');

  if (loadingEl) loadingEl.style.display = 'block';
  if (errorEl) errorEl.classList.add('hidden');
  if (emptyEl) emptyEl.classList.add('hidden');

  try {
    const data = await apiFetch('/api/v1/graph/stats');

    const nodeCount = data.node_count ?? (data.canonical_entity_nodes + data.document_nodes) ?? 0;
    const edgeCount = data.edge_count ?? data.total_relationships ?? 0;
    const entityCount = data.canonical_entity_nodes ?? 0;
    const quarCount = data.quarantined_records_pending ?? 0;

    const elNodes = document.getElementById('graph-stat-nodes');
    const elEdges = document.getElementById('graph-stat-edges');
    const elEntities = document.getElementById('graph-stat-entities');
    const elQuar = document.getElementById('graph-stat-quarantine');

    if (elNodes) elNodes.textContent = nodeCount.toLocaleString();
    if (elEdges) elEdges.textContent = edgeCount.toLocaleString();
    if (elEntities) elEntities.textContent = entityCount.toLocaleString();
    if (elQuar) elQuar.textContent = quarCount.toLocaleString();

    if (dbStatusEl) {
      dbStatusEl.textContent = data.database_status || 'ONLINE';
      dbStatusEl.className = data.database_status === 'ONLINE' ? 'badge badge-emerald' : 'badge badge-rose';
    }

    if (timestampEl) {
      timestampEl.textContent = data.timestamp ? new Date(data.timestamp).toLocaleTimeString() : new Date().toLocaleTimeString();
    }

    if (nodeCount === 0 && edgeCount === 0) {
      if (emptyEl) emptyEl.classList.remove('hidden');
    }
  } catch (err) {
    if (errorEl) {
      errorEl.classList.remove('hidden');
      const isAuthErr = err.status === 401 || (err.message && (err.message.includes('401') || err.message.includes('INVALID_CREDENTIALS') || err.message.includes('AUTHENTICATION_REQUIRED')));
      if (isAuthErr) {
        if (errorMsgEl) errorMsgEl.textContent = 'Unauthorized: Valid authentication token required to query graph telemetry (HTTP 401).';
      } else {
        if (errorMsgEl) errorMsgEl.textContent = `Graph Telemetry Query Failed: ${err.message}`;
      }
    }
    if (dbStatusEl) {
      dbStatusEl.textContent = 'UNAVAILABLE';
      dbStatusEl.className = 'badge badge-rose';
    }
  } finally {
    if (loadingEl) loadingEl.style.display = 'none';
  }
}

async function loadAuditRecords() {
  const loadingEl = document.getElementById('audit-loading');
  const errorEl = document.getElementById('audit-error');
  const errorMsgEl = document.getElementById('audit-error-msg');
  const emptyEl = document.getElementById('audit-empty');
  const tbodyEl = document.getElementById('audit-records-tbody');
  const totalShownEl = document.getElementById('audit-total-shown');

  const filterAction = document.getElementById('audit-filter-action')?.value || '';
  const filterDoc = document.getElementById('audit-filter-doc')?.value.trim() || '';

  if (loadingEl) loadingEl.style.display = 'block';
  if (errorEl) errorEl.classList.add('hidden');
  if (emptyEl) emptyEl.classList.add('hidden');

  let url = '/api/v1/audit/records?limit=50';
  if (filterAction) url += `&action=${encodeURIComponent(filterAction)}`;
  if (filterDoc) url += `&document_id=${encodeURIComponent(filterDoc)}`;

  try {
    const data = await apiFetch(url);
    const records = data.records || [];

    if (totalShownEl) totalShownEl.textContent = records.length.toString();

    if (records.length === 0) {
      if (tbodyEl) tbodyEl.innerHTML = '';
      if (emptyEl) emptyEl.classList.remove('hidden');
      return;
    }

    if (tbodyEl) {
      tbodyEl.innerHTML = records.map(r => {
        // Sanitize details: Key-Value badges with strictly NO raw PHI or raw narrative text
        let detailsHtml = '<span style="color: var(--text-muted); font-size: 0.75rem;">None</span>';
        if (r.details && typeof r.details === 'object' && Object.keys(r.details).length > 0) {
          detailsHtml = Object.entries(r.details)
            .map(([k, v]) => {
              // Never render raw narrative text or PHI
              if (k.toLowerCase().includes('text') || k.toLowerCase().includes('narrative') || k.toLowerCase().includes('raw')) {
                return '';
              }
              const displayVal = typeof v === 'object' ? JSON.stringify(v) : String(v);
              return `<span class="audit-detail-pill"><strong>${escapeHtml(k)}:</strong> ${escapeHtml(displayVal)}</span>`;
            })
            .filter(Boolean)
            .join(' ');
          if (!detailsHtml) detailsHtml = '<span class="audit-detail-pill">Sanitized</span>';
        }

        const roleBadgeColor = r.actor_role === 'PHYSICIAN_REVIEWER' ? 'amber' : r.actor_role === 'SYSTEM_ADMIN' ? 'rose' : 'purple';
        const formattedTime = r.timestamp ? escapeHtml(r.timestamp.replace('T', ' ').substring(0, 19)) : 'N/A';

        return `
          <tr>
            <td><code>${escapeHtml(r.event_id || 'N/A')}</code></td>
            <td style="font-family: var(--font-mono); font-size: 0.78rem;">${formattedTime}</td>
            <td><span class="badge badge-cyan">${escapeHtml(r.action || 'UNKNOWN')}</span></td>
            <td><code>${escapeHtml(r.document_id || 'GLOBAL')}</code></td>
            <td style="font-size: 0.82rem; font-weight: 500;">${escapeHtml(r.actor_id || 'anonymous')}</td>
            <td><span class="badge badge-${roleBadgeColor}">${escapeHtml(r.actor_role || 'RESEARCHER')}</span></td>
            <td>${detailsHtml}</td>
          </tr>
        `;
      }).join('');
    }
  } catch (err) {
    if (errorEl) {
      errorEl.classList.remove('hidden');
      const is401 = err.status === 401 || (err.message && (err.message.includes('401') || err.message.includes('INVALID_CREDENTIALS') || err.message.includes('AUTHENTICATION_REQUIRED')));
      const is403 = err.status === 403 || (err.message && (err.message.includes('403') || err.message.includes('FORBIDDEN')));
      if (is401) {
        if (errorMsgEl) errorMsgEl.textContent = 'Unauthorized: Authentication credentials required to view clinical audit trail (HTTP 401).';
      } else if (is403) {
        if (errorMsgEl) errorMsgEl.textContent = 'Forbidden: Principal lacks required role for audit log review (HTTP 403).';
      } else {
        if (errorMsgEl) errorMsgEl.textContent = `Failed to query audit trail: ${err.message}`;
      }
    }
    if (tbodyEl) tbodyEl.innerHTML = '';
    if (totalShownEl) totalShownEl.textContent = '0';
  } finally {
    if (loadingEl) loadingEl.style.display = 'none';
  }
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
    case 'Document': return 'cyan';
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

  // Accessible live announcements (G-A11Y-07)
  if (typeof toast.setAttribute === 'function') {
    if (type === 'error') {
      toast.setAttribute('role', 'alert');
      toast.setAttribute('aria-live', 'assertive');
    } else {
      toast.setAttribute('role', 'status');
      toast.setAttribute('aria-live', 'polite');
    }
  }

  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(100%)';
    toast.style.transition = 'all 0.3s ease-in';
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

// -------------------------------------------------------------
// G-DATA-01: Confidence Formatting Utility
// -------------------------------------------------------------
/**
 * Format confidence score into percentage or 'N/A'.
 * Never defaults to 1.0 / 100% when missing or invalid.
 * Valid range: finite number 0.0 <= value <= 1.0.
 */
function formatConfidence(value) {
  if (
    value === null ||
    value === undefined ||
    typeof value !== 'number' ||
    !Number.isFinite(value) ||
    value < 0 ||
    value > 1
  ) {
    return 'N/A';
  }
  return `${Math.round(value * 100)}%`;
}

// -------------------------------------------------------------
// G-DATA-03: Quarantine Draft Payload PHI Protection & Allowlist Sanitizer
// -------------------------------------------------------------
const SAFE_QUARANTINE_PAYLOAD_KEYS = new Set([
  'document_id',
  'record_id',
  'status',
  'confidence',
  'confidence_score',
  'entity_count',
  'relationship_count',
  'quarantine_reason',
  'reason',
  'created_at',
  'metadata',
  'entities',
  'relations',
  'relationships'
]);

const SAFE_METADATA_KEYS = new Set([
  'source',
  'entity_count',
  'relationship_count',
  'pipeline_version',
  'model_version',
  'timestamp',
  'processing_time_ms'
]);

const SAFE_ENTITY_KEYS = new Set([
  'id',
  'entity_id',
  'label',
  'type',
  'canonical_id',
  'confidence_score',
  'provenance_offsets'
]);

const SAFE_RELATION_KEYS = new Set([
  'source_id',
  'target_id',
  'source',
  'target',
  'relation_type',
  'relation',
  'confidence',
  'provenance_offsets'
]);

// Contract-backed validation rules for quarantine payload fields
const SAFE_TOKEN_RE = /^[A-Za-z0-9_.:#-]{1,64}$/;
const SAFE_ONTOLOGY_LABEL_RE = /^[A-Za-z0-9_]{1,32}$/;
const SAFE_RELATION_PREDICATE_RE = /^[A-Z0-9_]{1,64}$/;
const SAFE_VERSION_RE = /^[a-zA-Z0-9._-]{1,32}$/;
const SAFE_ISO_DATE_RE = /^\d{4}-\d{2}-\d{2}[T\s\d:.Z+-]*$/;

/**
 * Strictly sanitizes quarantine draft payload before rendering.
 * Never displays raw clinical narratives, patient names, phone, email,
 * or unvetted nested structures.
 * Uses an explicit allowlist policy; never leaks raw backend payloads.
 */
function sanitizeQuarantineDraftPayload(rawPayload, rec) {
  if (!rawPayload || typeof rawPayload !== 'object') {
    // If no draft_payload exists on record, provide a clean safe metadata view from rec
    if (rec && typeof rec === 'object') {
      const safeScore = (typeof rec.confidence_score === 'number' && Number.isFinite(rec.confidence_score))
        ? rec.confidence_score
        : null;
      const rawReason = (typeof rec.quarantine_reason === 'string' && rec.quarantine_reason.trim())
        ? rec.quarantine_reason.trim()
        : (typeof rec.reason === 'string' && rec.reason.trim() ? rec.reason.trim() : 'Safety Threshold Violation');
      const safeReason = (rawReason && !rawReason.includes('\n') && !rawReason.includes('<') && rawReason.length <= 128)
        ? rawReason
        : 'Safety Threshold Violation';

      return {
        document_id: (typeof rec.document_id === 'string' && SAFE_TOKEN_RE.test(rec.document_id.trim())) ? rec.document_id.trim() : 'N/A',
        record_id: (typeof rec.record_id === 'string' && SAFE_TOKEN_RE.test(rec.record_id.trim())) ? rec.record_id.trim() : '-',
        status: (typeof rec.status === 'string' && /^(PENDING|APPROVED|REJECTED)$/.test(rec.status.trim())) ? rec.status.trim() : 'PENDING',
        confidence_score: safeScore,
        entity_count: (typeof rec.entity_count === 'number' && Number.isInteger(rec.entity_count) && rec.entity_count >= 0) ? rec.entity_count : 0,
        relationship_count: (typeof rec.relationship_count === 'number' && Number.isInteger(rec.relationship_count) && rec.relationship_count >= 0) ? rec.relationship_count : 0,
        quarantine_reason: safeReason,
        created_at: (typeof rec.created_at === 'string' && rec.created_at.trim().length <= 64) ? rec.created_at.trim() : 'N/A'
      };
    }
    return { notice: 'No draft payload available.' };
  }

  let payload = rawPayload;
  if (typeof rawPayload === 'string') {
    try {
      payload = JSON.parse(rawPayload);
      if (!payload || typeof payload !== 'object') {
        return { notice: 'Unparseable or non-object draft payload.' };
      }
    } catch (_) {
      return { notice: 'Non-JSON string draft payload withheld for PHI safety.' };
    }
  }

  const sanitized = {};

  for (const [key, value] of Object.entries(payload)) {
    if (!SAFE_QUARANTINE_PAYLOAD_KEYS.has(key)) {
      continue;
    }

    if (key === 'document_id' || key === 'record_id') {
      if (typeof value === 'string' && SAFE_TOKEN_RE.test(value.trim())) {
        sanitized[key] = value.trim();
      }
    } else if (key === 'status') {
      if (typeof value === 'string' && /^(PENDING|APPROVED|REJECTED)$/.test(value.trim())) {
        sanitized[key] = value.trim();
      }
    } else if (key === 'confidence' || key === 'confidence_score') {
      if (typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1) {
        sanitized[key] = value;
      }
    } else if (key === 'entity_count' || key === 'relationship_count') {
      if (typeof value === 'number' && Number.isInteger(value) && value >= 0) {
        sanitized[key] = value;
      }
    } else if (key === 'quarantine_reason' || key === 'reason') {
      if (typeof value === 'string' && value.trim() && !value.includes('\n') && !value.includes('<')) {
        sanitized[key] = value.trim().slice(0, 128);
      }
    } else if (key === 'created_at') {
      if (typeof value === 'string' && value.trim().length <= 64 && (SAFE_ISO_DATE_RE.test(value.trim()) || SAFE_TOKEN_RE.test(value.trim()))) {
        sanitized[key] = value.trim();
      } else if (typeof value === 'number' && Number.isFinite(value)) {
        sanitized[key] = value;
      }
    } else if (key === 'metadata') {
      if (value && typeof value === 'object' && !Array.isArray(value)) {
        const safeMeta = {};
        for (const [mKey, mVal] of Object.entries(value)) {
          if (!SAFE_METADATA_KEYS.has(mKey)) continue;
          if (mKey === 'source') {
            if (typeof mVal === 'string' && SAFE_TOKEN_RE.test(mVal.trim())) {
              safeMeta[mKey] = mVal.trim();
            }
          } else if (mKey === 'pipeline_version' || mKey === 'model_version') {
            if (typeof mVal === 'string' && SAFE_VERSION_RE.test(mVal.trim())) {
              safeMeta[mKey] = mVal.trim();
            }
          } else if (mKey === 'entity_count' || mKey === 'relationship_count') {
            if (typeof mVal === 'number' && Number.isInteger(mVal) && mVal >= 0) {
              safeMeta[mKey] = mVal;
            }
          } else if (mKey === 'processing_time_ms') {
            if (typeof mVal === 'number' && Number.isFinite(mVal) && mVal >= 0) {
              safeMeta[mKey] = mVal;
            }
          } else if (mKey === 'timestamp') {
            if (typeof mVal === 'string' && mVal.trim().length <= 64) {
              safeMeta[mKey] = mVal.trim();
            } else if (typeof mVal === 'number' && Number.isFinite(mVal)) {
              safeMeta[mKey] = mVal;
            }
          }
        }
        sanitized.metadata = safeMeta;
      }
    } else if (key === 'entities') {
      if (Array.isArray(value)) {
        sanitized.entities = value.slice(0, 50).map(ent => {
          if (!ent || typeof ent !== 'object' || Array.isArray(ent)) return null;
          const safeEnt = {};
          for (const [eKey, eVal] of Object.entries(ent)) {
            if (!SAFE_ENTITY_KEYS.has(eKey)) continue;
            if (eKey === 'id' || eKey === 'entity_id') {
              if (typeof eVal === 'string' && SAFE_TOKEN_RE.test(eVal.trim())) {
                safeEnt[eKey] = eVal.trim();
              }
            } else if (eKey === 'label' || eKey === 'type') {
              if (typeof eVal === 'string' && SAFE_ONTOLOGY_LABEL_RE.test(eVal.trim())) {
                safeEnt[eKey] = eVal.trim();
              }
            } else if (eKey === 'canonical_id') {
              if (typeof eVal === 'string' && SAFE_TOKEN_RE.test(eVal.trim())) {
                safeEnt[eKey] = eVal.trim();
              }
            } else if (eKey === 'confidence_score') {
              if (typeof eVal === 'number' && Number.isFinite(eVal) && eVal >= 0 && eVal <= 1) {
                safeEnt[eKey] = eVal;
              }
            } else if (eKey === 'provenance_offsets') {
              if (Array.isArray(eVal) && eVal.length === 2 && eVal.every(n => typeof n === 'number' && Number.isInteger(n) && n >= 0)) {
                safeEnt[eKey] = eVal;
              }
            }
          }
          return Object.keys(safeEnt).length > 0 ? safeEnt : null;
        }).filter(Boolean);
      }
    } else if (key === 'relations' || key === 'relationships') {
      if (Array.isArray(value)) {
        sanitized[key] = value.slice(0, 50).map(rel => {
          if (!rel || typeof rel !== 'object' || Array.isArray(rel)) return null;
          const safeRel = {};
          for (const [rKey, rVal] of Object.entries(rel)) {
            if (!SAFE_RELATION_KEYS.has(rKey)) continue;
            if (rKey === 'source_id' || rKey === 'target_id' || rKey === 'source' || rKey === 'target') {
              if (typeof rVal === 'string' && SAFE_TOKEN_RE.test(rVal.trim())) {
                safeRel[rKey] = rVal.trim();
              }
            } else if (rKey === 'relation_type' || rKey === 'relation') {
              if (typeof rVal === 'string' && SAFE_RELATION_PREDICATE_RE.test(rVal.trim())) {
                safeRel[rKey] = rVal.trim();
              }
            } else if (rKey === 'confidence') {
              if (typeof rVal === 'number' && Number.isFinite(rVal) && rVal >= 0 && rVal <= 1) {
                safeRel[rKey] = rVal;
              }
            } else if (rKey === 'provenance_offsets') {
              if (Array.isArray(rVal) && rVal.length === 2 && rVal.every(n => typeof n === 'number' && Number.isInteger(n) && n >= 0)) {
                safeRel[rKey] = rVal;
              }
            }
          }
          return Object.keys(safeRel).length > 0 ? safeRel : null;
        }).filter(Boolean);
      }
    }
  }

  // Preserve core safe identifiers from rec if missing in payload
  if (rec && typeof rec === 'object') {
    if (!sanitized.document_id && typeof rec.document_id === 'string' && SAFE_TOKEN_RE.test(rec.document_id.trim())) {
      sanitized.document_id = rec.document_id.trim();
    }
    if (!sanitized.record_id && typeof rec.record_id === 'string' && SAFE_TOKEN_RE.test(rec.record_id.trim())) {
      sanitized.record_id = rec.record_id.trim();
    }
    if (!sanitized.status && typeof rec.status === 'string' && /^(PENDING|APPROVED|REJECTED)$/.test(rec.status.trim())) {
      sanitized.status = rec.status.trim();
    }
  }

  return sanitized;
}

// Export helpers for testing in Node / CI environments
if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    state,
    formatConfidence,
    sanitizeQuarantineDraftPayload,
    selectQuarantineRecord,
    initWorkbench,
    initTabNavigation,
    switchTab,
    initHealthChecker,
    TAB_HASH_MAP,
    TAB_TITLE_MAP,
    HASH_TAB_MAP,
    escapeHtml,
    getBadgeColor,
    SAFE_QUARANTINE_PAYLOAD_KEYS,
    SAFE_METADATA_KEYS,
    SAFE_ENTITY_KEYS,
    SAFE_RELATION_KEYS,
    SAFE_TOKEN_RE,
    SAFE_ONTOLOGY_LABEL_RE,
    SAFE_RELATION_PREDICATE_RE
  };
}
