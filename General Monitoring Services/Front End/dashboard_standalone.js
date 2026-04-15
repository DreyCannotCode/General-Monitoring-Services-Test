const API_ENDPOINTS = {
  logs: '/api/data/logs',
  health: '/api/health',
  metrics: '/api/config/metrics',
  assets: '/api/config/assets',
  summary: '/api/predictions/summary',
};

const API_BASE_CANDIDATES = Array.from(new Set([
  window.location.origin,
  'http://127.0.0.1:5000',
  'http://localhost:5000',
]));

let METRICS_CONFIG = { metrics: [] };
let ASSETS_CONFIG = { assets: [] };
let logsData = [];
let predictionsData = [];
let currentAssetId = 'ALL';
let currentLogView = 'ALL';
let currentDataset = 'IOT';
let highestRiskAssetId = 'ALL';
let currentDetailAssetId = '';

const SUMMARY_METRICS = [
  { name: 'hardware_health', label: 'Hardware Health', unit: '%' },
  { name: 'software_health', label: 'Software Health', unit: '%' },
  { name: 'overall_health', label: 'Overall Health', unit: '%' },
  { name: 'failure_risk', label: 'Model Failure Risk', unit: '%' },
];

function byId(id) {
  return document.getElementById(id);
}

function avgValid(values) {
  const valid = values.filter((value) => typeof value === 'number' && !Number.isNaN(value));
  return valid.length ? valid.reduce((sum, value) => sum + value, 0) / valid.length : null;
}

function setTextIfExists(id, value) {
  const element = byId(id);
  if (element) {
    element.textContent = value;
  }
}

function setStatusBadge(id, label, isHealthy) {
  const element = byId(id);
  if (!element) return;
  element.textContent = label;
  element.className = `fw-bold ${isHealthy ? 'text-success' : 'text-danger'}`;
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function ensureServedOverHttp() {
  if (window.location.protocol !== 'file:') {
    return true;
  }

  setTextIfExists('statusMessage', 'Run start_dashboard.ps1 so the Flask API is available.');
  console.warn('Dashboard must be served over HTTP to use the API endpoints.');
  return false;
}

async function fetchJson(url) {
  const errors = [];

  for (const baseUrl of API_BASE_CANDIDATES) {
    const targetUrl = url.startsWith('http') ? url : `${baseUrl}${url}`;

    try {
      const response = await fetch(targetUrl, { cache: 'no-store' });
      if (!response.ok) {
        errors.push(`${targetUrl} -> ${response.status} ${response.statusText}`);
        continue;
      }

      if (baseUrl !== window.location.origin) {
        setTextIfExists('statusMessage', `Connected to API at ${baseUrl}`);
      }
      return response.json();
    } catch (error) {
      errors.push(`${targetUrl} -> ${error.message}`);
    }
  }

  throw new Error(errors.join(' | '));
}

function scoreHigherIsBetter(value, minRange = 0, maxRange = 100) {
  if (value == null || Number.isNaN(value)) return null;
  return clamp(((value - minRange) / (maxRange - minRange)) * 100, 0, 100);
}

function scoreLowerIsBetter(value, minRange = 0, maxRange = 100) {
  if (value == null || Number.isNaN(value)) return null;
  return clamp(((maxRange - value) / (maxRange - minRange)) * 100, 0, 100);
}

function computeHardwareHealth(cpu, battery) {
  return avgValid([
    scoreLowerIsBetter(cpu, 0, 100),
    scoreHigherIsBetter(battery, 0, 100),
  ]);
}

function computeSoftwareHealth(latency, packetLoss, workload) {
  return avgValid([
    scoreLowerIsBetter(latency, 0, 300),
    scoreLowerIsBetter(packetLoss, 0, 10),
    scoreLowerIsBetter(workload, 0, 10),
  ]);
}

function computeNetworkHealth(latency, packetLoss) {
  return avgValid([
    scoreLowerIsBetter(latency, 0, 300),
    scoreLowerIsBetter(packetLoss, 0, 10),
  ]);
}

function getFailureRisk(row) {
  const direct = Number(row.failure_risk);
  if (!Number.isNaN(direct)) {
    return clamp(direct, 0, 1);
  }

  const predicted = Number(row.will_fail_predicted ?? row.will_fail_24h ?? 0);
  if (!Number.isNaN(predicted)) {
    return predicted > 0 ? 0.75 : 0.2;
  }

  const derived = 1 - ((Number(row.overall_health) || 50) / 100);
  return clamp(derived, 0, 1);
}

function getProtocolState(row) {
  const risk = getFailureRisk(row);
  const labelWillFail = Number(row.will_fail_24h) === 1;
  const predictedWillFail = Number(row.will_fail_predicted) === 1 || risk >= 0.5;

  if (labelWillFail && !predictedWillFail) {
    return {
      risk,
      effectiveRisk: Math.max(risk, 0.5),
      riskClass: 'table-warning',
      status: 'Monitor',
      action: 'Close monitoring recommended',
    };
  }

  if (labelWillFail || predictedWillFail) {
    return {
      risk,
      effectiveRisk: Math.max(risk, 0.5),
      riskClass: 'table-danger',
      status: 'HIGH RISK',
      action: 'Immediate maintenance',
    };
  }

  if (risk >= 0.3) {
    return {
      risk,
      effectiveRisk: risk,
      riskClass: 'table-warning',
      status: 'Monitor',
      action: 'Schedule check',
    };
  }

  return {
    risk,
    effectiveRisk: risk,
    riskClass: 'table-success',
    status: 'OK',
    action: 'Normal operation',
  };
}

function normalizeRow(row) {
  const normalized = { ...row };
  normalized.asset_id = row.asset_id || row.Device_ID || row.device || row.device_id || 'UNKNOWN';
  normalized.timestamp = row.timestamp || row.Timestamp || row.date || row.time || '';

  normalized.metric_1 = Number(row.metric_1 ?? Number.NaN);
  normalized.metric_2 = Number(row.metric_2 ?? Number.NaN);
  normalized.metric_3 = Number(row.metric_3 ?? Number.NaN);
  normalized.cpu_usage = Number(row.cpu_usage ?? row['CPU_Usage (%)'] ?? Number.NaN);
  normalized.battery_level = Number(row.battery_level ?? row['Battery_Level (%)'] ?? Number.NaN);
  normalized.network_latency = Number(row.network_latency ?? row['Network_Latency (ms)'] ?? Number.NaN);
  normalized.packet_loss = Number(row.packet_loss ?? row['Packet_Loss (%)'] ?? Number.NaN);
  normalized.uptime_hours = Number(row.uptime_hours ?? row.Uptime ?? Number.NaN);
  normalized.workload_intensity = Number(row.workload_intensity ?? row.Workload_Intensity ?? Number.NaN);
  normalized.error_count = Number(row.error_count ?? row.Error_Count ?? row.metric_3 ?? Number.NaN);
  normalized.will_fail_24h = Number(row.will_fail_24h ?? Number.NaN);
  normalized.will_fail_predicted = Number(row.will_fail_predicted ?? Number.NaN);

  normalized.hardware_health = computeHardwareHealth(normalized.cpu_usage, normalized.battery_level);
  normalized.software_health = computeSoftwareHealth(
    normalized.network_latency,
    normalized.packet_loss,
    normalized.workload_intensity,
  );
  normalized.network_score = computeNetworkHealth(normalized.network_latency, normalized.packet_loss);
  normalized.overall_health = avgValid([
    normalized.hardware_health,
    normalized.software_health,
    scoreHigherIsBetter(normalized.uptime_hours, 0, 240),
    scoreLowerIsBetter(normalized.error_count, 0, 20),
  ]);
  normalized.failure_risk = getFailureRisk(normalized);

  return normalized;
}

function getAssetDisplayName(assetId) {
  const asset = ASSETS_CONFIG.assets.find((candidate) => candidate.id === assetId);
  return asset?.name ? `${asset.name} (${assetId})` : assetId;
}

function buildFallbackAssets() {
  const assets = [...new Set(logsData.map((row) => row.asset_id).filter(Boolean))]
    .sort()
    .map((assetId) => ({ id: assetId, name: assetId }));
  ASSETS_CONFIG = { assets };
}

async function loadConfigs() {
  try {
    METRICS_CONFIG = await fetchJson(API_ENDPOINTS.metrics);
  } catch {
    METRICS_CONFIG = { metrics: [] };
  }

  try {
    const assetsResponse = await fetchJson(API_ENDPOINTS.assets);
    ASSETS_CONFIG = assetsResponse?.assets ? assetsResponse : { assets: [] };
  } catch {
    ASSETS_CONFIG = { assets: [] };
  }
}

async function updateBackendStatus() {
  try {
    const [health, summary] = await Promise.all([
      fetchJson(API_ENDPOINTS.health),
      fetchJson(API_ENDPOINTS.summary),
    ]);

    setStatusBadge('backendApiStatus', 'Connected', health.status === 'healthy');
    setStatusBadge('backendXgbStatus', health.xgb_runtime_loaded ? 'Live' : 'Not loaded', health.xgb_runtime_loaded);
    setStatusBadge('backendBilstmStatus', health.bilstm_artifact_exists ? 'Artifact found' : 'Missing', health.bilstm_artifact_exists);

    const predictionSource = summary?.failure_risk_stats?.prediction_source || 'unknown';
    const isModelBacked = predictionSource === 'xgboost';
    setStatusBadge('backendPredictionSource', predictionSource, isModelBacked);

    setTextIfExists(
      'backendStatusMeta',
      `Records: ${health.data_records ?? 0} | Features used by XGBoost: ${(health.model_feature_columns || []).join(', ')}`,
    );
  } catch (error) {
    setStatusBadge('backendApiStatus', 'Disconnected', false);
    setStatusBadge('backendXgbStatus', 'Unknown', false);
    setStatusBadge('backendBilstmStatus', 'Unknown', false);
    setStatusBadge('backendPredictionSource', 'Unknown', false);
    setTextIfExists('backendStatusMeta', `Backend health check failed: ${error.message}`);
  }
}

function updateAssetDropdown() {
  if (!logsData.length) return;

  const assetIds = [...new Set(logsData.map((row) => row.asset_id).filter(Boolean))].sort();
  const selector = byId('assetSelector');
  if (selector) {
    selector.innerHTML = '<option value="ALL">All Equipment</option>';
    assetIds.forEach((assetId) => {
      const option = document.createElement('option');
      option.value = assetId;
      option.textContent = getAssetDisplayName(assetId);
      selector.appendChild(option);
    });
    selector.value = assetIds.includes(currentAssetId) ? currentAssetId : 'ALL';
  }

  const detailSelector = byId('detailAssetSelector');
  if (detailSelector) {
    detailSelector.innerHTML = '<option value="">Choose an asset</option>';
    assetIds.forEach((assetId) => {
      const option = document.createElement('option');
      option.value = assetId;
      option.textContent = getAssetDisplayName(assetId);
      detailSelector.appendChild(option);
    });
    if (!currentDetailAssetId || !assetIds.includes(currentDetailAssetId)) {
      currentDetailAssetId = assetIds[0] || '';
    }
    detailSelector.value = currentDetailAssetId;
  }
}

function updateSummaryCards() {
  const container = byId('summaryCardsContainer');
  if (!container) return;

  container.innerHTML = '';
  SUMMARY_METRICS.forEach((metric) => {
    const values = logsData
      .map((row) => Number(row[metric.name]))
      .filter((value) => !Number.isNaN(value));
    if (!values.length) return;

    const avg = values.reduce((sum, value) => sum + value, 0) / values.length;
    const card = document.createElement('div');
    card.className = 'col-md-3 mb-3';
    card.innerHTML = `
      <div class="card h-100">
        <div class="card-body">
          <h6>${metric.label}</h6>
          <div class="display-6">${metric.name === 'failure_risk' ? (avg * 100).toFixed(1) : avg.toFixed(1)}${metric.unit}</div>
        </div>
      </div>`;
    container.appendChild(card);
  });
}

function updateAssetTable() {
  const tbody = byId('assetTableBody');
  if (!tbody) return;

  let filteredData = logsData;
  if (currentAssetId !== 'ALL') {
    filteredData = logsData.filter((row) => row.asset_id === currentAssetId);
  }

  const sortKey = currentLogView === 'HARDWARE'
    ? 'hardware_health'
    : currentLogView === 'SOFTWARE'
      ? 'software_health'
      : currentLogView === 'NETWORK'
        ? 'network_score'
        : null;

  filteredData = [...filteredData].sort((left, right) => {
    if (sortKey) {
      return Number(left[sortKey] || 0) - Number(right[sortKey] || 0);
    }
    return String(right.timestamp || '').localeCompare(String(left.timestamp || ''));
  });

  const recent = filteredData.slice(0, 10);
  if (!recent.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="text-center text-muted">No data available</td></tr>';
    return;
  }

  tbody.innerHTML = recent.map((row, index) => {
    const protocolState = getProtocolState(row);
    const risk = protocolState.risk;
    const riskClass = protocolState.riskClass;
    const status = protocolState.status;
    const action = protocolState.action;
    const actualWillFailBadge = Number(row.will_fail_24h) === 1
      ? '<span class="badge bg-danger">Yes</span>'
      : '<span class="badge bg-success">No</span>';
    const modelWillFailBadge = (Number(row.will_fail_predicted) === 1 || risk >= 0.5)
      ? '<span class="badge bg-danger">Yes</span>'
      : '<span class="badge bg-success">No</span>';

    const detailFields = Object.entries(row)
      .filter(([key]) => !['hardware_health', 'software_health', 'overall_health', 'network_score'].includes(key))
      .map(([key, value]) => `<span class="me-3"><strong>${key}:</strong> ${value ?? 'N/A'}</span>`)
      .join('');

    return `
      <tr class="${riskClass}">
        <td>${row.timestamp || 'N/A'}</td>
        <td><button type="button" class="btn btn-link btn-sm text-start p-0 text-decoration-none" onclick="focusAsset('${row.asset_id}')">${getAssetDisplayName(row.asset_id)}</button></td>
        <td>${Number.isNaN(row.hardware_health) ? 'N/A' : row.hardware_health.toFixed(1)}%</td>
        <td>${Number.isNaN(row.software_health) ? 'N/A' : row.software_health.toFixed(1)}%</td>
        <td>${Number.isNaN(row.overall_health) ? 'N/A' : row.overall_health.toFixed(1)}%</td>
        <td>${(risk * 100).toFixed(1)}%</td>
        <td>${actualWillFailBadge}</td>
        <td>${modelWillFailBadge}</td>
        <td>${status}</td>
        <td>${action}</td>
        <td><button class="btn btn-sm btn-outline-secondary py-0 px-1" onclick="toggleRowDetail('row-detail-${index}', this)">▶</button></td>
      </tr>
      <tr id="row-detail-${index}" class="d-none table-light">
        <td colspan="11" class="small px-3 py-2">${detailFields}</td>
      </tr>`;
  }).join('');
}

function toggleRowDetail(id, button) {
  const detailRow = byId(id);
  if (!detailRow) return;
  const hidden = detailRow.classList.toggle('d-none');
  button.textContent = hidden ? '▶' : '▼';
}

function updateRiskSummary() {
  const container = byId('riskSummaryContainer');
  if (!container) return;
  if (!logsData.length) {
    container.innerHTML = '<div class="text-muted">No data available.</div>';
    return;
  }

  const assetRisks = {};
  logsData.forEach((row) => {
    const { effectiveRisk } = getProtocolState(row);
    if (!assetRisks[row.asset_id] || effectiveRisk > assetRisks[row.asset_id]) {
      assetRisks[row.asset_id] = effectiveRisk;
    }
  });

  const riskValues = Object.values(assetRisks);
  const avgRisk = riskValues.reduce((sum, value) => sum + value, 0) / (riskValues.length || 1);
  const highRiskCount = riskValues.filter((value) => value >= 0.5).length;
  const monitorRiskCount = riskValues.filter((value) => value >= 0.3 && value < 0.5).length;
  const lowRiskCount = riskValues.filter((value) => value < 0.3).length;
  const topAssets = Object.entries(assetRisks)
    .sort((left, right) => right[1] - left[1])
    .slice(0, 3);

  container.innerHTML = `
    <div class="row g-3">
      <div class="col-md-4">
        <div class="border rounded p-3 h-100">
          <div class="d-flex align-items-center justify-content-between mb-2">
            <strong>Average Failure Risk</strong>
            <span class="badge bg-secondary">${(avgRisk * 100).toFixed(1)}%</span>
          </div>
          <div class="progress" style="height: 14px;">
            <div class="progress-bar ${avgRisk >= 0.5 ? 'bg-danger' : avgRisk >= 0.3 ? 'bg-warning' : 'bg-success'}" role="progressbar" style="width: ${(avgRisk * 100).toFixed(1)}%"></div>
          </div>
        </div>
      </div>
      <div class="col-md-4">
        <div class="border rounded p-3 h-100">
          <strong>Risk Distribution</strong>
          <div class="small mt-2">
            <div>High risk: <strong>${highRiskCount}</strong></div>
            <div>Monitor: <strong>${monitorRiskCount}</strong></div>
            <div>Low risk: <strong>${lowRiskCount}</strong></div>
          </div>
        </div>
      </div>
      <div class="col-md-4">
        <div class="border rounded p-3 h-100">
          <strong>Top Assets</strong>
          <ul class="list-unstyled small mb-0">
            ${topAssets.length ? topAssets.map(([assetId, risk]) => `<li><button type="button" class="btn btn-link btn-sm text-start p-0 text-decoration-none" onclick="focusAsset('${assetId}')"><strong>${getAssetDisplayName(assetId)}</strong> ${(risk * 100).toFixed(0)}%</button></li>`).join('') : '<li class="text-muted">No assets found</li>'}
          </ul>
        </div>
      </div>
    </div>`;
}

function updateAssetInspector() {
  const tbody = byId('assetInspectorBody');
  const meta = byId('detailAssetMeta');
  if (!tbody || !meta) return;

  if (!logsData.length) {
    tbody.innerHTML = '<tr><td colspan="2" class="text-center text-muted">No data loaded.</td></tr>';
    meta.textContent = 'Inspector is waiting for data.';
    return;
  }

  const selectedAssetId = currentDetailAssetId || logsData[0]?.asset_id || '';
  const assetRows = logsData
    .filter((row) => row.asset_id === selectedAssetId)
    .sort((left, right) => String(right.timestamp || '').localeCompare(String(left.timestamp || '')));

  if (!assetRows.length) {
    tbody.innerHTML = '<tr><td colspan="2" class="text-center text-muted">No rows found for this asset.</td></tr>';
    meta.textContent = 'Select an asset to inspect every available column from the latest row.';
    return;
  }

  const latest = assetRows[0];
  meta.textContent = `${getAssetDisplayName(selectedAssetId)} · ${assetRows.length} row(s) found · latest timestamp ${latest.timestamp || 'N/A'}`;
  tbody.innerHTML = Object.entries(latest)
    .filter(([key]) => key !== 'asset_id')
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([key, value]) => `
      <tr>
        <td><strong>${key}</strong></td>
        <td>${value === undefined || value === null || value === '' ? 'N/A' : value}</td>
      </tr>`)
    .join('');
}

function updateRiskAlert() {
  const banner = byId('riskAlertBanner');
  const textEl = byId('riskAlertText');
  const iconEl = byId('riskAlertIcon');
  if (!banner || !textEl || !iconEl) return;

  const assetRisks = {};
  logsData.forEach((row) => {
    const { effectiveRisk } = getProtocolState(row);
    if (!assetRisks[row.asset_id] || effectiveRisk > assetRisks[row.asset_id]) {
      assetRisks[row.asset_id] = effectiveRisk;
    }
  });

  const risky = Object.entries(assetRisks)
    .filter(([, risk]) => risk >= 0.5)
    .sort((left, right) => right[1] - left[1])
    .slice(0, 3);

  banner.className = 'alert mb-4 clickable-alert';
  banner.style.cursor = 'pointer';
  if (!risky.length) {
    highestRiskAssetId = 'ALL';
    banner.classList.add('alert-success');
    iconEl.textContent = '✅';
    textEl.textContent = 'No high-risk equipment detected';
    banner.onclick = null;
    return;
  }

  highestRiskAssetId = risky[0][0];
  banner.classList.add('alert-danger');
  iconEl.textContent = '🚨';
  textEl.innerHTML = risky.map(([assetId, risk]) => `<button type="button" class="btn btn-link btn-sm text-decoration-none text-reset p-0" onclick="focusAsset('${assetId}')"><strong>${getAssetDisplayName(assetId)}</strong> (${(risk * 100).toFixed(0)}%)</button>`).join('<br>');
  banner.onclick = focusHighRiskAsset;
}

function updateDashboardDisplay() {
  updateAssetDropdown();
  updateSummaryCards();
  updateAssetTable();
  updateRiskSummary();
  updateAssetInspector();
  updateRiskAlert();
}

function onAssetChanged(event) {
  currentAssetId = event.target.value;
  updateAssetTable();
  updateRiskSummary();
}

function onDetailAssetChanged(event) {
  currentDetailAssetId = event.target.value;
  updateAssetInspector();
}

async function onDatasetChanged(event) {
  currentDataset = event.target.value;
  await loadAllData();
}

function onLogViewChanged(event) {
  currentLogView = event.target.value;
  updateAssetTable();
}

function focusAsset(assetId) {
  if (!assetId || assetId === 'ALL') return;
  currentAssetId = assetId;
  currentDetailAssetId = assetId;

  const selector = byId('assetSelector');
  if (selector) selector.value = assetId;

  const detailSelector = byId('detailAssetSelector');
  if (detailSelector) detailSelector.value = assetId;

  updateAssetTable();
  updateRiskSummary();
  updateAssetInspector();

  const target = byId('detailAssetSelector') || byId('assetSelector');
  if (target) {
    target.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
}

function focusHighRiskAsset() {
  if (highestRiskAssetId === 'ALL') return;
  focusAsset(highestRiskAssetId);
}

async function loadAllData() {
  setTextIfExists('statusMessage', 'Loading model-backed data...');
  try {
    const response = await fetchJson(API_ENDPOINTS.logs);
    logsData = Array.isArray(response.data) ? response.data.map(normalizeRow) : [];
    predictionsData = logsData.map((row) => ({ ...row }));
    if (!ASSETS_CONFIG.assets.length) {
      buildFallbackAssets();
    }
    if (!currentDetailAssetId && logsData.length) {
      currentDetailAssetId = logsData[0].asset_id;
    }
    await updateBackendStatus();
    updateDashboardDisplay();
    setTextIfExists('statusMessage', `Loaded ${logsData.length} records from Flask API`);
  } catch (error) {
    console.error('API data load failed:', error);
    setTextIfExists('statusMessage', `Error loading API data: ${error.message}`);
  }
}

function refreshDashboard() {
  loadAllData();
}

async function initializeDashboard() {
  if (!ensureServedOverHttp()) {
    return;
  }

  await loadConfigs();
  await loadAllData();
  window.setInterval(loadAllData, 30000);
}

document.addEventListener('DOMContentLoaded', () => {
  initializeDashboard();

  const assetSelector = byId('assetSelector');
  if (assetSelector) assetSelector.onchange = onAssetChanged;

  const detailSelector = byId('detailAssetSelector');
  if (detailSelector) detailSelector.onchange = onDetailAssetChanged;

  const logViewSelector = byId('logViewSelector');
  if (logViewSelector) logViewSelector.onchange = onLogViewChanged;

  const refreshButton = document.querySelector('[onclick="refreshDashboard()"]');
  if (refreshButton) refreshButton.onclick = refreshDashboard;
    
    // Debug after init
    setTimeout(() => {
      console.log('Sample data:', logsData.slice(0,2));
      console.log('Data columns:', logsData.length > 0 ? Object.keys(logsData[0]) : 'No data');
    }, 2000);

});
