// Dashboard JavaScript - Asset Failure Prediction Dashboard

const assetAliases = {
    ASSET_01: 'PERIPHERAL_01',
    ASSET_02: 'CHAIR_01',
    ASSET_03: 'MONITOR_01',
    ASSET_04: 'PRINTER_01',
    ASSET_05: 'ROUTER_01',
};

const assetInfo = {
    PERIPHERAL_01: { shortName: 'Peripheral 1', description: 'Mouse / Keyboard', hasSoftware: true },
    CHAIR_01: { shortName: 'Chair 1', description: 'Office Chair', hasSoftware: false },
    MONITOR_01: { shortName: 'Monitor 1', description: 'Display Unit', hasSoftware: true },
    PRINTER_01: { shortName: 'Printer 1', description: 'Printing Device', hasSoftware: true },
    ROUTER_01: { shortName: 'Router 1', description: 'Network Router', hasSoftware: true },
};

const manualMaintenanceNotes = {
    PERIPHERAL_01: {
        issue: '3 keys not working',
        action: 'Repair or replace keyboard',
    },
};

let logsData = [];
let predictionsData = [];
let riskChart = null;
let currentAssetId = 'ALL';
let highestRiskAssetId = 'ALL';
const healthMetricRanges = {};

function byId(id) {
    return document.getElementById(id);
}

function setTextIfExists(id, value) {
    const element = byId(id);
    if (element) {
        element.textContent = value;
    }
}

function cleanCSVValue(value) {
    return String(value ?? '')
        .trim()
        .replace(/^\uFEFF/, '')
        .replace(/^"(.*)"$/, '$1');
}

function ensureServedOverHttp() {
    if (window.location.protocol !== 'file:') {
        return true;
    }

    const container = document.querySelector('.container');
    if (container && !byId('serverWarningBanner')) {
        container.insertAdjacentHTML(
            'afterbegin',
            `
                <div id="serverWarningBanner" class="alert alert-danger mb-3" role="alert">
                    <strong>Open via local server:</strong>
                    Please use <code>http://127.0.0.1:8000/Front%20End/test.html</code> instead of opening the HTML file directly,
                    otherwise the asset dropdown and CSV data will not load properly.
                </div>
            `
        );
    }

    return false;
}

async function loadCSV(url) {
    const response = await fetch(url);
    const text = await response.text();
    const lines = text.split(/\r?\n/).filter((line) => line.trim() !== '');
    if (lines.length === 0) {
        return [];
    }

    const headers = lines[0].split(',').map((header) => cleanCSVValue(header));
    const data = [];

    for (let i = 1; i < lines.length; i++) {
        const values = lines[i].split(',');
        const row = {};
        headers.forEach((header, index) => {
            row[header] = cleanCSVValue(values[index]);
        });
        data.push(row);
    }

    return data;
}

function normalizeAssetId(assetId) {
    return assetAliases[assetId] || assetId;
}

function getAssetDisplayName(assetId) {
    const normalizedId = normalizeAssetId(assetId);
    const info = assetInfo[normalizedId];
    return info ? `${info.shortName} (${normalizedId})` : normalizedId;
}

function hasSoftware(assetId) {
    const normalizedId = normalizeAssetId(assetId);
    return assetInfo[normalizedId]?.hasSoftware !== false;
}

function updateHealthMetricRanges() {
    ['metric_1', 'metric_2', 'metric_3'].forEach((metricName) => {
        const values = [...logsData, ...predictionsData]
            .map((row) => Number(row[metricName]))
            .filter((value) => !Number.isNaN(value));

        if (values.length === 0) {
            healthMetricRanges[metricName] = { min: 0, max: 100 };
            return;
        }

        healthMetricRanges[metricName] = {
            min: Math.min(...values),
            max: Math.max(...values),
        };
    });
}

function clampScore(value) {
    return Math.max(0, Math.min(100, Math.round(value)));
}

function averageScores(values) {
    const validValues = values.filter((value) => value != null && !Number.isNaN(value));
    if (validValues.length === 0) {
        return null;
    }
    return validValues.reduce((sum, value) => sum + value, 0) / validValues.length;
}

function readNumericMetric(row, possibleKeys) {
    for (const key of possibleKeys) {
        const raw = row[key];
        if (raw == null || raw === '') {
            continue;
        }
        const normalized = String(raw).replace(/,/g, '').replace('%', '').trim();
        const value = Number(normalized);
        if (!Number.isNaN(value)) {
            return value;
        }
    }
    return null;
}

function scoreHigherIsBetter(value, min = 0, max = 100) {
    if (value == null) {
        return null;
    }
    return clampScore(((value - min) / (max - min)) * 100);
}

function scoreLowerIsBetter(value, good = 0, bad = 100) {
    if (value == null) {
        return null;
    }
    return clampScore((1 - ((value - good) / (bad - good))) * 100);
}

function scoreIdealRange(value, idealMin, idealMax, tolerance = 25) {
    if (value == null) {
        return null;
    }
    if (value >= idealMin && value <= idealMax) {
        return 100;
    }

    const distance = value < idealMin ? idealMin - value : value - idealMax;
    return clampScore(100 - ((distance / tolerance) * 100));
}

function getHardwareHealth(row) {
    const temperature = readNumericMetric(row, ['temperature', 'Temperature (°C)', 'metric_1']);
    const battery = readNumericMetric(row, ['battery_level', 'Battery_Level (%)']);
    const uptime = readNumericMetric(row, ['uptime_hours', 'Uptime (hrs)']);

    const hardwareScore = averageScores([
        scoreIdealRange(temperature, 25, 45, 30),
        scoreHigherIsBetter(battery, 0, 100),
        scoreLowerIsBetter(uptime, 24, 300),
    ]);
    return hardwareScore == null ? null : clampScore(hardwareScore);
}

function getSoftwareHealth(row) {
    const cpu = readNumericMetric(row, ['cpu_usage', 'CPU_Usage (%)']);
    const memory = readNumericMetric(row, ['memory_usage', 'Memory_Usage (%)', 'metric_2']);
    const latency = readNumericMetric(row, ['network_latency', 'Network_Latency (ms)']);
    const packetLoss = readNumericMetric(row, ['packet_loss', 'Packet_Loss (%)']);
    const errorCount = readNumericMetric(row, ['error_count', 'Error_Count', 'metric_3']);

    const softwareScore = averageScores([
        scoreLowerIsBetter(cpu, 20, 100),
        scoreLowerIsBetter(memory, 25, 100),
        scoreLowerIsBetter(latency, 20, 200),
        scoreLowerIsBetter(packetLoss, 0, 5),
        scoreLowerIsBetter(errorCount, 0, 12),
    ]);
    return softwareScore == null ? null : clampScore(softwareScore);
}

function getOverallHealth(row) {
    const hardwareHealth = getHardwareHealth(row);
    const softwareHealth = getSoftwareHealth(row);
    const willFailSoon = String(row.will_fail_24h) === '1' || String(row.will_fail_24h).toLowerCase() === 'true';

    const overallScore = averageScores([hardwareHealth, softwareHealth]);
    if (overallScore == null) {
        return null;
    }

    const adjustedScore = willFailSoon ? Math.min(overallScore, 45) : overallScore;
    return clampScore(adjustedScore);
}

function toHealthScore(metricName, row) {
    if (metricName === 'metric_1') {
        return getHardwareHealth(row);
    }
    if (metricName === 'metric_2') {
        return getSoftwareHealth(row);
    }
    if (metricName === 'metric_3') {
        return getOverallHealth(row);
    }

    const raw = Number(row[metricName]);
    if (Number.isNaN(raw)) {
        return null;
    }

    const range = healthMetricRanges[metricName];
    if (!range || range.max === range.min) {
        return Math.max(0, Math.min(100, Math.round(100 - raw)));
    }

    const normalized = (raw - range.min) / (range.max - range.min);
    return Math.max(0, Math.min(100, Math.round(100 - (normalized * 100))));
}

function getConditionInsights(row) {
    const temperature = readNumericMetric(row, ['temperature', 'Temperature (°C)', 'metric_1']);
    const battery = readNumericMetric(row, ['battery_level', 'Battery_Level (%)']);
    const cpu = readNumericMetric(row, ['cpu_usage', 'CPU_Usage (%)']);
    const memory = readNumericMetric(row, ['memory_usage', 'Memory_Usage (%)', 'metric_2']);
    const latency = readNumericMetric(row, ['network_latency', 'Network_Latency (ms)']);
    const packetLoss = readNumericMetric(row, ['packet_loss', 'Packet_Loss (%)']);
    const errorCount = readNumericMetric(row, ['error_count', 'Error_Count', 'metric_3']);
    const willFailSoon = String(row.will_fail_24h) === '1' || String(row.will_fail_24h).toLowerCase() === 'true';

    const issues = [];
    const actions = [];

    if (willFailSoon) {
        issues.push('Failure alert is active for this asset.');
        actions.push('Prioritize inspection within the next maintenance cycle.');
    }
    if (battery != null && battery < 25) {
        issues.push('Battery level is low.');
        actions.push('Charge or replace the power source and recheck power stability.');
    }
    if (temperature != null && temperature > 50) {
        issues.push('Temperature is above the normal operating range.');
        actions.push('Inspect cooling or ventilation and reduce thermal load.');
    }
    if ((cpu != null && cpu > 85) || (memory != null && memory > 85)) {
        issues.push('Resource utilization is consistently high.');
        actions.push('Review workload spikes and restart or rebalance stressed services.');
    }
    if ((latency != null && latency > 120) || (packetLoss != null && packetLoss > 1)) {
        issues.push('Network quality is degraded.');
        actions.push('Check cabling, connectivity, and network routing for instability.');
    }
    if (errorCount != null && errorCount >= 7) {
        issues.push('Error count is elevated.');
        actions.push('Review system logs and run diagnostics to isolate recurring faults.');
    }

    if (issues.length === 0) {
        return {
            issue: 'No major anomalies detected in the latest telemetry.',
            action: 'Continue routine monitoring and scheduled preventive maintenance.',
        };
    }

    return {
        issue: [...new Set(issues)].slice(0, 2).join(' • '),
        action: [...new Set(actions)].slice(0, 2).join(' • '),
    };
}

function getFailureRisk(row) {
    const rawRisk = row.failure_risk;
    const directRisk = rawRisk == null || rawRisk === '' ? Number.NaN : Number(rawRisk);
    if (!Number.isNaN(directRisk)) {
        return Math.max(0, Math.min(1, directRisk));
    }

    const overallHealth = getOverallHealth(row);
    const willFailSoon = String(row.will_fail_24h) === '1' || String(row.will_fail_24h).toLowerCase() === 'true';
    if (overallHealth == null) {
        return willFailSoon ? 0.75 : 0;
    }

    const derivedRisk = 1 - (overallHealth / 100);
    return willFailSoon ? Math.max(derivedRisk, 0.75) : derivedRisk;
}

function getYesNoBadge(value) {
    const isYes = String(value) === '1' || String(value).toLowerCase() === 'true';
    return `<span class="${isYes ? 'badge-fail' : 'badge-safe'}">${isYes ? 'Yes' : 'No'}</span>`;
}

function getStatusMeta(row) {
    const risk = getFailureRisk(row);
    const willFailSoon = String(row.will_fail_24h) === '1' || String(row.will_fail_24h).toLowerCase() === 'true';

    if (willFailSoon || risk >= 0.8) {
        return { label: 'Critical', className: 'badge-fail' };
    }
    if (risk >= 0.4) {
        return { label: 'Needs Attention', className: 'badge-warning-state' };
    }
    return { label: 'Healthy', className: 'badge-safe' };
}

function getStatusBadge(row) {
    const status = getStatusMeta(row);
    return `<span class="${status.className}">${status.label}</span>`;
}

function formatMetricValue(col, row) {
    if (col === 'will_fail_24h') {
        return row[col] || '';
    }

    if (['metric_1', 'metric_2', 'metric_3'].includes(col)) {
        const healthScore = toHealthScore(col, row);
        return healthScore == null ? 'N/A' : `${healthScore}/100`;
    }

    const raw = row[col];
    if (raw === '' || raw == null) {
        return '';
    }

    const num = Number(raw);
    if (!Number.isNaN(num)) {
        return col === 'failure_risk' ? `${(getFailureRisk(row) * 100).toFixed(1)}%` : num.toFixed(3);
    }

    return raw;
}

function getRiskBar(risk) {
    const percent = Math.max(0, Math.min(100, Number(risk || 0) * 100));
    return `
        <div>${percent.toFixed(1)}%</div>
        <div class="risk-bar mt-1">
            <div class="risk-fill" style="width: ${percent}%"></div>
        </div>
    `;
}

function populateTable(tableBodyId, data, columns, searchTerm = '') {
    const tbody = byId(tableBodyId);
    if (!tbody) {
        return;
    }

    tbody.innerHTML = '';
    const search = searchTerm.toLowerCase();
    const filtered = data.filter((row) => {
        if (!search) return true;
        return Object.values(row).some((value) => String(value).toLowerCase().includes(search));
    });

    if (filtered.length === 0) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = columns.length;
        td.className = 'text-center text-muted';
        td.textContent = 'No records available for the selected asset.';
        tr.appendChild(td);
        tbody.appendChild(tr);
    }

    filtered.forEach((row) => {
        const tr = document.createElement('tr');

        columns.forEach((col) => {
            const td = document.createElement('td');

            if (col === 'will_fail_24h') {
                td.innerHTML = getYesNoBadge(row[col]);
            } else if (col === 'status') {
                td.innerHTML = getStatusBadge(row);
            } else if (col === 'recommended_action') {
                td.textContent = getConditionInsights(row).action;
            } else if (col === 'failure_risk') {
                td.innerHTML = getRiskBar(row[col]);
            } else if (col === 'asset_id') {
                td.textContent = getAssetDisplayName(row[col]);
            } else {
                td.textContent = formatMetricValue(col, row);
            }

            tr.appendChild(td);
        });

        tbody.appendChild(tr);
    });

    if (tableBodyId === 'logsBody') {
        setTextIfExists('logsCount', `${filtered.length} rows`);
    }
    if (tableBodyId === 'predictionsBody') {
        setTextIfExists('predictionsCount', `${filtered.length} rows`);
    }
}

function renderAssetQuickList(assetIds) {
    const container = byId('assetQuickList');
    if (!container) {
        return;
    }

    container.innerHTML = '';
    const maxQuickItems = 12;
    const quickAssetIds = assetIds.length > maxQuickItems ? assetIds.slice(0, maxQuickItems) : assetIds;

    ['ALL', ...quickAssetIds].forEach((assetId) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'btn btn-outline-primary btn-sm asset-chip';
        button.dataset.assetId = assetId;
        button.textContent = assetId === 'ALL' ? 'All Assets' : getAssetDisplayName(assetId);
        button.addEventListener('click', () => {
            const selector = byId('assetSelector');
            if (selector) {
                selector.value = assetId;
            }
            currentAssetId = assetId;
            updateView(assetId);
        });
        container.appendChild(button);
    });

    if (assetIds.length > maxQuickItems) {
        const note = document.createElement('span');
        note.className = 'text-muted small ms-2';
        note.textContent = `Showing first ${maxQuickItems} devices here. Use the selector for all ${assetIds.length} assets.`;
        container.appendChild(note);
    }
}

function setActiveAssetChip(assetId) {
    document.querySelectorAll('#assetQuickList .asset-chip').forEach((button) => {
        button.classList.toggle('active', button.dataset.assetId === assetId);
    });
}

function populateAssetSelector(assetIds) {
    const selector = byId('assetSelector');
    if (!selector) {
        return;
    }

    const sortedAssetIds = [...new Set(assetIds.filter(Boolean))].sort();
    selector.innerHTML = '';

    const allOption = document.createElement('option');
    allOption.value = 'ALL';
    allOption.textContent = 'All Assets';
    selector.appendChild(allOption);

    sortedAssetIds.forEach((assetId) => {
        const option = document.createElement('option');
        option.value = assetId;
        option.textContent = getAssetDisplayName(assetId);
        selector.appendChild(option);
    });

    selector.disabled = sortedAssetIds.length === 0;
    selector.value = sortedAssetIds.includes(currentAssetId) || currentAssetId === 'ALL'
        ? currentAssetId
        : 'ALL';

    const handleSelectChange = () => {
        currentAssetId = selector.value || 'ALL';
        updateView(currentAssetId);
    };

    selector.onchange = handleSelectChange;
    selector.oninput = handleSelectChange;
    renderAssetQuickList(sortedAssetIds);
}

function updateAssetInfo(assetId) {
    if (!assetId || assetId === 'ALL') {
        setTextIfExists('assetInfoText', 'All monitored assets — full system overview');
        return;
    }

    const normalizedId = normalizeAssetId(assetId);
    const info = assetInfo[normalizedId];
    const label = info
        ? `${info.shortName} — ${info.description} • Software ${info.hasSoftware ? 'enabled' : 'not applicable'}`
        : normalizedId;
    setTextIfExists('assetInfoText', label);
}

function getDefaultAction(statusLabel) {
    if (statusLabel === 'Critical') {
        return 'Inspect immediately and prepare corrective maintenance.';
    }
    if (statusLabel === 'Needs Attention') {
        return 'Schedule preventive maintenance and monitor the asset closely.';
    }
    if (statusLabel === 'Monitoring Overview') {
        return 'Choose a specific asset to view its latest recommended action.';
    }
    return 'Continue routine monitoring.';
}

function getDefaultIssue(statusLabel, assetId) {
    if (!assetId || assetId === 'ALL') {
        return 'Select an asset to inspect the latest maintenance note.';
    }
    if (statusLabel === 'Critical') {
        return 'Recent readings suggest the asset may fail soon.';
    }
    if (statusLabel === 'Needs Attention') {
        return 'Minor degradation detected during monitoring.';
    }
    return 'No active issue logged for this asset.';
}

function formatTelemetryValue(value, unit = '') {
    if (value == null || Number.isNaN(value)) {
        return 'N/A';
    }
    return unit ? `${value.toFixed(1)}${unit}` : value.toFixed(1);
}

function inferMetricUnit(metricName) {
    const name = String(metricName || '').toLowerCase();
    if (name.includes('temp')) return ' C';
    if (name.includes('battery')) return '%';
    if (name.includes('cpu')) return '%';
    if (name.includes('memory') || name.includes('mem_')) return '%';
    if (name.includes('latency')) return ' ms';
    if (name.includes('packet') && name.includes('loss')) return '%';
    if (name.includes('uptime')) return ' hrs';
    if (name.endsWith('_pct') || name.includes('percent')) return '%';
    return '';
}

function formatMetricLabel(metricName) {
    return String(metricName || '')
        .replace(/_/g, ' ')
        .replace(/\b\w/g, (char) => char.toUpperCase());
}

function detectTelemetryFields(rows) {
    if (!rows.length) {
        return [];
    }

    const excluded = new Set([
        'timestamp',
        'asset_id',
        'will_fail_24h',
        'failure_risk',
        'failure_type_label',
        'status',
        'recommended_action',
    ]);

    const preferredOrder = [
        'temperature', 'temp_c', 'metric_1',
        'battery_level', 'battery_pct',
        'cpu_usage', 'cpu_percent',
        'memory_usage', 'mem_usage', 'metric_2',
        'network_latency', 'latency_ms',
        'packet_loss', 'packet_loss_pct',
        'error_count', 'metric_3',
        'uptime_hours', 'uptime',
        'workload_intensity',
    ];

    const columns = Object.keys(rows[0]);
    const numericColumns = columns.filter((column) => {
        if (excluded.has(column)) {
            return false;
        }
        return rows.some((row) => readNumericMetric(row, [column]) != null);
    });

    const prioritized = [];
    preferredOrder.forEach((name) => {
        if (numericColumns.includes(name) && !prioritized.includes(name)) {
            prioritized.push(name);
        }
    });

    numericColumns.forEach((name) => {
        if (!prioritized.includes(name)) {
            prioritized.push(name);
        }
    });

    return prioritized.slice(0, 8);
}

function latestRowsByAsset(rows) {
    const map = new Map();
    rows.forEach((row) => {
        const key = normalizeAssetId(row.asset_id);
        if (!key) {
            return;
        }
        const current = map.get(key);
        if (!current || String(row.timestamp || '') > String(current.timestamp || '')) {
            map.set(key, row);
        }
    });
    return Array.from(map.values());
}

function averageMetric(rows, keys) {
    const values = rows
        .map((row) => readNumericMetric(row, keys))
        .filter((value) => value != null && !Number.isNaN(value));
    if (values.length === 0) {
        return null;
    }
    return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function updateTelemetrySnapshot(assetId, filteredLogs = [], filteredPredictions = []) {
    const showAll = !assetId || assetId === 'ALL';
    const preferredRows = filteredPredictions.length ? filteredPredictions : filteredLogs;
    const fallbackRows = filteredLogs.length ? filteredLogs : filteredPredictions;

    const detectedFields = detectTelemetryFields(preferredRows.length ? preferredRows : fallbackRows);
    const metricValues = {};
    let timestamp = 'N/A';

    const applyMetricValues = (rows, aggregate = false) => {
        detectedFields.forEach((field) => {
            metricValues[field] = aggregate
                ? averageMetric(rows, [field])
                : readNumericMetric(rows[rows.length - 1] || {}, [field]);
        });
    };

    if (showAll) {
        const latestPerAsset = latestRowsByAsset(preferredRows);
        const sourceRows = latestPerAsset.length ? latestPerAsset : fallbackRows;
        applyMetricValues(sourceRows, true);
        timestamp = sourceRows.length ? `Average across ${sourceRows.length} row(s)` : 'N/A';
    } else {
        const latestRow = preferredRows[preferredRows.length - 1];
        if (latestRow) {
            applyMetricValues([latestRow], false);
            timestamp = latestRow.timestamp || 'N/A';
        }
    }

    for (let i = 0; i < 8; i += 1) {
        const field = detectedFields[i];
        const labelId = `telemetryLabel${i + 1}`;
        const valueId = `telemetryValue${i + 1}`;
        if (!field) {
            setTextIfExists(labelId, `Metric ${i + 1}`);
            setTextIfExists(valueId, 'N/A');
            continue;
        }

        const unit = inferMetricUnit(field);
        const value = metricValues[field];
        setTextIfExists(labelId, formatMetricLabel(field));
        setTextIfExists(valueId, formatTelemetryValue(value, unit));
    }

    setTextIfExists('telemetryTimestamp', timestamp);
}

function updateMaintenanceSummary(assetId, filteredLogs = [], filteredPredictions = []) {
    const normalizedId = normalizeAssetId(assetId || 'ALL');
    const manualNote = manualMaintenanceNotes[normalizedId] || {};
    const latestRow = filteredPredictions[filteredPredictions.length - 1] || filteredLogs[filteredLogs.length - 1];
    const overallHealth = latestRow ? getOverallHealth(latestRow) : null;
    const dynamicDisplayName = normalizedId === 'ALL' ? 'All Assets' : getAssetDisplayName(normalizedId);
    const dynamicHealth = overallHealth == null ? 'N/A' : `${overallHealth}/100`;
    const dynamicStatus = latestRow
        ? getStatusMeta(latestRow).label
        : (normalizedId === 'ALL' ? 'Monitoring Overview' : 'Healthy');
    const dynamicInsights = latestRow
        ? getConditionInsights(latestRow)
        : {
            issue: getDefaultIssue(dynamicStatus, normalizedId),
            action: getDefaultAction(dynamicStatus),
        };

    setTextIfExists('summaryAssetName', dynamicDisplayName);
    setTextIfExists('summaryHealth', dynamicHealth);
    setTextIfExists('summaryStatus', dynamicStatus);
    setTextIfExists('summaryIssue', manualNote.issue || dynamicInsights.issue);
    setTextIfExists('summaryAction', manualNote.action || dynamicInsights.action);
}

function updateStatistics(filteredPredictions = predictionsData, selectedAssetId = '') {
    const totalAssets = new Set(predictionsData.map((row) => normalizeAssetId(row.asset_id))).size;
    setTextIfExists('totalAssets', totalAssets);

    const riskyAssets = new Set(
        predictionsData
            .filter((row) => getFailureRisk(row) >= 0.8 || String(row.will_fail_24h) === '1')
            .map((row) => normalizeAssetId(row.asset_id))
    );
    setTextIfExists('highRiskCount', riskyAssets.size);
    setTextIfExists('highRiskPercent', `${riskyAssets.size}/${totalAssets || 0} assets flagged`);

    const avgRisk = predictionsData.length
        ? (
            predictionsData.reduce((sum, row) => sum + getFailureRisk(row), 0) /
            predictionsData.length * 100
        ).toFixed(1)
        : '0.0';
    setTextIfExists('avgRisk', `${avgRisk}%`);
    setTextIfExists('selectedAssetName', selectedAssetId ? getAssetDisplayName(selectedAssetId) : '—');
    setTextIfExists('recordCount', `${filteredPredictions.length} records`);
}

function focusHighRiskAsset() {
    const targetAssetId = highestRiskAssetId || 'ALL';
    const selector = byId('assetSelector');
    if (selector) {
        selector.value = targetAssetId;
    }

    currentAssetId = targetAssetId;
    updateView(targetAssetId);

    const logsCollapse = byId('logsCollapse');
    if (logsCollapse && window.bootstrap?.Collapse) {
        window.bootstrap.Collapse.getOrCreateInstance(logsCollapse, { toggle: false }).show();
    }

    setTimeout(() => {
        const logsTable = byId('logsTable');
        if (logsTable) {
            logsTable.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
    }, 180);
}

function updateRiskAlert() {
    const banner = byId('riskAlertBanner');
    const text = byId('riskAlertText');
    if (!banner || !text) {
        return;
    }

    const assetSummary = new Map();
    predictionsData.forEach((row) => {
        const risk = getFailureRisk(row);
        const flagged = String(row.will_fail_24h) === '1' || risk >= 0.8;
        if (!flagged) {
            return;
        }

        const normalizedId = normalizeAssetId(row.asset_id);
        const current = assetSummary.get(normalizedId);
        if (!current || risk > current.risk) {
            assetSummary.set(normalizedId, { risk, timestamp: row.timestamp });
        }
    });

    const riskyAssets = Array.from(assetSummary.entries()).sort((a, b) => b[1].risk - a[1].risk);
    banner.classList.remove('d-none', 'alert-warning', 'alert-danger', 'alert-success');

    if (riskyAssets.length === 0) {
        highestRiskAssetId = 'ALL';
        banner.classList.add('alert-success');
        text.textContent = 'No high-risk assets detected within the loaded 24-hour prediction window.';
        banner.onclick = null;
        return;
    }

    highestRiskAssetId = riskyAssets[0][0];
    banner.classList.add('alert-danger');
    text.textContent = riskyAssets.slice(0, 3)
        .map(([assetId, info]) => `${getAssetDisplayName(assetId)} (${(info.risk * 100).toFixed(0)}%)`)
        .join(' • ');
    banner.onclick = focusHighRiskAsset;
}

function updateChart(filteredPredictions) {
    const chartCanvas = byId('riskChart');
    if (!chartCanvas) {
        return;
    }

    const chartRows = filteredPredictions.slice(0, 20);
    const labels = chartRows.map((row) => row.timestamp);
    const riskData = chartRows.map((row) => getFailureRisk(row) * 100);

    if (riskChart) {
        riskChart.data.labels = labels;
        riskChart.data.datasets[0].data = riskData;
        riskChart.update();
        return;
    }

    riskChart = new Chart(chartCanvas.getContext('2d'), {
        type: 'line',
        data: {
            labels,
            datasets: [{
                label: 'Failure Risk (%)',
                data: riskData,
                borderColor: '#00d4ff',
                backgroundColor: 'rgba(0, 212, 255, 0.10)',
                borderWidth: 2,
                fill: true,
                tension: 0.25,
                pointRadius: 3,
                pointBackgroundColor: '#00d4ff',
                pointBorderColor: '#fff',
                pointBorderWidth: 1.5,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: true,
                    position: 'top',
                },
                tooltip: {
                    callbacks: {
                        label(context) {
                            return `Failure Risk: ${context.parsed.y.toFixed(1)}%`;
                        },
                    },
                },
            },
            scales: {
                y: {
                    beginAtZero: true,
                    max: 100,
                    ticks: {
                        stepSize: 20,
                        callback(value) {
                            return `${value}%`;
                        },
                    },
                },
            },
        },
    });
}

function updateView(assetId = 'ALL') {
    const normalizedAssetId = normalizeAssetId(assetId);
    const showAll = !normalizedAssetId || normalizedAssetId === 'ALL';
    const filteredLogs = showAll ? logsData : logsData.filter((row) => normalizeAssetId(row.asset_id) === normalizedAssetId);
    const filteredPredictions = showAll ? predictionsData : predictionsData.filter((row) => normalizeAssetId(row.asset_id) === normalizedAssetId);

    populateTable('logsBody', filteredLogs, ['timestamp', 'asset_id', 'metric_1', 'metric_2', 'metric_3', 'will_fail_24h', 'status', 'recommended_action']);
    populateTable('predictionsBody', filteredPredictions, ['timestamp', 'asset_id', 'metric_1', 'metric_2', 'metric_3', 'will_fail_24h', 'status', 'recommended_action', 'failure_risk']);
    updateStatistics(filteredPredictions, normalizedAssetId);
    updateChart(filteredPredictions);
    updateAssetInfo(normalizedAssetId);
    updateMaintenanceSummary(normalizedAssetId, filteredLogs, filteredPredictions);
    updateTelemetrySnapshot(normalizedAssetId, filteredLogs, filteredPredictions);
    setActiveAssetChip(normalizedAssetId);
}

async function init() {
    if (!ensureServedOverHttp()) {
        return;
    }

    try {
        const kaggleDataUrl = `./IoT_Failure_Prediction_Mapped.csv?t=${Date.now()}`;
        logsData = await loadCSV(kaggleDataUrl);
        predictionsData = logsData.map((row) => ({ ...row }));
        updateHealthMetricRanges();
        predictionsData = predictionsData.map((row) => ({
            ...row,
            failure_risk: getFailureRisk(row),
        }));

        const assetIds = Array.from(
            new Set([
                ...logsData.map((row) => normalizeAssetId(row.asset_id)),
                ...predictionsData.map((row) => normalizeAssetId(row.asset_id)),
            ].filter(Boolean))
        );
        populateAssetSelector(assetIds);
        updateRiskAlert();

        const logsSearch = byId('logsSearch');
        if (logsSearch) {
            logsSearch.addEventListener('input', (event) => {
                populateTable('logsBody', logsData, ['timestamp', 'asset_id', 'metric_1', 'metric_2', 'metric_3', 'will_fail_24h', 'status', 'recommended_action'], event.target.value);
            });
        }

        const predictionsSearch = byId('predictionsSearch');
        if (predictionsSearch) {
            predictionsSearch.addEventListener('input', (event) => {
                populateTable('predictionsBody', predictionsData, ['timestamp', 'asset_id', 'metric_1', 'metric_2', 'metric_3', 'will_fail_24h', 'status', 'recommended_action', 'failure_risk'], event.target.value);
            });
        }

        currentAssetId = 'ALL';
        updateView(currentAssetId);
    } catch (error) {
        console.error('Error loading data:', error);
        const container = document.querySelector('.container');
        if (container) {
            container.innerHTML += `
                <div class="alert alert-warning mt-3">
                    <strong>Data Loading Error:</strong> Make sure the Kaggle compatibility file exists at ../data/IoT_Failure_Prediction_Mapped.csv.
                </div>
            `;
        }
    }
}

document.addEventListener('DOMContentLoaded', init);