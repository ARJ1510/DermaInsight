/**
 * DermaInsight — Chart.js Reusable Helpers
 * Provides factory functions for progress, risk distribution, and reports-over-time charts.
 * All charts use the DermaInsight design tokens for consistent styling.
 */

/* ── Design Tokens ── */
const CHART_COLORS = {
    accent: '#00b894',
    accentDark: '#0088cc',
    low: '#10b981',
    moderate: '#f59e0b',
    high: '#ef4444',
    critical: '#dc2626',
    grid: 'rgba(122, 141, 158, 0.15)',
    text: '#7a8d9e',
    textDark: '#3a4f63',
};

const RISK_LABELS_MAP = { 1: 'Low', 2: 'Moderate', 3: 'High', 4: 'Critical' };

/**
 * Create a line chart showing patient progress over time.
 * @param {string} canvasId - Canvas element ID
 * @param {Array} progressData - [{date, confidence, risk_numeric, prediction}, ...]
 */
function createProgressChart(canvasId, progressData) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !progressData || progressData.length === 0) return null;

    // Check if Chart is available
    if (typeof Chart === 'undefined') return null;

    const labels = progressData.map(d => {
        const dt = new Date(d.date);
        return dt.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    });
    const confidenceData = progressData.map(d => d.confidence);
    const riskData = progressData.map(d => d.risk_numeric);

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const gridColor = isDark ? 'rgba(255,255,255,0.08)' : CHART_COLORS.grid;
    const textColor = isDark ? '#a0b1c4' : CHART_COLORS.text;

    return new Chart(canvas, {
        type: 'line',
        data: {
            labels,
            datasets: [
                {
                    label: 'Confidence (%)',
                    data: confidenceData,
                    borderColor: CHART_COLORS.accent,
                    backgroundColor: 'rgba(0, 184, 148, 0.1)',
                    borderWidth: 2.5,
                    tension: 0.4,
                    fill: true,
                    pointRadius: 4,
                    pointHoverRadius: 6,
                    pointBackgroundColor: CHART_COLORS.accent,
                    yAxisID: 'y',
                },
                {
                    label: 'Risk Level',
                    data: riskData,
                    borderColor: CHART_COLORS.high,
                    backgroundColor: 'rgba(239, 68, 68, 0.08)',
                    borderWidth: 2,
                    borderDash: [6, 3],
                    tension: 0.4,
                    fill: false,
                    pointRadius: 4,
                    pointHoverRadius: 6,
                    pointBackgroundColor: riskData.map(v => {
                        if (v >= 4) return CHART_COLORS.critical;
                        if (v >= 3) return CHART_COLORS.high;
                        if (v >= 2) return CHART_COLORS.moderate;
                        return CHART_COLORS.low;
                    }),
                    yAxisID: 'y1',
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: {
                    labels: { color: textColor, font: { family: 'Inter', size: 12 }, usePointStyle: true, pointStyle: 'circle' },
                },
                tooltip: {
                    backgroundColor: isDark ? '#1a2634' : '#fff',
                    titleColor: isDark ? '#e8edf2' : '#0f1923',
                    bodyColor: isDark ? '#a0b1c4' : '#3a4f63',
                    borderColor: isDark ? '#243347' : '#e2e8f0',
                    borderWidth: 1,
                    padding: 12,
                    cornerRadius: 10,
                    callbacks: {
                        afterBody(items) {
                            const idx = items[0]?.dataIndex;
                            if (idx !== undefined && progressData[idx]) {
                                return `Prediction: ${progressData[idx].prediction}`;
                            }
                        },
                    },
                },
            },
            scales: {
                x: { grid: { color: gridColor }, ticks: { color: textColor, font: { family: 'Inter', size: 11 } } },
                y: {
                    position: 'left',
                    min: 0, max: 100,
                    grid: { color: gridColor },
                    ticks: { color: textColor, font: { family: 'Inter', size: 11 }, callback: v => v + '%' },
                    title: { display: true, text: 'Confidence', color: textColor, font: { family: 'Inter', size: 12 } },
                },
                y1: {
                    position: 'right',
                    min: 0.5, max: 4.5,
                    grid: { drawOnChartArea: false },
                    ticks: {
                        color: textColor,
                        font: { family: 'Inter', size: 11 },
                        stepSize: 1,
                        callback: v => RISK_LABELS_MAP[v] || '',
                    },
                    title: { display: true, text: 'Risk Level', color: textColor, font: { family: 'Inter', size: 12 } },
                },
            },
        },
    });
}


/**
 * Create a doughnut chart showing risk distribution.
 * @param {string} canvasId
 * @param {Object} riskDistribution - {low: n, moderate: n, high: n, critical: n}
 */
function createRiskDistributionChart(canvasId, riskDistribution) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !riskDistribution) return null;
    if (typeof Chart === 'undefined') return null;

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const textColor = isDark ? '#a0b1c4' : CHART_COLORS.text;

    return new Chart(canvas, {
        type: 'doughnut',
        data: {
            labels: ['Low', 'Moderate', 'High', 'Critical'],
            datasets: [{
                data: [
                    riskDistribution.low || 0,
                    riskDistribution.moderate || 0,
                    riskDistribution.high || 0,
                    riskDistribution.critical || 0,
                ],
                backgroundColor: [CHART_COLORS.low, CHART_COLORS.moderate, CHART_COLORS.high, CHART_COLORS.critical],
                borderWidth: 2,
                borderColor: isDark ? '#1a2634' : '#ffffff',
                hoverOffset: 8,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '65%',
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: textColor, font: { family: 'Inter', size: 12 }, usePointStyle: true, pointStyle: 'circle', padding: 16 },
                },
                tooltip: {
                    backgroundColor: isDark ? '#1a2634' : '#fff',
                    titleColor: isDark ? '#e8edf2' : '#0f1923',
                    bodyColor: isDark ? '#a0b1c4' : '#3a4f63',
                    borderColor: isDark ? '#243347' : '#e2e8f0',
                    borderWidth: 1,
                    padding: 12,
                    cornerRadius: 10,
                },
            },
        },
    });
}


/**
 * Create a bar chart showing reports over time.
 * @param {string} canvasId
 * @param {Array} reportsByDay - [{date: 'YYYY-MM-DD', count: n}, ...]
 */
function createReportsOverTimeChart(canvasId, reportsByDay) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !reportsByDay || reportsByDay.length === 0) return null;
    if (typeof Chart === 'undefined') return null;

    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    const gridColor = isDark ? 'rgba(255,255,255,0.08)' : CHART_COLORS.grid;
    const textColor = isDark ? '#a0b1c4' : CHART_COLORS.text;

    const labels = reportsByDay.map(d => {
        const dt = new Date(d.date);
        return dt.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    });
    const data = reportsByDay.map(d => d.count);

    return new Chart(canvas, {
        type: 'bar',
        data: {
            labels,
            datasets: [{
                label: 'Reports',
                data,
                backgroundColor: `rgba(0, 184, 148, 0.6)`,
                borderColor: CHART_COLORS.accent,
                borderWidth: 1,
                borderRadius: 6,
                hoverBackgroundColor: CHART_COLORS.accent,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: isDark ? '#1a2634' : '#fff',
                    titleColor: isDark ? '#e8edf2' : '#0f1923',
                    bodyColor: isDark ? '#a0b1c4' : '#3a4f63',
                    borderColor: isDark ? '#243347' : '#e2e8f0',
                    borderWidth: 1,
                    padding: 12,
                    cornerRadius: 10,
                },
            },
            scales: {
                x: { grid: { display: false }, ticks: { color: textColor, font: { family: 'Inter', size: 11 } } },
                y: {
                    beginAtZero: true,
                    grid: { color: gridColor },
                    ticks: { color: textColor, font: { family: 'Inter', size: 11 }, stepSize: 1 },
                },
            },
        },
    });
}
