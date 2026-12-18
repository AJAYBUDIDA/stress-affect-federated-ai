/**
 * AI-Based Real-Time Stress & Affect Detection Dashboard Frontend Logic
 * Real-Time WESAD Simulation, Dynamic Sensors, Chart.js Visualizations & XAI Integration
 */

document.addEventListener("DOMContentLoaded", function () {
    // Simulation state variables
    let allWindowsMeta = [];
    let replayQueue = [];
    let queuePosition = 0;
    let currentWindowIndex = 0;
    let totalWindows = 0; // Initialized dynamically after fetching /api/simulation/windows
    let isReplaying = false;
    let replayTimer = null;
    const REPLAY_INTERVAL_MS = 2500; // 2.5 seconds per window

    // Live replay evaluation history keyed by window_index
    const evaluatedWindows = new Map();

    // Chart instances
    let confidenceChart = null;
    let shapChart = null;

    // DOM Elements
    const simReplayMode = document.getElementById("sim-replay-mode");
    const btnToggleSim = document.getElementById("btn-toggle-sim");
    const btnNextStep = document.getElementById("btn-next-step");
    const btnResetSim = document.getElementById("btn-reset-sim");
    const simStatusLabel = document.getElementById("sim-status-label");

    const simSubjectId = document.getElementById("sim-subject-id");
    const simWindowId = document.getElementById("sim-window-id");
    const simTrueLabel = document.getElementById("sim-true-label");
    const simPredLabel = document.getElementById("sim-pred-label");
    const simConfidenceVal = document.getElementById("sim-confidence-val");
    const heroBadge = document.getElementById("hero-badge");
    const simTimestamp = document.getElementById("sim-timestamp");

    // Sensor DOM Elements
    const snsWTemp = document.getElementById("sns-w-temp");
    const snsWTempRange = document.getElementById("sns-w-temp-range");
    const snsWHr = document.getElementById("sns-w-hr");
    const snsWHrRange = document.getElementById("sns-w-hr-range");
    const snsWEda = document.getElementById("sns-w-eda");
    const snsCEcg = document.getElementById("sns-c-ecg");
    const snsCEcgStd = document.getElementById("sns-c-ecg-std");
    const snsCEda = document.getElementById("sns-c-eda");
    const snsCResp = document.getElementById("sns-c-resp");
    const snsAccMag = document.getElementById("sns-acc-mag");

    // XAI DOM Elements
    const xaiWindowLabel = document.getElementById("xai-window-label");
    const xaiSampleTrue = document.getElementById("xai-sample-true");
    const xaiSamplePred = document.getElementById("xai-sample-pred");
    const xaiSampleConf = document.getElementById("xai-sample-conf");
    const xaiTheoryOverview = document.getElementById("xai-theory-overview");
    const xaiTheoryReasoning = document.getElementById("xai-theory-reasoning");
    const xaiMismatchBox = document.getElementById("xai-mismatch-box");
    const xaiSummaryText = document.getElementById("xai-summary-text");
    const xaiPosHeading = document.getElementById("xai-pos-heading");
    const xaiNegHeading = document.getElementById("xai-neg-heading");
    const xaiPosList = document.getElementById("xai-pos-list");
    const xaiNegList = document.getElementById("xai-neg-list");

    // Performance Summary & Live Table DOM Elements
    const perfLiveCount = document.getElementById("perf-live-count");
    const perfLastVerdict = document.getElementById("perf-last-window-verdict");
    const perfAccuracy = document.getElementById("perf-accuracy");
    const perfPrecision = document.getElementById("perf-precision");
    const perfRecall = document.getElementById("perf-recall");
    const perfF1 = document.getElementById("perf-f1");
    const perfAccuracySub = document.getElementById("perf-accuracy-sub");
    const perfPrecisionSub = document.getElementById("perf-precision-sub");
    const perfRecallSub = document.getElementById("perf-recall-sub");
    const perfF1Sub = document.getElementById("perf-f1-sub");

    const tblLiveCentAcc = document.getElementById("tbl-live-cent-acc");
    const tblLiveFlAcc = document.getElementById("tbl-live-fl-acc");
    const tblLiveCentPrec = document.getElementById("tbl-live-cent-prec");
    const tblLiveFlPrec = document.getElementById("tbl-live-fl-prec");
    const tblLiveCentRec = document.getElementById("tbl-live-cent-rec");
    const tblLiveFlRec = document.getElementById("tbl-live-fl-rec");
    const tblLiveCentF1m = document.getElementById("tbl-live-cent-f1m");
    const tblLiveFlF1m = document.getElementById("tbl-live-fl-f1m");
    const tblLiveCentF1w = document.getElementById("tbl-live-cent-f1w");
    const tblLiveFlF1w = document.getElementById("tbl-live-fl-f1w");

    const tblFullAcc = document.getElementById("tbl-full-acc");
    const tblFullPrec = document.getElementById("tbl-full-prec");
    const tblFullRec = document.getElementById("tbl-full-rec");
    const tblFullF1m = document.getElementById("tbl-full-f1m");
    const tblFullF1w = document.getElementById("tbl-full-f1w");

    // Initialize Charts
    initConfidenceChart();
    initShapChart();

    // Fetch initial dataset, performance metrics, and XAI information
    fetchPerformanceMetrics();
    fetchSimulationWindowsCount().then(() => {
        buildReplayQueue(simReplayMode ? simReplayMode.value : "balanced");
        updateStatusLabel();
        fetchAndDisplayPrediction(currentWindowIndex);
    });
    fetchXAIImportance();

    // Event Listeners for Simulation Controls
    if (simReplayMode) {
        simReplayMode.addEventListener("change", function () {
            pauseSimulation();
            evaluatedWindows.clear();
            buildReplayQueue(this.value);
            updateStatusLabel();
            fetchAndDisplayPrediction(currentWindowIndex);
        });
    }
    if (btnToggleSim) {
        btnToggleSim.addEventListener("click", toggleSimulationReplay);
    }
    if (btnNextStep) {
        btnNextStep.addEventListener("click", stepNextWindow);
    }
    if (btnResetSim) {
        btnResetSim.addEventListener("click", resetSimulation);
    }

    // Controlled Sidebar Navigation Handler
    const navItems = document.querySelectorAll(".nav-item");
    const navbarHeight = 85; // 70px sticky navbar + 15px margin offset

    navItems.forEach(item => {
        item.addEventListener("click", function (e) {
            e.preventDefault();

            const targetId = this.getAttribute("data-target");
            if (!targetId) return;

            const targetSection = document.getElementById(targetId);
            if (!targetSection) return;

            // Highlight active sidebar button
            navItems.forEach(i => i.classList.remove("active"));
            this.classList.add("active");

            // Calculate exact position relative to window top, accounting for sticky navbar offset
            const targetPosition = targetSection.getBoundingClientRect().top + window.pageYOffset - navbarHeight;

            // Execute INSTANT single scroll pass
            window.scrollTo({
                top: targetPosition,
                behavior: "auto"
            });

            // Update URL hash state silently without triggering browser scroll events
            if (window.history && window.history.replaceState) {
                window.history.replaceState(null, "", "#" + targetId);
            }
        });
    });

    // --- FUNCTIONS ---

    function initConfidenceChart() {
        const ctx = document.getElementById("confidenceChart").getContext("2d");
        confidenceChart = new Chart(ctx, {
            type: "bar",
            data: {
                labels: ["Neutral", "Stress", "Amusement"],
                datasets: [{
                    label: "Probability (%)",
                    data: [0, 0, 0],
                    backgroundColor: [
                        "rgba(14, 165, 233, 0.75)", // Neutral (blue)
                        "rgba(239, 68, 68, 0.75)",  // Stress (red)
                        "rgba(16, 185, 129, 0.75)"  // Amusement (green)
                    ],
                    borderColor: [
                        "#0ea5e9",
                        "#ef4444",
                        "#10b981"
                    ],
                    borderWidth: 1.5,
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        grid: { color: "rgba(255, 255, 255, 0.08)" },
                        ticks: { color: "#94a3b8" }
                    },
                    x: {
                        grid: { display: false },
                        ticks: { color: "#f8fafc", font: { weight: "700" } }
                    }
                },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: function (context) {
                                return context.parsed.y.toFixed(2) + "%";
                            }
                        }
                    }
                }
            }
        });
    }

    function initShapChart() {
        const ctx = document.getElementById("shapImportanceChart").getContext("2d");
        shapChart = new Chart(ctx, {
            type: "bar",
            data: {
                labels: [],
                datasets: [{
                    label: "Mean |SHAP Value|",
                    data: [],
                    backgroundColor: "rgba(99, 102, 241, 0.75)",
                    borderColor: "#6366f1",
                    borderWidth: 1.5,
                    borderRadius: 4
                }]
            },
            options: {
                indexAxis: "y",
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        beginAtZero: true,
                        grid: { color: "rgba(255, 255, 255, 0.08)" },
                        ticks: { color: "#94a3b8" }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: "#f8fafc", font: { size: 11 } }
                    }
                },
                plugins: {
                    legend: { display: false }
                }
            }
        });
    }

    function fetchPerformanceMetrics() {
        fetch("/api/performance/comparison")
            .then(res => res.json())
            .then(data => {
                if (data.federated && data.centralized) {
                    const fl = data.federated;
                    const cent = data.centralized;
                    if (perfAccuracySub) perfAccuracySub.textContent = `Full Test Benchmark: ${fl.accuracy} vs ${cent.accuracy}`;
                    if (perfPrecisionSub) perfPrecisionSub.textContent = `Full Test Benchmark: ${fl.precision_macro} vs ${cent.precision_macro}`;
                    if (perfRecallSub) perfRecallSub.textContent = `Full Test Benchmark: ${fl.recall_macro} vs ${cent.recall_macro}`;
                    if (perfF1Sub) perfF1Sub.textContent = `Full Test Benchmark: ${fl.f1_macro} vs ${cent.f1_macro}`;

                    if (tblFullAcc) tblFullAcc.innerHTML = `${cent.accuracy} → <strong class="text-success">${fl.accuracy}</strong>`;
                    if (tblFullPrec) tblFullPrec.innerHTML = `${cent.precision_macro} → <strong class="text-success">${fl.precision_macro}</strong>`;
                    if (tblFullRec) tblFullRec.innerHTML = `${cent.recall_macro} → <strong class="text-success">${fl.recall_macro}</strong>`;
                    if (tblFullF1m) tblFullF1m.innerHTML = `${cent.f1_macro} → <strong class="text-success">${fl.f1_macro}</strong>`;
                    if (tblFullF1w) tblFullF1w.innerHTML = `${cent.f1_weighted} → <strong class="text-success">${fl.f1_weighted}</strong>`;
                }
            })
            .catch(err => console.error("Error fetching performance metrics:", err));
    }

    function updateStatusLabel() {
        if (!simStatusLabel) return;
        const queueTotal = replayQueue.length > 0 ? replayQueue.length : totalWindows;
        const winDisplay = queueTotal > 0 ? `Step ${queuePosition + 1} / ${queueTotal}` : "Step 1 / --";
        if (isReplaying) {
            simStatusLabel.textContent = `Replaying · ${winDisplay}`;
            simStatusLabel.style.color = "#34d399";
        } else {
            simStatusLabel.textContent = `Paused · ${winDisplay}`;
            simStatusLabel.style.color = "#94a3b8";
        }
    }

    function buildReplayQueue(mode) {
        if (!allWindowsMeta || allWindowsMeta.length === 0) {
            replayQueue = [0];
            queuePosition = 0;
            currentWindowIndex = 0;
            return;
        }

        if (mode === "sequential") {
            replayQueue = allWindowsMeta.map(w => w.index);
        } else if (mode === "stress" || mode === "amusement" || mode === "neutral") {
            const targetLabel = mode.charAt(0).toUpperCase() + mode.slice(1);
            const s17 = allWindowsMeta.filter(w => w.subject_id === "S17" && w.label_name === targetLabel).map(w => w.index);
            const s16 = allWindowsMeta.filter(w => w.subject_id === "S16" && w.label_name === targetLabel).map(w => w.index);
            replayQueue = [];
            const maxLen = Math.max(s17.length, s16.length);
            for (let i = 0; i < maxLen; i++) {
                if (i < s17.length) replayQueue.push(s17[i]);
                if (i < s16.length) replayQueue.push(s16[i]);
            }
        } else {
            // Balanced interleaved replay across S17 and S16 Neutral / Stress / Amusement
            const buckets = [
                allWindowsMeta.filter(w => w.subject_id === "S17" && w.label_name === "Neutral").map(w => w.index),
                allWindowsMeta.filter(w => w.subject_id === "S17" && w.label_name === "Stress").map(w => w.index),
                allWindowsMeta.filter(w => w.subject_id === "S17" && w.label_name === "Amusement").map(w => w.index),
                allWindowsMeta.filter(w => w.subject_id === "S16" && w.label_name === "Stress").map(w => w.index),
                allWindowsMeta.filter(w => w.subject_id === "S16" && w.label_name === "Neutral").map(w => w.index),
                allWindowsMeta.filter(w => w.subject_id === "S16" && w.label_name === "Amusement").map(w => w.index)
            ];
            replayQueue = [];
            const maxLen = Math.max(...buckets.map(b => b.length));
            for (let i = 0; i < maxLen; i++) {
                buckets.forEach(bucket => {
                    if (i < bucket.length) replayQueue.push(bucket[i]);
                });
            }
        }

        if (replayQueue.length === 0) {
            replayQueue = [0];
        }
        queuePosition = 0;
        currentWindowIndex = replayQueue[0];
    }

    function fetchSimulationWindowsCount() {
        return fetch("/api/simulation/windows")
            .then(res => res.json())
            .then(data => {
                if (data.windows) {
                    allWindowsMeta = data.windows;
                }
                if (data.total_test_windows) {
                    totalWindows = data.total_test_windows;
                }
            })
            .catch(err => console.error("Error fetching simulation windows:", err));
    }

    function toggleSimulationReplay() {
        if (isReplaying) {
            pauseSimulation();
        } else {
            startSimulation();
        }
    }

    function startSimulation() {
        isReplaying = true;
        btnToggleSim.textContent = "⏸ Pause Replay";
        btnToggleSim.className = "btn btn-secondary";
        updateStatusLabel();

        // Advance immediately so user sees live updates right away, then repeat every 2.5s
        stepNextWindow();
        replayTimer = setInterval(() => {
            stepNextWindow();
        }, REPLAY_INTERVAL_MS);
    }

    function pauseSimulation() {
        isReplaying = false;
        clearInterval(replayTimer);
        btnToggleSim.textContent = "▶ Start Simulation Replay";
        btnToggleSim.className = "btn btn-primary";
        updateStatusLabel();
    }

    function resetSimulation() {
        pauseSimulation();
        evaluatedWindows.clear();
        queuePosition = 0;
        currentWindowIndex = replayQueue.length > 0 ? replayQueue[0] : 0;
        updateStatusLabel();
        fetchAndDisplayPrediction(currentWindowIndex);
    }

    function stepNextWindow() {
        if (!replayQueue || replayQueue.length === 0) return;
        queuePosition = (queuePosition + 1) % replayQueue.length;
        if (queuePosition === 0 && evaluatedWindows.size >= replayQueue.length) {
            evaluatedWindows.clear();
        }
        currentWindowIndex = replayQueue[queuePosition];
        updateStatusLabel();
        fetchAndDisplayPrediction(currentWindowIndex);
    }

    function fetchAndDisplayPrediction(idx) {
        fetch(`/api/simulation/predict/${idx}`)
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    console.error("Prediction API error:", data.error);
                    return;
                }

                // Update Overview/Simulation DOM
                simSubjectId.textContent = data.subject_id;
                simWindowId.textContent = data.window_id;
                simTrueLabel.textContent = data.true_label;

                simPredLabel.textContent = data.predicted_label;
                setLabelStyle(simPredLabel, data.predicted_label);
                setHeroBadgeStyle(heroBadge, data.predicted_label);

                simConfidenceVal.textContent = data.prediction_confidence.toFixed(1) + "%";

                // Update Timestamp
                const now = new Date();
                if (simTimestamp) {
                    simTimestamp.textContent = now.toTimeString().split(' ')[0];
                }

                // Update Confidence Chart
                if (confidenceChart && data.class_probabilities) {
                    confidenceChart.data.datasets[0].data = [
                        data.class_probabilities.Neutral || 0,
                        data.class_probabilities.Stress || 0,
                        data.class_probabilities.Amusement || 0
                    ];
                    confidenceChart.update();
                }

                // Update Sensor Panel
                if (data.sensor_values) {
                    const s = data.sensor_values;
                    snsWTemp.textContent = `${s.wrist_temp_mean} °C`;
                    snsWTempRange.textContent = `Min: ${s.wrist_temp_min}°C | Max: ${s.wrist_temp_max}°C`;

                    snsWHr.textContent = `${s.wrist_hr_mean} BPM`;
                    snsWHrRange.textContent = `Min: ${s.wrist_hr_min} | Max: ${s.wrist_hr_max}`;

                    snsWEda.textContent = `${s.wrist_eda_mean} μS`;

                    snsCEcg.textContent = `${s.chest_ecg_mean} mV`;
                    snsCEcgStd.textContent = `Std Dev: ${s.chest_ecg_std}`;

                    snsCEda.textContent = `${s.chest_eda_mean} μS`;
                    snsCResp.textContent = `${s.chest_resp_mean}`;

                    const wristG = (s.wrist_acc_mag_mean / 64.0).toFixed(2);
                    snsAccMag.textContent = `Chest: ${s.chest_acc_mag_mean}g | Wrist: ${wristG}g (${s.wrist_acc_mag_mean} LSB)`;
                }

                // Update Live XAI Explanation for this window
                if (data.xai) {
                    renderWindowXAI(data);
                } else {
                    fetchXAISampleExplanation();
                }

                // Track evaluated window and update Empirical Comparison Table live
                evaluatedWindows.set(data.window_index, {
                    trueLabel: data.true_label,
                    flPred: data.predicted_label,
                    centPred: data.centralized_predicted_label || data.predicted_label
                });
                updateLiveComparisonUI(data);
                updateStatusLabel();
            })
            .catch(err => console.error("Error fetching window prediction:", err));
    }

    function computeClassificationMetrics(records, predKey) {
        const total = records.length;
        if (total === 0) {
            return { accuracy: 0, precisionMacro: 0, recallMacro: 0, f1Macro: 0, f1Weighted: 0 };
        }

        let correct = 0;
        const labelSet = new Set();
        records.forEach(r => {
            if (r.trueLabel === r[predKey]) correct++;
            labelSet.add(r.trueLabel);
            labelSet.add(r[predKey]);
        });

        const labels = Array.from(labelSet);
        let precSum = 0;
        let recSum = 0;
        let f1Sum = 0;
        let f1WeightedSum = 0;

        labels.forEach(cls => {
            let tp = 0, fp = 0, fn = 0, support = 0;
            records.forEach(r => {
                const isTrue = r.trueLabel === cls;
                const isPred = r[predKey] === cls;
                if (isTrue) support++;
                if (isTrue && isPred) tp++;
                else if (!isTrue && isPred) fp++;
                else if (isTrue && !isPred) fn++;
            });

            const prec = (tp + fp) > 0 ? tp / (tp + fp) : 0;
            const rec = (tp + fn) > 0 ? tp / (tp + fn) : 0;
            const f1 = (prec + rec) > 0 ? (2 * prec * rec) / (prec + rec) : 0;

            precSum += prec;
            recSum += rec;
            f1Sum += f1;
            f1WeightedSum += f1 * support;
        });

        const nLabels = labels.length || 1;
        return {
            accuracy: correct / total,
            precisionMacro: precSum / nLabels,
            recallMacro: recSum / nLabels,
            f1Macro: f1Sum / nLabels,
            f1Weighted: f1WeightedSum / total
        };
    }

    function formatDeltaHtml(flVal, centVal, isPct) {
        const diff = flVal - centVal;
        const sign = diff >= 0 ? "+" : "";
        const cls = diff >= 0 ? "text-success" : "text-danger";
        if (isPct) {
            return `<strong class="${cls}">${(flVal * 100).toFixed(2)}% (${sign}${(diff * 100).toFixed(2)}%)</strong>`;
        }
        return `<strong class="${cls}">${flVal.toFixed(4)} (${sign}${diff.toFixed(4)})</strong>`;
    }

    function updateLiveComparisonUI(latestData) {
        const records = Array.from(evaluatedWindows.values());
        const fl = computeClassificationMetrics(records, "flPred");
        const cent = computeClassificationMetrics(records, "centPred");
        const totalLabel = replayQueue.length > 0 ? replayQueue.length : (totalWindows > 0 ? totalWindows : 895);
        const flCorrectCount = records.filter(r => r.flPred === r.trueLabel).length;

        if (perfLiveCount) {
            perfLiveCount.textContent = `Live Replay: ${records.length} / ${totalLabel} windows evaluated (FedAvg Correct: ${flCorrectCount} / ${records.length})`;
        }
        if (perfLastVerdict && latestData) {
            const flOk = latestData.predicted_label === latestData.true_label;
            const centPred = latestData.centralized_predicted_label || "--";
            const centOk = centPred === latestData.true_label;
            perfLastVerdict.innerHTML =
                `Window <strong>${latestData.window_id}</strong> (True: <strong>${latestData.true_label}</strong>) · ` +
                `FedAvg: <strong class="${flOk ? "text-success" : "text-danger"}">${latestData.predicted_label} ${flOk ? "✓" : "✗"}</strong> | ` +
                `Centralized: <strong class="${centOk ? "text-success" : "text-danger"}">${centPred} ${centOk ? "✓" : "✗"}</strong>`;
        }

        // Update Top Metric Summary Cards with Live FedAvg Metrics
        if (perfAccuracy) perfAccuracy.textContent = `${(fl.accuracy * 100).toFixed(2)}%`;
        if (perfPrecision) perfPrecision.textContent = fl.precisionMacro.toFixed(4);
        if (perfRecall) perfRecall.textContent = fl.recallMacro.toFixed(4);
        if (perfF1) perfF1.textContent = fl.f1Macro.toFixed(4);

        // Update Empirical Comparison Table Live Columns
        if (tblLiveCentAcc) tblLiveCentAcc.textContent = `${(cent.accuracy * 100).toFixed(2)}%`;
        if (tblLiveFlAcc) tblLiveFlAcc.innerHTML = formatDeltaHtml(fl.accuracy, cent.accuracy, true);

        if (tblLiveCentPrec) tblLiveCentPrec.textContent = cent.precisionMacro.toFixed(4);
        if (tblLiveFlPrec) tblLiveFlPrec.innerHTML = formatDeltaHtml(fl.precisionMacro, cent.precisionMacro, false);

        if (tblLiveCentRec) tblLiveCentRec.textContent = cent.recallMacro.toFixed(4);
        if (tblLiveFlRec) tblLiveFlRec.innerHTML = formatDeltaHtml(fl.recallMacro, cent.recallMacro, false);

        if (tblLiveCentF1m) tblLiveCentF1m.textContent = cent.f1Macro.toFixed(4);
        if (tblLiveFlF1m) tblLiveFlF1m.innerHTML = formatDeltaHtml(fl.f1Macro, cent.f1Macro, false);

        if (tblLiveCentF1w) tblLiveCentF1w.textContent = cent.f1Weighted.toFixed(4);
        if (tblLiveFlF1w) tblLiveFlF1w.innerHTML = formatDeltaHtml(fl.f1Weighted, cent.f1Weighted, false);
    }

    function setLabelStyle(element, labelName) {
        if (!element) return;
        if (labelName === "Neutral") {
            element.style.color = "#38bdf8";
        } else if (labelName === "Stress") {
            element.style.color = "#f87171";
        } else if (labelName === "Amusement") {
            element.style.color = "#34d399";
        }
    }

    function setHeroBadgeStyle(element, labelName) {
        if (!element) return;
        element.textContent = labelName.toUpperCase();
        element.className = "badge";
        if (labelName === "Neutral") {
            element.classList.add("badge-neutral");
        } else if (labelName === "Stress") {
            element.classList.add("badge-stress");
        } else if (labelName === "Amusement") {
            element.classList.add("badge-success");
        } else {
            element.classList.add("badge-secondary");
        }
    }

    function fetchXAIImportance() {
        fetch("/api/xai/importance")
            .then(res => res.json())
            .then(data => {
                if (Array.isArray(data) && shapChart) {
                    // Top 10 features
                    const topFeatures = data.slice(0, 10);
                    shapChart.data.labels = topFeatures.map(item => item.feature);
                    shapChart.data.datasets[0].data = topFeatures.map(item => item.mean_abs_shap);
                    shapChart.update();
                }
            })
            .catch(err => console.error("Error fetching SHAP importance:", err));
    }

    function renderAttribList(ulElem, items, isPositive) {
        if (!ulElem) return;
        ulElem.innerHTML = "";
        if (!items || items.length === 0) {
            const li = document.createElement("li");
            li.innerHTML = `<span class="xai-feature-raw">No significant ${isPositive ? "positive" : "negative"} contributors in this window</span>`;
            ulElem.appendChild(li);
            return;
        }
        items.forEach(item => {
            const li = document.createElement("li");
            const displayLabel = item.label || item.feature;
            const sign = isPositive ? "+" : "";
            const cls = isPositive ? "pos-heading" : "neg-heading";
            li.innerHTML =
                `<div class="xai-feature-name">` +
                `<span><strong>${displayLabel}</strong> = ${Number(item.feature_value).toFixed(3)}</span>` +
                `<span class="xai-feature-raw">${item.feature}</span>` +
                `</div>` +
                `<span class="${cls}">${sign}${Number(item.shap_value).toFixed(4)}</span>`;
            ulElem.appendChild(li);
        });
    }

    function renderWindowXAI(data) {
        const xai = data.xai;
        if (!xai) return;

        if (xaiWindowLabel) xaiWindowLabel.textContent = `${data.subject_id} · ${data.window_id}`;
        if (xaiSampleTrue) xaiSampleTrue.textContent = data.true_label;
        if (xaiSamplePred) {
            xaiSamplePred.textContent = data.predicted_label;
            setLabelStyle(xaiSamplePred, data.predicted_label);
        }
        if (xaiSampleConf) xaiSampleConf.textContent = `${Number(data.prediction_confidence).toFixed(1)}%`;
        if (xaiSummaryText) xaiSummaryText.textContent = xai.summary || "";

        if (xai.human_theory) {
            if (xaiTheoryOverview) xaiTheoryOverview.textContent = xai.human_theory.state_overview || "";
            if (xaiTheoryReasoning) xaiTheoryReasoning.textContent = xai.human_theory.physiological_reasoning || "";
            if (xaiMismatchBox) {
                if (xai.human_theory.mismatch_note) {
                    xaiMismatchBox.textContent = xai.human_theory.mismatch_note;
                    xaiMismatchBox.style.display = "block";
                } else {
                    xaiMismatchBox.style.display = "none";
                }
            }
        }

        if (xaiPosHeading) {
            xaiPosHeading.textContent = `+ Positive Drivers (Increases ${data.predicted_label} Probability)`;
        }
        if (xaiNegHeading) {
            xaiNegHeading.textContent = `- Negative Drivers (Decreases ${data.predicted_label} Probability)`;
        }

        renderAttribList(xaiPosList, xai.top_positive_features, true);
        renderAttribList(xaiNegList, xai.top_negative_features, false);
    }

    function fetchXAISampleExplanation() {
        fetch("/api/xai/sample_explanation")
            .then(res => res.json())
            .then(data => {
                if (data.error) return;

                if (xaiWindowLabel) xaiWindowLabel.textContent = `Subject ${data.subject_id} Sample`;
                if (xaiSampleTrue) xaiSampleTrue.textContent = data.true_label;
                if (xaiSamplePred) {
                    xaiSamplePred.textContent = data.predicted_label;
                    setLabelStyle(xaiSamplePred, data.predicted_label);
                }
                if (xaiSampleConf) xaiSampleConf.textContent = `${(data.prediction_confidence * 100).toFixed(1)}%`;
                if (xaiPosHeading) xaiPosHeading.textContent = `+ Positive Drivers (Increases ${data.predicted_label} Probability)`;
                if (xaiNegHeading) xaiNegHeading.textContent = `- Negative Drivers (Decreases ${data.predicted_label} Probability)`;

                renderAttribList(xaiPosList, data.top_positive_features || data.top_positive_attributions, true);
                renderAttribList(xaiNegList, data.top_negative_features || data.top_negative_attributions, false);
            })
            .catch(err => console.error("Error fetching XAI sample explanation:", err));
    }
});
