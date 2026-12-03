(() => {
  "use strict";

  const COLORS = {
    normal: "#2563eb",
    anomaly: "#dc2626",
    neutral: "#64748b",
  };

  const state = {
    datasetId: null,
    metadata: null,
    results: null,
    tableFilter: "all",
    tableSearch: "",
    sortKey: "row_index",
    sortAsc: true,
    currentPage: 1,
    pageSize: 25,
  };

  // DOM References
  const el = {
    alertContainer: document.getElementById("alertContainer"),
    headerUploadBtn: document.getElementById("headerUploadBtn"),
    dropZone: document.getElementById("dropZone"),
    csvFileInput: document.getElementById("csvFileInput"),
    browseFilesBtn: document.getElementById("browseFilesBtn"),
    sampleBtns: document.querySelectorAll(".sample-btn"),
    featureSelectionWrapper: document.getElementById("featureSelectionWrapper"),
    featureCheckboxes: document.getElementById("featureCheckboxes"),
    selectedFeatureCount: document.getElementById("selectedFeatureCount"),
    selectAllFeaturesBtn: document.getElementById("selectAllFeaturesBtn"),
    clearFeaturesBtn: document.getElementById("clearFeaturesBtn"),
    categoricalInfo: document.getElementById("categoricalInfo"),
    contaminationRange: document.getElementById("contaminationRange"),
    contaminationValue: document.getElementById("contaminationValue"),
    estimatorsRange: document.getElementById("estimatorsRange"),
    estimatorsValue: document.getElementById("estimatorsValue"),
    randomStateInput: document.getElementById("randomStateInput"),
    runDetectionBtn: document.getElementById("runDetectionBtn"),
    runBtnSpinner: document.getElementById("runBtnSpinner"),
    runBtnIcon: document.getElementById("runBtnIcon"),
    runBtnText: document.getElementById("runBtnText"),
    emptyStateCard: document.getElementById("emptyStateCard"),
    datasetPreviewSection: document.getElementById("datasetPreviewSection"),
    datasetFilename: document.getElementById("datasetFilename"),
    datasetRows: document.getElementById("datasetRows"),
    datasetCols: document.getElementById("datasetCols"),
    datasetNumCols: document.getElementById("datasetNumCols"),
    previewTable: document.getElementById("previewTable"),
    resultsContainer: document.getElementById("resultsContainer"),
    preprocessingBanner: document.getElementById("preprocessingBanner"),
    preprocessingList: document.getElementById("preprocessingList"),
    downloadResultsBtn: document.getElementById("downloadResultsBtn"),
    metricTotal: document.getElementById("metricTotal"),
    metricNormal: document.getElementById("metricNormal"),
    metricAnomalies: document.getElementById("metricAnomalies"),
    metricPercent: document.getElementById("metricPercent"),
    summaryFeatures: document.getElementById("summaryFeatures"),
    summaryParams: document.getElementById("summaryParams"),
    axisSelectorGroup: document.getElementById("axisSelectorGroup"),
    xAxisSelect: document.getElementById("xAxisSelect"),
    yAxisSelect: document.getElementById("yAxisSelect"),
    resetScatterBtn: document.getElementById("resetScatterBtn"),
    scatterSubtitle: document.getElementById("scatterSubtitle"),
    statusFilterSelect: document.getElementById("statusFilterSelect"),
    tableSearchInput: document.getElementById("tableSearchInput"),
    resultsTable: document.getElementById("resultsTable"),
    tablePaginationInfo: document.getElementById("tablePaginationInfo"),
    prevPageBtn: document.getElementById("prevPageBtn"),
    nextPageBtn: document.getElementById("nextPageBtn"),
  };

  function showAlert(message, type = "danger") {
    el.alertContainer.className = `alert alert-${type} alert-dismissible fade show shadow-sm`;
    el.alertContainer.innerHTML = `
      <span>${escapeHtml(message)}</span>
      <button type="button" class="btn-close" aria-label="Close"></button>
    `;
    el.alertContainer.querySelector(".btn-close").addEventListener("click", clearAlert);
  }

  function clearAlert() {
    el.alertContainer.className = "d-none";
    el.alertContainer.innerHTML = "";
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = String(text ?? "");
    return div.innerHTML;
  }

  function setRunLoading(isLoading) {
    el.runDetectionBtn.disabled = isLoading || !state.datasetId;
    el.runBtnSpinner.classList.toggle("d-none", !isLoading);
    el.runBtnIcon.classList.toggle("d-none", isLoading);
    el.runBtnText.textContent = isLoading ? "Running Isolation Forest..." : "Run Anomaly Detection";
  }

  // --- Upload & Sample Loading ---
  async function uploadCsvFile(file) {
    clearAlert();
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".csv")) {
      showAlert("Unsupported file format. Please select a .csv file.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("/api/upload", { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Failed to upload CSV file.");
      }
      handleDatasetLoaded(data);
    } catch (err) {
      showAlert(err.message);
    }
  }

  async function loadSampleDataset(sampleKey) {
    clearAlert();
    try {
      const response = await fetch(`/api/sample/${encodeURIComponent(sampleKey)}`, {
        method: "POST",
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Failed to load sample dataset.");
      }
      handleDatasetLoaded(data);
    } catch (err) {
      showAlert(err.message);
    }
  }

  function handleDatasetLoaded(metadata) {
    state.datasetId = metadata.dataset_id;
    state.metadata = metadata;
    state.results = null;

    el.emptyStateCard.classList.add("d-none");
    el.resultsContainer.classList.add("d-none");
    el.datasetPreviewSection.classList.remove("d-none");

    el.datasetFilename.textContent = metadata.filename;
    el.datasetRows.textContent = metadata.rows.toLocaleString();
    el.datasetCols.textContent = metadata.columns.toLocaleString();
    el.datasetNumCols.textContent = metadata.numerical_columns.length.toLocaleString();

    renderPreviewTable(metadata.preview);
    renderFeatureCheckboxes(metadata.numerical_columns, metadata.categorical_columns);
    updateRunButtonState();
  }

  function renderPreviewTable(previewRows) {
    const thead = el.previewTable.querySelector("thead");
    const tbody = el.previewTable.querySelector("tbody");
    thead.innerHTML = "";
    tbody.innerHTML = "";

    if (!previewRows || previewRows.length === 0) return;

    const cols = Object.keys(previewRows[0]);
    const headRow = document.createElement("tr");
    cols.forEach((col) => {
      const th = document.createElement("th");
      th.textContent = col;
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);

    previewRows.forEach((row) => {
      const tr = document.createElement("tr");
      cols.forEach((col) => {
        const td = document.createElement("td");
        td.textContent = row[col] === null ? "NaN" : row[col];
        if (row[col] === null) td.classList.add("text-muted", "fst-italic");
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  function renderFeatureCheckboxes(numericalCols, categoricalCols) {
    el.featureSelectionWrapper.classList.remove("d-none");
    el.featureCheckboxes.innerHTML = "";

    numericalCols.forEach((col, idx) => {
      const id = `feat_${idx}`;
      const wrapper = document.createElement("div");
      wrapper.className = "form-check small";
      wrapper.innerHTML = `
        <input class="form-check-input feature-checkbox" type="checkbox" value="${escapeHtml(col)}" id="${id}" checked />
        <label class="form-check-label" for="${id}">${escapeHtml(col)}</label>
      `;
      wrapper.querySelector("input").addEventListener("change", updateRunButtonState);
      el.featureCheckboxes.appendChild(wrapper);
    });

    if (categoricalCols && categoricalCols.length > 0) {
      el.categoricalInfo.classList.remove("d-none");
      el.categoricalInfo.textContent = `Excluded non-numeric columns: ${categoricalCols.join(", ")}`;
    } else {
      el.categoricalInfo.classList.add("d-none");
    }

    updateRunButtonState();
  }

  function getSelectedFeatures() {
    return Array.from(el.featureCheckboxes.querySelectorAll(".feature-checkbox:checked")).map(
      (cb) => cb.value
    );
  }

  function updateRunButtonState() {
    const selected = getSelectedFeatures();
    el.selectedFeatureCount.textContent = selected.length;
    el.runDetectionBtn.disabled = !state.datasetId || selected.length === 0;
  }

  // --- Model Execution ---
  async function runAnomalyDetection() {
    clearAlert();
    const selectedFeatures = getSelectedFeatures();
    if (!state.datasetId) {
      showAlert("Please upload or load a dataset first.");
      return;
    }
    if (selectedFeatures.length === 0) {
      showAlert("Please select at least one numerical feature.");
      return;
    }

    const payload = {
      dataset_id: state.datasetId,
      selected_features: selectedFeatures,
      contamination: parseFloat(el.contaminationRange.value),
      n_estimators: parseInt(el.estimatorsRange.value, 10),
      random_state: parseInt(el.randomStateInput.value, 10),
    };

    setRunLoading(true);
    try {
      const response = await fetch("/api/detect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Anomaly detection failed.");
      }
      state.results = data;
      state.currentPage = 1;
      renderResults(data);
    } catch (err) {
      showAlert(err.message);
    } finally {
      setRunLoading(false);
    }
  }

  function renderResults(data) {
    el.resultsContainer.classList.remove("d-none");

    // Preprocessing Banner
    if (data.preprocessing_notes && data.preprocessing_notes.length > 0) {
      el.preprocessingBanner.classList.remove("d-none");
      el.preprocessingList.innerHTML = data.preprocessing_notes
        .map((note) => `<li>${escapeHtml(note)}</li>`)
        .join("");
    } else {
      el.preprocessingBanner.classList.add("d-none");
    }

    // Metric Cards
    el.metricTotal.textContent = data.total_count.toLocaleString();
    el.metricNormal.textContent = data.normal_count.toLocaleString();
    el.metricAnomalies.textContent = data.anomaly_count.toLocaleString();
    el.metricPercent.textContent = `${data.anomaly_percentage}%`;

    el.summaryFeatures.textContent = data.selected_features.join(", ");
    const cfg = data.model_config;
    el.summaryParams.textContent = `contamination=${cfg.contamination}, n_estimators=${cfg.n_estimators}, random_state=${cfg.random_state}`;

    setupAxisSelectors(data.selected_features);
    renderScatterPlot();
    renderScoreDistribution(data);
    renderScoreBoxPlot(data);
    renderTopAnomaliesChart(data);
    renderResultsTable();
  }

  // --- Visualizations (Plotly.js) ---
  function setupAxisSelectors(features) {
    if (features.length > 2) {
      el.axisSelectorGroup.classList.remove("d-none");
      el.xAxisSelect.innerHTML = "";
      el.yAxisSelect.innerHTML = "";
      features.forEach((f) => {
        el.xAxisSelect.add(new Option(f, f));
        el.yAxisSelect.add(new Option(f, f));
      });
      el.xAxisSelect.value = features[0];
      el.yAxisSelect.value = features[1];
    } else {
      el.axisSelectorGroup.classList.add("d-none");
    }
  }

  function renderScatterPlot() {
    if (!state.results) return;
    const data = state.results;
    const features = data.selected_features;
    const records = data.records;

    const normalRecords = records.filter((r) => r.prediction_label === 1);
    const anomalyRecords = records.filter((r) => r.prediction_label === -1);

    const buildHoverText = (r) => {
      const featLines = features
        .map((f) => `${f}: <b>${r.features[f]}</b>`)
        .join("<br>");
      return `Row #${r.row_index} (${r.anomaly_status})<br>Anomaly Score: <b>${r.anomaly_score}</b><br>${featLines}`;
    };

    const plotlyConfig = { responsive: true, displaylogo: false };

    if (features.length === 1) {
      const feat = features[0];
      el.scatterSubtitle.textContent = `1D observation plot for "${feat}" across row indices (Normal: blue, Anomaly: red).`;

      const traces = [
        {
          x: normalRecords.map((r) => r.row_index),
          y: normalRecords.map((r) => r.features[feat]),
          mode: "markers",
          type: "scatter",
          name: "Normal (1)",
          marker: { color: COLORS.normal, size: 7, opacity: 0.75 },
          text: normalRecords.map(buildHoverText),
          hoverinfo: "text",
        },
        {
          x: anomalyRecords.map((r) => r.row_index),
          y: anomalyRecords.map((r) => r.features[feat]),
          mode: "markers",
          type: "scatter",
          name: "Anomaly (-1)",
          marker: { color: COLORS.anomaly, size: 10, symbol: "diamond", opacity: 0.9 },
          text: anomalyRecords.map(buildHoverText),
          hoverinfo: "text",
        },
      ];

      Plotly.newPlot(
        "scatterPlot",
        traces,
        {
          margin: { t: 20, r: 20, b: 50, l: 60 },
          xaxis: { title: "Observation Row Index", gridcolor: "#e2e8f0" },
          yaxis: { title: feat, gridcolor: "#e2e8f0" },
          legend: { orientation: "h", y: 1.1 },
          hovermode: "closest",
        },
        plotlyConfig
      );
      return;
    }

    const xFeat = features.length === 2 ? features[0] : el.xAxisSelect.value;
    const yFeat = features.length === 2 ? features[1] : el.yAxisSelect.value;

    el.scatterSubtitle.textContent =
      features.length > 2
        ? `Displaying ${xFeat} vs ${yFeat} (model trained on all ${features.length} selected features).`
        : `Displaying ${xFeat} vs ${yFeat} (Normal: blue, Anomaly: red).`;

    const traces = [
      {
        x: normalRecords.map((r) => r.features[xFeat]),
        y: normalRecords.map((r) => r.features[yFeat]),
        mode: "markers",
        type: "scatter",
        name: "Normal (1)",
        marker: { color: COLORS.normal, size: 7, opacity: 0.7 },
        text: normalRecords.map(buildHoverText),
        hoverinfo: "text",
      },
      {
        x: anomalyRecords.map((r) => r.features[xFeat]),
        y: anomalyRecords.map((r) => r.features[yFeat]),
        mode: "markers",
        type: "scatter",
        name: "Anomaly (-1)",
        marker: {
          color: COLORS.anomaly,
          size: 10,
          symbol: "diamond",
          line: { color: "#7f1d1d", width: 1 },
        },
        text: anomalyRecords.map(buildHoverText),
        hoverinfo: "text",
      },
    ];

    Plotly.newPlot(
      "scatterPlot",
      traces,
      {
        margin: { t: 20, r: 20, b: 55, l: 65 },
        xaxis: { title: xFeat, gridcolor: "#e2e8f0" },
        yaxis: { title: yFeat, gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: 1.1 },
        hovermode: "closest",
      },
      plotlyConfig
    );
  }

  function renderScoreDistribution(data) {
    const normalScores = data.records
      .filter((r) => r.prediction_label === 1)
      .map((r) => r.anomaly_score);
    const anomalyScores = data.records
      .filter((r) => r.prediction_label === -1)
      .map((r) => r.anomaly_score);

    const traces = [
      {
        x: normalScores,
        type: "histogram",
        name: "Normal",
        opacity: 0.7,
        marker: { color: COLORS.normal },
      },
      {
        x: anomalyScores,
        type: "histogram",
        name: "Anomaly",
        opacity: 0.8,
        marker: { color: COLORS.anomaly },
      },
    ];

    Plotly.newPlot(
      "scoreDistPlot",
      traces,
      {
        barmode: "overlay",
        margin: { t: 20, r: 20, b: 50, l: 55 },
        xaxis: { title: "Anomaly Score (−decision_function)", gridcolor: "#e2e8f0" },
        yaxis: { title: "Observation Count", gridcolor: "#e2e8f0" },
        legend: { orientation: "h", y: 1.12 },
      },
      { responsive: true, displaylogo: false }
    );
  }

  function renderScoreBoxPlot(data) {
    const normalScores = data.records
      .filter((r) => r.prediction_label === 1)
      .map((r) => r.anomaly_score);
    const anomalyScores = data.records
      .filter((r) => r.prediction_label === -1)
      .map((r) => r.anomaly_score);

    const traces = [
      {
        y: normalScores,
        type: "box",
        name: "Normal (1)",
        marker: { color: COLORS.normal },
        boxpoints: "outliers",
      },
      {
        y: anomalyScores,
        type: "box",
        name: "Anomaly (-1)",
        marker: { color: COLORS.anomaly },
        boxpoints: "all",
      },
    ];

    Plotly.newPlot(
      "scoreBoxPlot",
      traces,
      {
        margin: { t: 20, r: 20, b: 40, l: 55 },
        yaxis: { title: "Anomaly Score (−decision_function)", gridcolor: "#e2e8f0" },
        showlegend: false,
      },
      { responsive: true, displaylogo: false }
    );
  }

  function renderTopAnomaliesChart(data) {
    const top = [...(data.top_anomalies || [])].reverse();
    if (top.length === 0) {
      Plotly.purge("topAnomaliesPlot");
      document.getElementById("topAnomaliesPlot").innerHTML =
        '<p class="text-muted text-center py-5 mb-0">No anomalies were detected with the current parameters.</p>';
      return;
    }

    const labels = top.map((r) => `Row #${r.row_index}`);
    const scores = top.map((r) => r.anomaly_score);

    const trace = {
      x: scores,
      y: labels,
      type: "bar",
      orientation: "h",
      marker: { color: COLORS.anomaly, opacity: 0.85 },
      hovertemplate: "<b>%{y}</b><br>Anomaly Score: %{x:.4f}<extra></extra>",
    };

    Plotly.newPlot(
      "topAnomaliesPlot",
      [trace],
      {
        margin: { t: 15, r: 25, b: 45, l: 85 },
        xaxis: { title: "Anomaly Severity Score (−decision_function)", gridcolor: "#e2e8f0" },
        yaxis: { automargin: true },
      },
      { responsive: true, displaylogo: false }
    );
  }

  // --- Results Table ---
  function getFilteredAndSortedRecords() {
    if (!state.results) return [];
    const features = state.results.selected_features;
    let rows = state.results.records;

    if (state.tableFilter !== "all") {
      rows = rows.filter((r) => r.anomaly_status === state.tableFilter);
    }

    const q = state.tableSearch.trim().toLowerCase();
    if (q) {
      rows = rows.filter((r) => {
        if (String(r.row_index).includes(q)) return true;
        if (r.anomaly_status.toLowerCase().includes(q)) return true;
        if (String(r.anomaly_score).includes(q)) return true;
        return features.some((f) => String(r.features[f]).toLowerCase().includes(q));
      });
    }

    const key = state.sortKey;
    const asc = state.sortAsc ? 1 : -1;
    rows = [...rows].sort((a, b) => {
      let va;
      let vb;
      if (key === "row_index" || key === "prediction_label" || key === "anomaly_score") {
        va = a[key];
        vb = b[key];
      } else if (key === "anomaly_status") {
        va = a.anomaly_status;
        vb = b.anomaly_status;
      } else {
        va = a.features[key];
        vb = b.features[key];
      }
      if (va < vb) return -1 * asc;
      if (va > vb) return 1 * asc;
      return 0;
    });

    return rows;
  }

  function renderResultsTable() {
    if (!state.results) return;
    const features = state.results.selected_features;
    const allRows = getFilteredAndSortedRecords();
    const total = allRows.length;
    const totalPages = Math.max(1, Math.ceil(total / state.pageSize));
    state.currentPage = Math.min(state.currentPage, totalPages);

    const start = (state.currentPage - 1) * state.pageSize;
    const pageRows = allRows.slice(start, start + state.pageSize);

    const thead = el.resultsTable.querySelector("thead");
    const tbody = el.resultsTable.querySelector("tbody");
    thead.innerHTML = "";
    tbody.innerHTML = "";

    const columns = [
      { key: "row_index", label: "Row Index" },
      ...features.map((f) => ({ key: f, label: f })),
      { key: "prediction_label", label: "Label" },
      { key: "anomaly_score", label: "Anomaly Score" },
      { key: "anomaly_status", label: "Status" },
    ];

    const headTr = document.createElement("tr");
    columns.forEach((col) => {
      const th = document.createElement("th");
      th.className = "sortable-th";
      const arrow =
        state.sortKey === col.key ? (state.sortAsc ? " ▲" : " ▼") : "";
      th.textContent = `${col.label}${arrow}`;
      th.addEventListener("click", () => {
        if (state.sortKey === col.key) {
          state.sortAsc = !state.sortAsc;
        } else {
          state.sortKey = col.key;
          state.sortAsc = true;
        }
        renderResultsTable();
      });
      headTr.appendChild(th);
    });
    thead.appendChild(headTr);

    if (pageRows.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = columns.length;
      td.className = "text-center text-muted py-4";
      td.textContent = "No matching records found.";
      tr.appendChild(td);
      tbody.appendChild(tr);
    } else {
      pageRows.forEach((r) => {
        const tr = document.createElement("tr");
        if (r.prediction_label === -1) {
          tr.classList.add("table-danger");
        }

        const badge =
          r.prediction_label === -1
            ? '<span class="badge bg-danger">Anomaly</span>'
            : '<span class="badge bg-primary-subtle text-primary">Normal</span>';

        const featureCells = features
          .map((f) => `<td>${escapeHtml(r.features[f])}</td>`)
          .join("");

        tr.innerHTML = `
          <td class="fw-semibold">${r.row_index}</td>
          ${featureCells}
          <td><code>${r.prediction_label}</code></td>
          <td>${r.anomaly_score}</td>
          <td>${badge}</td>
        `;
        tbody.appendChild(tr);
      });
    }

    const fromIdx = total === 0 ? 0 : start + 1;
    const toIdx = Math.min(start + state.pageSize, total);
    el.tablePaginationInfo.textContent = `Showing ${fromIdx}–${toIdx} of ${total} records`;
    el.prevPageBtn.disabled = state.currentPage <= 1;
    el.nextPageBtn.disabled = state.currentPage >= totalPages;
  }

  // --- Event Listeners ---
  el.headerUploadBtn.addEventListener("click", () => el.csvFileInput.click());
  el.browseFilesBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    el.csvFileInput.click();
  });
  el.dropZone.addEventListener("click", () => el.csvFileInput.click());

  el.csvFileInput.addEventListener("change", (e) => {
    if (e.target.files.length > 0) {
      uploadCsvFile(e.target.files[0]);
      e.target.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    el.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      el.dropZone.classList.remove("drag-over");
    });
  });

  el.dropZone.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      uploadCsvFile(files[0]);
    }
  });

  el.sampleBtns.forEach((btn) => {
    btn.addEventListener("click", () => loadSampleDataset(btn.dataset.sample));
  });

  el.selectAllFeaturesBtn.addEventListener("click", () => {
    el.featureCheckboxes.querySelectorAll(".feature-checkbox").forEach((cb) => {
      cb.checked = true;
    });
    updateRunButtonState();
  });

  el.clearFeaturesBtn.addEventListener("click", () => {
    el.featureCheckboxes.querySelectorAll(".feature-checkbox").forEach((cb) => {
      cb.checked = false;
    });
    updateRunButtonState();
  });

  el.contaminationRange.addEventListener("input", () => {
    el.contaminationValue.textContent = parseFloat(el.contaminationRange.value).toFixed(2);
  });

  el.estimatorsRange.addEventListener("input", () => {
    el.estimatorsValue.textContent = el.estimatorsRange.value;
  });

  el.runDetectionBtn.addEventListener("click", runAnomalyDetection);

  el.xAxisSelect.addEventListener("change", renderScatterPlot);
  el.yAxisSelect.addEventListener("change", renderScatterPlot);
  el.resetScatterBtn.addEventListener("click", renderScatterPlot);

  el.statusFilterSelect.addEventListener("change", () => {
    state.tableFilter = el.statusFilterSelect.value;
    state.currentPage = 1;
    renderResultsTable();
  });

  el.tableSearchInput.addEventListener("input", () => {
    state.tableSearch = el.tableSearchInput.value;
    state.currentPage = 1;
    renderResultsTable();
  });

  el.prevPageBtn.addEventListener("click", () => {
    if (state.currentPage > 1) {
      state.currentPage -= 1;
      renderResultsTable();
    }
  });

  el.nextPageBtn.addEventListener("click", () => {
    state.currentPage += 1;
    renderResultsTable();
  });

  el.downloadResultsBtn.addEventListener("click", () => {
    if (!state.datasetId) return;
    window.location.href = `/api/results/download?dataset_id=${encodeURIComponent(state.datasetId)}`;
  });
})();
