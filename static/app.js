"use strict";

const FORM = document.getElementById("scoreForm");
const SCORE_BTN = document.getElementById("scoreBtn");
const ERROR_MSG = document.getElementById("errorMsg");
const RESULT = document.getElementById("result");
const EMPTY = document.getElementById("resultEmpty");

const INT_FIELDS = new Set(["SeniorCitizen", "tenure"]);
const FLOAT_FIELDS = new Set(["MonthlyCharges", "TotalCharges"]);

const PRESETS = {
  high: {
    Contract: "Month-to-month",
    tenure: "1",
    MonthlyCharges: "96.35",
    TotalCharges: "96.35",
    PaymentMethod: "Electronic check",
    PaperlessBilling: "Yes",
    gender: "Female",
    SeniorCitizen: "0",
    Partner: "No",
    Dependents: "No",
    PhoneService: "Yes",
    MultipleLines: "Yes",
    InternetService: "Fiber optic",
    OnlineSecurity: "No",
    OnlineBackup: "No",
    DeviceProtection: "No",
    TechSupport: "No",
    StreamingTV: "Yes",
    StreamingMovies: "Yes",
  },
  low: {
    Contract: "Two year",
    tenure: "60",
    MonthlyCharges: "45.00",
    TotalCharges: "2700.00",
    PaymentMethod: "Credit card (automatic)",
    PaperlessBilling: "No",
    gender: "Male",
    SeniorCitizen: "0",
    Partner: "Yes",
    Dependents: "Yes",
    PhoneService: "Yes",
    MultipleLines: "No",
    InternetService: "DSL",
    OnlineSecurity: "Yes",
    OnlineBackup: "Yes",
    DeviceProtection: "Yes",
    TechSupport: "Yes",
    StreamingTV: "No",
    StreamingMovies: "No",
  },
};

function applyPreset(name) {
  const preset = PRESETS[name];
  for (const [key, value] of Object.entries(preset)) {
    const field = document.getElementById(key);
    if (field) field.value = value;
  }
  predict();
}

function readPayload() {
  const data = new FormData(FORM);
  const payload = {};
  for (const [key, raw] of data.entries()) {
    if (INT_FIELDS.has(key)) payload[key] = Number.parseInt(raw, 10);
    else if (FLOAT_FIELDS.has(key)) payload[key] = Number.parseFloat(raw);
    else payload[key] = raw;
  }
  return payload;
}

function pct(value) {
  return `${(Number(value) * 100).toFixed(1)}%`;
}

function money(value) {
  return Number(value).toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });
}

function render(data) {
  EMPTY.hidden = true;
  RESULT.hidden = false;

  document.getElementById("probValue").textContent = pct(data.churn_probability);
  const bar = document.getElementById("probBar");
  bar.style.width = `${Math.max(2, Math.min(100, data.churn_probability * 100))}%`;

  const badge = document.getElementById("riskBadge");
  badge.textContent = `${data.risk_band} risk`;
  badge.className = `badge ${data.risk_band.toLowerCase()}`;

  document.getElementById("thresholdMark").style.left = `${data.threshold * 100}%`;
  document.getElementById("thresholdNote").textContent =
    `Decision threshold: ${pct(data.threshold)} — scores at or above it are flagged for retention (P1).`;

  document.getElementById("priority").textContent = `${data.priority} · ${data.risk_band}`;
  document.getElementById("actionText").textContent = data.retention_action;
  document.getElementById("valueAtRisk").textContent = money(data.annual_value_at_risk);
  document.getElementById("modelName").textContent = data.model;
  document.getElementById("modelAuc").textContent = data.holdout_roc_auc.toFixed(4);
  document.getElementById("thresholdValue").textContent = `${data.threshold.toFixed(2)} (${pct(data.threshold)})`;

  const list = document.getElementById("driverList");
  list.innerHTML = "";
  for (const driver of data.top_global_drivers || []) {
    const li = document.createElement("li");
    const a = document.createElement("span");
    a.textContent = driver.feature;
    const b = document.createElement("span");
    b.textContent = Number(driver.importance).toFixed(4);
    li.append(a, b);
    list.append(li);
  }
}

async function predict() {
  ERROR_MSG.hidden = true;
  SCORE_BTN.disabled = true;
  SCORE_BTN.textContent = "Scoring…";
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readPayload()),
    });
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      throw new Error(detail.detail ? JSON.stringify(detail.detail) : `Request failed (${response.status})`);
    }
    render(await response.json());
  } catch (error) {
    ERROR_MSG.textContent = `Could not score this profile: ${error.message}`;
    ERROR_MSG.hidden = false;
  } finally {
    SCORE_BTN.disabled = false;
    SCORE_BTN.textContent = "Calculate churn risk";
  }
}

async function loadModelCard() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) return;
    const model = await response.json();
    document.getElementById("m-roc").textContent = Number(model.holdout.roc_auc).toFixed(3);
    const cm = model.holdout.confusion_matrix;
    const caught = cm[1][1];
    const total = cm[1][0] + cm[1][1];
    document.getElementById("m-caught").textContent = `${caught} / ${total}`;
  } catch (_) {
    /* the dashboard still works if this optional request fails */
  }
}

FORM.addEventListener("submit", (event) => {
  event.preventDefault();
  predict();
});
document.getElementById("presetHigh").addEventListener("click", () => applyPreset("high"));
document.getElementById("presetLow").addEventListener("click", () => applyPreset("low"));
loadModelCard();
