"use strict";

const classNames = ["Minor Damage", "Moderate Damage", "Severe Damage"];
const classColors = ["#2c8159", "#cb7619", "#bc483e"];
const allowedImageTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const state = {
  csrf: "",
  account: null,
  model: { ready: false, missing: [] },
  authMode: "login",
  history: [],
  lastPrediction: null,
  batchResults: [],
  analytics: [],
};

const previewUrls = new Map();
const chartPoints = { kde: [], gi: [] };
let batchCancelRequested = false;
let activeBatchController = null;

const byId = (id) => document.getElementById(id);

async function api(url, options = {}) {
  const headers = new Headers(options.headers || {});
  if (options.method && options.method !== "GET") headers.set("X-CSRF-Token", state.csrf);
  const response = await fetch(url, { ...options, headers, credentials: "same-origin" });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(body.error || `Request failed (${response.status})`);
    error.status = response.status;
    error.body = body;
    throw error;
  }
  return body;
}

function setMessage(element, message, kind = "") {
  element.textContent = message;
  element.className = `message ${kind}`.trim();
}

function setFieldError(errorKey, inputId, message) {
  const errorEl = document.querySelector(`.field-error[data-error="${errorKey}"]`);
  const inputEl = byId(inputId);
  if (errorEl) errorEl.textContent = message;
  if (inputEl) {
    if (message) inputEl.setAttribute("aria-invalid", "true");
    else inputEl.removeAttribute("aria-invalid");
  }
}

function clearAuthFieldErrors() {
  setFieldError("email", "auth-email", "");
  setFieldError("password", "auth-password", "");
  setFieldError("confirm_password", "auth-confirm-password", "");
  setFieldError("recovery-email", "recovery-email", "");
  setFieldError("new-password", "new-password", "");
  setFieldError("confirm-password", "confirm-password", "");
}

let toastTimer;
function showToast(message) {
  const toast = byId("app-toast");
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.hidden = true; }, 3600);
}

function showAuthMode(mode) {
  state.authMode = mode;
  const login = mode === "login";
  byId("auth-switch").hidden = false;
  byId("auth-form").hidden = false;
  byId("forgot-password-form").hidden = true;
  byId("new-password-form").hidden = true;
  byId("forgot-password-link").hidden = !login;
  byId("login-tab").setAttribute("aria-selected", String(login));
  byId("register-tab").setAttribute("aria-selected", String(!login));
  byId("auth-form-title").textContent = login ? "Welcome back" : "Create your account";
  byId("auth-submit").textContent = login ? "Log in" : "Create account";
  const passwordInput = byId("auth-password");
  passwordInput.autocomplete = login ? "current-password" : "new-password";
  if (login) passwordInput.removeAttribute("minlength");
  else passwordInput.setAttribute("minlength", "10");
  byId("password-help").hidden = login;
  byId("auth-confirm-field").hidden = login;
  byId("auth-confirm-password").required = !login;
  byId("auth-confirm-password").value = "";
  clearAuthFieldErrors();
  setMessage(byId("auth-message"), "");
}

function showView(name) {
  document.querySelectorAll(".view").forEach((view) => { view.hidden = view.id !== `view-${name}`; });
  document.querySelectorAll(".nav-tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.view === name));
  if (name === "history") refreshHistory();
  if (name === "account") refreshAccount();
  if (name === "spatial") refreshAnalytics();
}

function showSignedIn(account) {
  state.account = account;
  byId("auth-screen").hidden = true;
  byId("app-screen").hidden = false;
  byId("landing-nav").hidden = true;
  byId("dashboard-top-nav").hidden = false;
  byId("auth-actions").hidden = false;
  byId("account-email").textContent = account.email;
  refreshModelStatus();
  showView("predict");
  window.scrollTo(0, 0);
}

function showSignedOut() {
  state.account = null;
  byId("auth-screen").hidden = false;
  byId("app-screen").hidden = true;
  byId("landing-nav").hidden = false;
  byId("dashboard-top-nav").hidden = true;
  byId("auth-actions").hidden = true;
  state.history = [];
  window.scrollTo(0, 0);
}

function updateUploadStepCount() {
  const streetSelected = Boolean(byId("street-file").files.length);
  const satelliteSelected = Boolean(byId("satellite-file").files.length);
  const count = Number(streetSelected) + Number(satelliteSelected);
  const badge = byId("upload-step-count");
  if (badge) {
    badge.textContent = count === 2 ? "2 / 2 ready" : `${count} / 2 images`;
    badge.classList.toggle("ready", count === 2);
  }
  byId("predict-button").disabled = !state.model.ready || count < 2;
}

function refreshModelStatus() {
  const status = byId("model-status");
  const text = status.querySelector("span:last-child");
  if (state.model.ready) {
    status.className = "status-pill ready";
    text.textContent = "Swin-Tiny model ready";
    status.title = "All three trained checkpoints were found.";
  } else {
    status.className = "status-pill unavailable";
    text.textContent = "Model checkpoints needed";
    status.title = `Missing: ${(state.model.missing || []).join(", ")}`;
    byId("predict-message").textContent = "Copy the three trained Swin-Tiny .pth files into geofusion_app/instance/checkpoints, then restart the server to enable live predictions.";
  }
  updateUploadStepCount();
}

function setDropzoneFile(inputId, previewId, filenameId, clearId, file) {
  const image = byId(previewId);
  const filename = byId(filenameId);
  const clearBtn = byId(clearId);
  const dropzone = document.querySelector(`[data-dropzone="${inputId}"]`);
  const previousUrl = previewUrls.get(inputId);
  if (previousUrl) {
    URL.revokeObjectURL(previousUrl);
    previewUrls.delete(inputId);
  }
  if (!file) {
    image.hidden = true;
    image.removeAttribute("src");
    filename.textContent = "Choose an image";
    clearBtn.hidden = true;
    if (dropzone) dropzone.classList.remove("has-file");
  } else {
    const objectUrl = URL.createObjectURL(file);
    previewUrls.set(inputId, objectUrl);
    image.src = objectUrl;
    image.hidden = false;
    filename.textContent = file.name;
    clearBtn.hidden = false;
    if (dropzone) dropzone.classList.add("has-file");
  }
  updateUploadStepCount();
}

function bindImagePreview(inputId, previewId, filenameId, clearId) {
  const input = byId(inputId);
  const clearBtn = byId(clearId);
  const dropzone = document.querySelector(`[data-dropzone="${inputId}"]`);

  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    setDropzoneFile(inputId, previewId, filenameId, clearId, file || null);
  });

  clearBtn.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    input.value = "";
    setDropzoneFile(inputId, previewId, filenameId, clearId, null);
  });

  if (dropzone) {
    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.add("is-dragover");
      });
    });
    ["dragleave", "dragend"].forEach((eventName) => {
      dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        event.stopPropagation();
        dropzone.classList.remove("is-dragover");
      });
    });
    dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      event.stopPropagation();
      dropzone.classList.remove("is-dragover");
      const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
      if (!file) return;
      if (file.type && !allowedImageTypes.has(file.type)) {
        setMessage(byId("predict-message"), "Upload a JPG, PNG, or WebP image.", "error");
        return;
      }
      const transfer = new DataTransfer();
      transfer.items.add(file);
      input.files = transfer.files;
      setMessage(byId("predict-message"), "");
      setDropzoneFile(inputId, previewId, filenameId, clearId, file);
    });
  }
}

function makeBar(label, value, color) {
  const row = document.createElement("div");
  row.className = "bar-row";
  const name = document.createElement("span");
  name.textContent = label;
  const track = document.createElement("span");
  track.className = "bar-track";
  const fill = document.createElement("span");
  fill.className = "bar-fill";
  fill.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`;
  fill.style.backgroundColor = color;
  track.append(fill);
  const score = document.createElement("strong");
  score.textContent = `${(value * 100).toFixed(2)}%`;
  row.append(name, track, score);
  return row;
}

function renderPrediction(prediction) {
  byId("result-panel").hidden = false;
  byId("result-time").textContent = new Date(prediction.created_at).toLocaleString();
  byId("result-street-original").src = prediction.media.street_original;
  byId("result-street").src = prediction.media.street_enhanced;
  byId("result-satellite-original").src = prediction.media.satellite_original;
  byId("result-satellite").src = prediction.media.satellite_enhanced;
  const gradcamSection = byId("live-gradcam-section");
  const hasGradcam = Boolean(prediction.media.street_gradcam && prediction.media.satellite_gradcam);
  gradcamSection.hidden = !hasGradcam;
  if (hasGradcam) {
    byId("result-street-gradcam").src = prediction.media.street_gradcam;
    byId("result-satellite-gradcam").src = prediction.media.satellite_gradcam;
  }
  state.lastPrediction = prediction;
  byId("predicted-class").textContent = prediction.predicted_class;
  const color = classColors[prediction.predicted_class_id];
  byId("prediction-dot").style.backgroundColor = color;
  byId("prediction-banner").style.setProperty("--class-color", color);
  const probabilityBars = byId("probability-bars");
  probabilityBars.replaceChildren();
  prediction.probabilities.forEach((probability, index) => {
    probabilityBars.append(makeBar(classNames[index], probability, classColors[index]));
  });
  const reliabilityBars = byId("reliability-bars");
  reliabilityBars.replaceChildren(
    makeBar("Street", prediction.weights.street, "#3e725c"),
    makeBar("Satellite", prediction.weights.satellite, "#5d7da2"),
  );
  byId("actual-class-input").value = prediction.actual_class_id == null ? "" : String(prediction.actual_class_id);
  byId("save-actual-label").disabled = false;
  byId("actual-label-message").textContent = prediction.actual_class_id == null
    ? "Select a known actual class to include this result in your confusion matrix."
    : "Actual class saved; the confusion matrix includes this prediction.";
  refreshAnalytics();
  byId("result-panel").scrollIntoView({ behavior: "smooth", block: "start" });
}

function escapeText(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[character]);
}

function csvCell(value) {
  const text = value == null ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

function downloadCsv(filename, rows) {
  if (!rows.length) return;
  const headers = Object.keys(rows[0]);
  const content = [headers.map(csvCell).join(","), ...rows.map((row) => headers.map((key) => csvCell(row[key])).join(","))].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", content], { type: "text/csv;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url; link.download = filename; link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function predictionCsvRow(prediction, extra = {}) {
  return {
    created_at: prediction.created_at,
    image_pair: extra.image_pair || "",
    predicted_class: prediction.predicted_class,
    actual_class: prediction.actual_class_id == null ? "" : classNames[prediction.actual_class_id],
    score: prediction.confidence,
    minor_score: prediction.probabilities[0],
    moderate_score: prediction.probabilities[1],
    severe_score: prediction.probabilities[2],
    street_weight: prediction.weights.street,
    satellite_weight: prediction.weights.satellite,
    latitude: prediction.latitude ?? "",
    longitude: prediction.longitude ?? "",
    device: extra.device || "",
    status: extra.status || "complete",
    error: extra.error || "",
  };
}

function getFilteredHistory() {
  const query = byId("history-search").value.trim().toLowerCase();
  const selectedClass = byId("history-class").value;
  return state.history.filter((item) => {
    const actualName = item.actual_class_id == null ? "" : classNames[item.actual_class_id];
    const searchable = `${item.id} ${item.predicted_class} ${actualName} ${new Date(item.created_at).toLocaleString()}`.toLowerCase();
    return (!query || searchable.includes(query)) && (!selectedClass || item.predicted_class === selectedClass);
  });
}

function openHistoryItem(item) {
  showView("predict");
  renderPrediction(item);
}

function renderHistoryTable() {
  const matching = getFilteredHistory();
  const body = byId("history-body");
  body.replaceChildren();
  matching.forEach((item) => {
    const tr = document.createElement("tr");
    tr.className = "history-row";
    tr.addEventListener("click", () => openHistoryItem(item));

    const date = document.createElement("td");
    date.textContent = new Date(item.created_at).toLocaleString();

    const damage = document.createElement("td");
    damage.className = "damage-cell";
    const dot = document.createElement("i");
    dot.className = "class-dot";
    dot.style.backgroundColor = classColors[item.predicted_class_id];
    damage.append(dot, document.createTextNode(item.predicted_class));

    const confidence = document.createElement("td");
    confidence.textContent = `${(item.confidence * 100).toFixed(2)}%`;

    const actual = document.createElement("td");
    const pill = document.createElement("span");
    pill.className = item.actual_class_id == null ? "label-pill" : "label-pill labeled";
    pill.textContent = item.actual_class_id == null ? "Unlabeled" : classNames[item.actual_class_id];
    actual.append(pill);

    const images = document.createElement("td");
    images.className = "thumb-cell";
    [item.media.street_original, item.media.satellite_original].forEach((source) => {
      const image = document.createElement("img");
      image.src = source;
      image.alt = "Prediction input";
      image.loading = "lazy";
      images.append(image);
    });

    const action = document.createElement("td");
    const viewBtn = document.createElement("button");
    viewBtn.type = "button";
    viewBtn.className = "button quiet small";
    viewBtn.textContent = "View result";
    viewBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      openHistoryItem(item);
    });
    action.append(viewBtn);

    tr.append(date, damage, confidence, actual, images, action);
    body.append(tr);
  });
  byId("history-visible-count").textContent = `${matching.length} of ${state.history.length} shown`;
  byId("history-empty").hidden = state.history.length > 0;
  byId("history-filter-empty").hidden = state.history.length === 0 || matching.length > 0;
  byId("history-table").hidden = matching.length === 0;
  byId("history-csv-button").disabled = matching.length === 0;
}

function downloadHistoryCsv() {
  const rows = getFilteredHistory().map((item) => predictionCsvRow(item, { status: "saved" }));
  downloadCsv("geofusion_prediction_history.csv", rows);
}

async function imageUrlAsData(url) {
  const response = await fetch(url, { credentials: "same-origin" });
  if (!response.ok) throw new Error("Could not load an image for the report.");
  const blob = await response.blob();
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function printPredictionReport() {
  const prediction = state.lastPrediction;
  if (!prediction) return;
  const reportWindow = window.open("", "_blank");
  if (!reportWindow) {
    setMessage(byId("predict-message"), "Allow pop-ups to open the printable report.", "error");
    return;
  }
  const button = byId("print-report-button");
  button.disabled = true;
  try {
    const hasGradcam = Boolean(prediction.media.street_gradcam && prediction.media.satellite_gradcam);
    const [streetOriginal, streetEnhanced, satelliteOriginal, satelliteEnhanced, streetGradcam, satelliteGradcam] = await Promise.all([
      imageUrlAsData(prediction.media.street_original),
      imageUrlAsData(prediction.media.street_enhanced),
      imageUrlAsData(prediction.media.satellite_original),
      imageUrlAsData(prediction.media.satellite_enhanced),
      hasGradcam ? imageUrlAsData(prediction.media.street_gradcam) : Promise.resolve(""),
      hasGradcam ? imageUrlAsData(prediction.media.satellite_gradcam) : Promise.resolve(""),
    ]);
    const scoreRows = prediction.probabilities.map((score, index) => `<tr><td>${escapeText(classNames[index])}</td><td>${(score * 100).toFixed(2)}%</td></tr>`).join("");
    const actualText = prediction.actual_class_id == null ? "" : `<br>Actual damage class: ${escapeText(classNames[prediction.actual_class_id])}`;
    const coordsText = prediction.latitude != null && prediction.longitude != null
      ? `<br>Coordinates: ${Number(prediction.latitude).toFixed(5)}, ${Number(prediction.longitude).toFixed(5)}`
      : "";
    const gradcamHtml = hasGradcam
      ? `<h2>Grad-CAM explanations</h2><div class="image-pair"><figure><figcaption>Street-level Grad-CAM</figcaption><img src="${streetGradcam}"></figure><figure><figcaption>Satellite Grad-CAM</figcaption><img src="${satelliteGradcam}"></figure></div>`
      : "";
    const reportHtml = `<!doctype html><html><head><meta charset="utf-8"><title>Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images | Prediction report</title><style>
      body{font:15px/1.5 Arial,sans-serif;color:#202a2d;margin:32px}h1,h2{color:#173d32}header{display:flex;justify-content:space-between;gap:20px;align-items:start;border-bottom:1px solid #ccd5cf;padding-bottom:16px}.summary{padding:18px;background:#e8f1e9;border-left:4px solid #256b4b;margin-top:16px}.image-grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.image-pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}img{width:100%;height:210px;object-fit:contain;background:#18221f}figcaption{font-size:12px;color:#5b676a;margin-bottom:5px}figure{margin:0}table{border-collapse:collapse;width:100%;margin:14px 0}td,th{text-align:left;padding:9px;border-bottom:1px solid #d8ddd7}.note{font-size:12px;color:#5b676a}@media print{button{display:none}body{margin:16mm}.image-grid,.image-pair{break-inside:avoid}}</style></head><body>
      <header><div><h1>Multimodal Disaster Damage Assessment Using Satellite and Street-Level Images</h1><p>GeoFusion · Adaptive Swin-Tiny · CVIAN research demonstration</p></div><p>${escapeText(new Date(prediction.created_at).toLocaleString())}</p></header>
      <section class="summary"><strong>Predicted class: ${escapeText(prediction.predicted_class)}</strong><br>Top model score: ${(prediction.confidence * 100).toFixed(2)}%${actualText}${coordsText}</section>
      <h2>Image enhancement</h2><div class="image-grid"><section><h3>Street-level image</h3><div class="image-pair"><figure><figcaption>Original</figcaption><img src="${streetOriginal}"></figure><figure><figcaption>CLAHE enhanced</figcaption><img src="${streetEnhanced}"></figure></div></section><section><h3>Satellite image</h3><div class="image-pair"><figure><figcaption>Original</figcaption><img src="${satelliteOriginal}"></figure><figure><figcaption>CLAHE enhanced</figcaption><img src="${satelliteEnhanced}"></figure></div></section></div>
      ${gradcamHtml}
      <h2>Class scores</h2><table><thead><tr><th>Damage class</th><th>Score</th></tr></thead><tbody>${scoreRows}</tbody></table>
      <h2>Image contribution</h2><p>Street ${(prediction.weights.street * 100).toFixed(2)}% · Satellite ${(prediction.weights.satellite * 100).toFixed(2)}%</p>
      <p class="note">Model scores and image weights describe model behavior. They do not confirm damage on the ground and are not calibrated measures of certainty.</p>
      <button onclick="window.print()">Print / Save as PDF</button></body></html>`;
    reportWindow.document.open();
    reportWindow.document.write(reportHtml);
    reportWindow.document.close();
  } catch (error) {
    reportWindow.close();
    setMessage(byId("predict-message"), error.message, "error");
  } finally {
    button.disabled = false;
  }
}

function fileStem(file) { return file.name.replace(/\.[^.]+$/, "").trim().toLowerCase(); }

function parseCsvRows(text) {
  const rows = []; let row = []; let value = ""; let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (quoted) {
      if (char === '"' && text[index + 1] === '"') { value += '"'; index += 1; }
      else if (char === '"') quoted = false;
      else value += char;
    } else if (char === '"' && value.length === 0) quoted = true;
    else if (char === ",") { row.push(value.trim()); value = ""; }
    else if (char === "\n" || char === "\r") {
      if (char === "\r" && text[index + 1] === "\n") index += 1;
      row.push(value.trim()); value = "";
      if (row.some((cell) => cell !== "")) rows.push(row);
      row = [];
    } else value += char;
  }
  row.push(value.trim());
  if (row.some((cell) => cell !== "")) rows.push(row);
  return rows;
}

async function loadBatchMetadata(pairs) {
  const file = byId("batch-metadata-file").files[0];
  if (!file) return { metadata: new Map(), error: "Upload the metadata CSV for batch spatial analysis. It supplies coordinates for KDE and Gi*." };
  const rows = parseCsvRows(await file.text());
  if (rows.length < 2) return { metadata: new Map(), error: "The metadata CSV needs a header row and at least one data row." };
  const headers = rows[0].map((header) => header.replace(/^\uFEFF/, "").trim().toLowerCase());
  const required = ["image_id", "latitude", "longitude"];
  const missing = required.filter((header) => !headers.includes(header));
  if (missing.length) return { metadata: new Map(), error: `Metadata CSV is missing required column${missing.length > 1 ? "s" : ""}: ${missing.join(", ")}.` };
  const index = Object.fromEntries(headers.map((header, column) => [header, column]));
  const actualClassColumn = ["actual_class", "actual_name", "class_name"].find((header) => headers.includes(header));
  const classIds = new Map([["minor damage", 0], ["moderate damage", 1], ["severe damage", 2]]);
  const metadata = new Map();
  for (const cells of rows.slice(1)) {
    const key = (cells[index.image_id] || "").replace(/\.[^.]+$/, "").trim().toLowerCase();
    if (!key) continue;
    if (metadata.has(key)) return { metadata, error: `Duplicate image_id in metadata CSV: ${key}` };
    const latitude = Number(cells[index.latitude]); const longitude = Number(cells[index.longitude]);
    if (!Number.isFinite(latitude) || !Number.isFinite(longitude) || latitude < -90 || latitude > 90 || longitude < -180 || longitude > 180) {
      return { metadata, error: `Invalid latitude/longitude for image_id ${key}. Use decimal degrees.` };
    }
    const rawClass = actualClassColumn == null ? "" : (cells[index[actualClassColumn]] || "").trim().toLowerCase();
    const actualClassId = rawClass ? classIds.get(rawClass) : null;
    if (rawClass && actualClassId == null) return { metadata, error: `Unknown actual_class for ${key}. Use Minor Damage, Moderate Damage, or Severe Damage.` };
    metadata.set(key, { latitude, longitude, actualClassId });
  }
  const missingRows = pairs.filter((pair) => !metadata.has(pair.name.toLowerCase())).map((pair) => pair.name);
  if (missingRows.length) return { metadata, error: `No metadata row found for: ${missingRows.slice(0, 4).join(", ")}${missingRows.length > 4 ? ` and ${missingRows.length - 4} more` : ""}. Match image_id to each filename stem.` };
  return { metadata, error: "" };
}

function downloadMetadataTemplate() {
  const blob = new Blob(["image_id,latitude,longitude,actual_class\r\n"], { type: "text/csv;charset=utf-8" });
  const url = URL.createObjectURL(blob); const link = document.createElement("a");
  link.href = url; link.download = "geofusion_spatial_metadata_template.csv"; link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function getBatchPairs() {
  const streetFiles = [...byId("batch-street-files").files];
  const satelliteFiles = [...byId("batch-satellite-files").files];
  const status = byId("batch-pair-status");
  const streetByName = new Map(); const satelliteByName = new Map();
  for (const file of streetFiles) {
    const key = fileStem(file);
    if (streetByName.has(key)) return { pairs: [], error: `Duplicate street filename: ${file.name}` };
    streetByName.set(key, file);
  }
  for (const file of satelliteFiles) {
    const key = fileStem(file);
    if (satelliteByName.has(key)) return { pairs: [], error: `Duplicate satellite filename: ${file.name}` };
    satelliteByName.set(key, file);
  }
  const pairs = [...streetByName.entries()].filter(([key]) => satelliteByName.has(key)).map(([key, street]) => ({
    name: street.name.replace(/\.[^.]+$/, ""), street, satellite: satelliteByName.get(key),
  }));
  const unmatched = streetFiles.length + satelliteFiles.length - pairs.length * 2;
  if (!streetFiles.length || !satelliteFiles.length) {
    status.textContent = "Select both sets of images to match pairs by filename.";
  } else if (unmatched > 0) {
    status.textContent = `${pairs.length} matching pair${pairs.length === 1 ? "" : "s"}; ${unmatched} unmatched file${unmatched === 1 ? "" : "s"}.`;
  } else {
    status.textContent = `${pairs.length} image pair${pairs.length === 1 ? "" : "s"} ready.`;
  }
  if (pairs.length > 20) return { pairs: [], error: "Run up to 20 image pairs at a time." };
  return { pairs, error: "" };
}

function updateBatchSelection() {
  const result = getBatchPairs();
  const hasMetadata = byId("batch-metadata-file").files.length > 0;
  byId("batch-run-button").disabled = !state.model.ready || result.pairs.length === 0 || Boolean(result.error) || !hasMetadata;
  if (result.error) setMessage(byId("batch-message"), result.error, "error");
  else if (result.pairs.length && !hasMetadata) setMessage(byId("batch-message"), "Add the CSV with latitude and longitude for every selected image pair before running this spatial batch.");
  else setMessage(byId("batch-message"), "");
}

function renderBatchRows() {
  const body = byId("batch-results-body"); body.replaceChildren();
  for (const item of state.batchResults) {
    const row = document.createElement("tr");
    const actual = item.actualClassId == null ? "Not supplied" : classNames[item.actualClassId];
    const coords = item.latitude == null ? "—" : `${item.latitude.toFixed(5)}, ${item.longitude.toFixed(5)}`;
    for (const value of [item.name, item.prediction?.predicted_class || "—", actual, coords, item.error ? "Failed" : "Saved"]) {
      const cell = document.createElement("td"); cell.textContent = value; row.append(cell);
    }
    const gradcamCell = document.createElement("td");
    const media = item.prediction?.media;
    if (media?.street_gradcam && media?.satellite_gradcam) {
      const details = document.createElement("details"); details.className = "batch-gradcam-details";
      const summary = document.createElement("summary"); summary.textContent = "View Grad-CAM"; details.append(summary);
      const pair = document.createElement("div"); pair.className = "batch-gradcam-pair";
      [["Street-level", media.street_gradcam], ["Satellite", media.satellite_gradcam]].forEach(([label, source]) => {
        const figure = document.createElement("figure");
        const caption = document.createElement("figcaption"); caption.textContent = label;
        const image = document.createElement("img"); image.src = source; image.alt = `${label} Grad-CAM for ${item.name}`; image.loading = "lazy";
        figure.append(caption, image); pair.append(figure);
      });
      details.append(pair); gradcamCell.append(details);
    } else {
      gradcamCell.textContent = item.prediction ? "Unavailable" : "—";
    }
    row.append(gradcamCell);
    body.append(row);
  }
  byId("batch-results-wrap").hidden = state.batchResults.length === 0;
  byId("batch-csv-button").disabled = !state.batchResults.some((item) => item.prediction);
}

function updateBatchProgress(completed, total, label) {
  const pct = total ? Math.round((completed / total) * 100) : 0;
  byId("batch-progress-label").textContent = label;
  byId("batch-progress-pct").textContent = `${pct}%`;
  byId("batch-progress-fill").style.width = `${pct}%`;
}

async function runBatchPredictions() {
  const { pairs, error } = getBatchPairs();
  if (error || !pairs.length) { setMessage(byId("batch-message"), error || "No matching image pairs were found.", "error"); return; }
  const { metadata, error: metadataError } = await loadBatchMetadata(pairs);
  if (metadataError) { setMessage(byId("batch-message"), metadataError, "error"); return; }

  const runButton = byId("batch-run-button");
  const cancelButton = byId("batch-cancel-button");
  const progressWrap = byId("batch-progress-wrap");
  runButton.disabled = true;
  cancelButton.hidden = false;
  cancelButton.disabled = false;
  progressWrap.hidden = false;
  batchCancelRequested = false;

  state.batchResults = [];
  renderBatchRows();
  updateBatchProgress(0, pairs.length, `Starting batch of ${pairs.length} pairs…`);

  for (let index = 0; index < pairs.length; index += 1) {
    if (batchCancelRequested) break;
    const pair = pairs[index];
    updateBatchProgress(index, pairs.length, `Predicting pair ${index + 1} of ${pairs.length}: ${pair.name}`);
    setMessage(byId("batch-message"), `Predicting pair ${index + 1} of ${pairs.length}: ${pair.name}`);
    const form = new FormData();
    form.append("street_image", pair.street);
    form.append("satellite_image", pair.satellite);
    const rowMetadata = metadata.get(pair.name.toLowerCase());
    if (rowMetadata) { form.append("latitude", String(rowMetadata.latitude)); form.append("longitude", String(rowMetadata.longitude)); }
    activeBatchController = new AbortController();
    try {
      const response = await api("/api/predict", { method: "POST", body: form, signal: activeBatchController.signal });
      let prediction = response.prediction;
      if (rowMetadata?.actualClassId != null && !batchCancelRequested) {
        const labelResponse = await api(`/api/predictions/${encodeURIComponent(prediction.id)}/label`, {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ actual_class_id: rowMetadata.actualClassId }),
          signal: activeBatchController.signal,
        });
        prediction = labelResponse.prediction;
      }
      state.batchResults.push({ name: pair.name, prediction, device: response.device, error: "", ...rowMetadata });
    } catch (requestError) {
      if (requestError.name === "AbortError") break;
      state.batchResults.push({ name: pair.name, prediction: null, device: "", error: requestError.message, ...rowMetadata });
      if (requestError.status === 401) { showSignedOut(); break; }
    } finally {
      activeBatchController = null;
    }
    renderBatchRows();
    updateBatchProgress(index + 1, pairs.length, `Processed ${index + 1} of ${pairs.length} pairs`);
  }

  const completed = state.batchResults.filter((item) => item.prediction).length;
  if (batchCancelRequested) {
    updateBatchProgress(completed, pairs.length, `Batch cancelled after ${completed} of ${pairs.length} pairs`);
    setMessage(byId("batch-message"), `Batch cancelled. ${completed} of ${pairs.length} predictions were saved.`, "error");
  } else {
    updateBatchProgress(pairs.length, pairs.length, `Batch complete: ${completed} of ${pairs.length} saved`);
    setMessage(byId("batch-message"), `Batch complete: ${completed} of ${pairs.length} predictions saved.`, completed ? "success" : "error");
  }
  cancelButton.hidden = true;
  runButton.disabled = false;
  if (state.account) {
    refreshAccountSummary();
    if (!byId("view-history").hidden) refreshHistory();
    await refreshAnalytics();
  }
}

function downloadBatchCsv() {
  const rows = state.batchResults.map((item) => item.prediction
    ? { ...predictionCsvRow(item.prediction, { image_pair: item.name, device: item.device }), latitude: item.latitude ?? "", longitude: item.longitude ?? "", actual_class: item.actualClassId == null ? "" : classNames[item.actualClassId] }
    : { created_at: "", image_pair: item.name, predicted_class: "", actual_class: item.actualClassId == null ? "" : classNames[item.actualClassId], score: "", minor_score: "", moderate_score: "", severe_score: "", street_weight: "", satellite_weight: "", latitude: item.latitude ?? "", longitude: item.longitude ?? "", device: "", status: "failed", error: item.error });
  downloadCsv("geofusion_batch_predictions.csv", rows);
}

function prepareCanvas(canvas, logicalWidth = 720, logicalHeight = 420) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(logicalWidth * dpr);
  canvas.height = Math.round(logicalHeight * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, width: logicalWidth, height: logicalHeight };
}

function analyticsCoordinates(points) {
  const valid = points.filter((point) => Number.isFinite(Number(point.latitude)) && Number.isFinite(Number(point.longitude)));
  if (!valid.length) return { items: [], centerLatitude: 0, metersPerDegreeLon: 111320 };
  const centerLatitude = valid.reduce((sum, point) => sum + Number(point.latitude), 0) / valid.length;
  const metersPerDegreeLon = 111320 * Math.cos(centerLatitude * Math.PI / 180);
  const items = valid.map((point) => ({
    ...point,
    x: Number(point.longitude) * metersPerDegreeLon,
    y: Number(point.latitude) * 111320,
    classId: Number(point.predicted_class_id),
  }));
  return { items, centerLatitude, metersPerDegreeLon };
}

function canvasFrame(canvas, geo, title) {
  const { ctx: context, width, height } = prepareCanvas(canvas, 760, 480);
  const points = geo.items;
  context.clearRect(0, 0, width, height);
  context.fillStyle = "#fbfcfa";
  context.fillRect(0, 0, width, height);
  const pad = { left: 74, right: 24, top: 36, bottom: 54 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  context.fillStyle = "#3c4a45";
  context.font = "600 13.5px system-ui, sans-serif";
  context.textAlign = "center";
  context.fillText("Longitude", pad.left + innerW / 2, height - 10);
  context.save();
  context.translate(16, pad.top + innerH / 2);
  context.rotate(-Math.PI / 2);
  context.fillText("Latitude", 0, 0);
  context.restore();
  context.textAlign = "left";
  context.fillStyle = "#173d32";
  context.font = "700 15px system-ui, sans-serif";
  context.fillText(title, pad.left, 22);

  if (!points.length) return null;

  const rawMinX = Math.min(...points.map((p) => p.x));
  const rawMaxX = Math.max(...points.map((p) => p.x));
  const rawMinY = Math.min(...points.map((p) => p.y));
  const rawMaxY = Math.max(...points.map((p) => p.y));
  const spanX = Math.max(rawMaxX - rawMinX, 100);
  const spanY = Math.max(rawMaxY - rawMinY, 100);
  const padFrac = 0.06;
  const minX = rawMinX - spanX * padFrac;
  const maxX = rawMinX + spanX * (1 + padFrac);
  const minY = rawMinY - spanY * padFrac;
  const maxY = rawMinY + spanY * (1 + padFrac);
  const boxW = maxX - minX;
  const boxH = maxY - minY;

  const scale = Math.min(innerW / boxW, innerH / boxH);
  const plotW = boxW * scale;
  const plotH = boxH * scale;
  const plotLeft = pad.left + (innerW - plotW) / 2;
  const plotTop = pad.top + (innerH - plotH) / 2;

  const project = (point) => ({
    x: plotLeft + (point.x - minX) * scale,
    y: plotTop + (maxY - point.y) * scale,
  });

  context.fillStyle = "#ffffff";
  context.fillRect(plotLeft, plotTop, plotW, plotH);

  context.strokeStyle = "#e2e7e2";
  context.lineWidth = 1;
  context.fillStyle = "#3c4a45";
  context.font = "12.5px system-ui, sans-serif";

  for (let step = 0; step <= 4; step += 1) {
    const t = step / 4;
    const gx = plotLeft + plotW * t;
    const gy = plotTop + plotH * t;
    context.beginPath();
    context.moveTo(gx, plotTop);
    context.lineTo(gx, plotTop + plotH);
    context.stroke();
    context.beginPath();
    context.moveTo(plotLeft, gy);
    context.lineTo(plotLeft + plotW, gy);
    context.stroke();

    const lonDeg = (minX + boxW * t) / (geo.metersPerDegreeLon || 111320);
    const latDeg = (maxY - boxH * t) / 111320;
    context.textAlign = "center";
    context.fillText(lonDeg.toFixed(3), gx, height - 30);
    context.textAlign = "right";
    context.fillText(latDeg.toFixed(3), pad.left - 10, gy + 4);
  }

  context.strokeStyle = "#b8c4bc";
  context.lineWidth = 1.25;
  context.strokeRect(plotLeft, plotTop, plotW, plotH);

  return {
    context,
    project,
    points,
    width,
    height,
    bounds: { minX, maxX, minY, maxY, boxW, boxH, plotLeft, plotTop, plotW, plotH },
  };
}

function paintSevereDensity(frame, points, grid = 52, opacity = 0.72) {
  const severe = points.filter((point) => point.classId === 2);
  if (!severe.length) return;
  const { context, bounds } = frame;
  const { minX, maxY, boxW, boxH, plotLeft, plotTop, plotW, plotH } = bounds;
  const rows = Math.max(16, Math.round(grid * (plotH / Math.max(plotW, 1))));
  const cellW = plotW / grid;
  const cellH = plotH / rows;
  const bandwidth = Math.max(400, Math.min(1800, Math.max(boxW, boxH) / 18));
  const raw = [];
  let peak = 0;

  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < grid; col += 1) {
      const x = minX + ((col + 0.5) / grid) * boxW;
      const y = maxY - ((row + 0.5) / rows) * boxH;
      let value = 0;
      for (const point of severe) {
        const dx = x - point.x;
        const dy = y - point.y;
        value += Math.exp(-(dx * dx + dy * dy) / (2 * bandwidth * bandwidth));
      }
      raw.push({ row, col, value });
      peak = Math.max(peak, value);
    }
  }

  for (const cell of raw) {
    const ratio = peak ? cell.value / peak : 0;
    if (ratio < 0.035) continue;
    const color = ratio > 0.7 ? [218, 58, 41] : ratio > 0.4 ? [255, 177, 42] : [61, 194, 100];
    const alpha = Math.max(0, Math.min(opacity, ratio * opacity));
    context.fillStyle = `rgba(${color.join(",")},${alpha})`;
    context.fillRect(plotLeft + cell.col * cellW, plotTop + cell.row * cellH, cellW + 0.8, cellH + 0.8);
  }
}

function updateConfusionMatrix(records) {
  const labeled = records.filter((record) => record.actual_class_id != null);
  const canvas = byId("live-confusion-matrix");
  const empty = byId("confusion-empty");
  empty.hidden = labeled.length > 0;
  canvas.hidden = labeled.length === 0;
  if (!labeled.length) return;
  const matrix = Array.from({ length: 3 }, () => [0, 0, 0]);
  labeled.forEach((record) => { matrix[Number(record.actual_class_id)][Number(record.predicted_class_id)] += 1; });
  const { ctx, width: cw, height: ch } = prepareCanvas(canvas, 760, 480);
  ctx.clearRect(0, 0, cw, ch);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, cw, ch);
  const cellW = 148;
  const cellH = 116;
  const left = 160;
  const top = 74;
  const max = Math.max(1, ...matrix.flat());
  ctx.font = "700 15px system-ui, sans-serif";
  ctx.fillStyle = "#173d32";
  ctx.textAlign = "center";
  ctx.fillText("Predicted class", left + cellW * 1.5, 28);
  ctx.save();
  ctx.translate(30, top + cellH * 1.5);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Actual class", 0, 0);
  ctx.restore();

  classNames.forEach((name, index) => {
    const shortName = name.replace(" Damage", "");
    ctx.font = "600 14px system-ui, sans-serif";
    ctx.fillStyle = "#3c4a45";
    ctx.textAlign = "center";
    ctx.fillText(shortName, left + cellW * (index + 0.5), top - 16);
    ctx.textAlign = "right";
    ctx.fillText(shortName, left - 18, top + cellH * (index + 0.54));
    ctx.textAlign = "center";
    matrix[index].forEach((value, col) => {
      const intensity = value / max;
      const shade = Math.round(238 - intensity * 162);
      ctx.fillStyle = `rgb(${shade - 20},${shade},${Math.min(255, shade + 24)})`;
      ctx.fillRect(left + col * cellW, top + index * cellH, cellW - 6, cellH - 6);
      ctx.fillStyle = intensity > 0.45 ? "#fff" : "#1f2e29";
      ctx.font = "700 26px system-ui, sans-serif";
      ctx.fillText(String(value), left + col * cellW + (cellW - 6) / 2, top + index * cellH + (cellH - 6) / 2 + 9);
    });
  });
}

function updateLiveEvaluation(records) {
  const labeled = records.filter((record) => record.actual_class_id != null);
  const empty = byId("live-evaluation-empty");
  const results = byId("live-evaluation-results");
  empty.hidden = labeled.length > 0;
  results.hidden = labeled.length === 0;
  if (!labeled.length) return;

  const matrix = Array.from({ length: 3 }, () => [0, 0, 0]);
  labeled.forEach((record) => {
    const actual = Number(record.actual_class_id);
    const predicted = Number(record.predicted_class_id);
    if (actual >= 0 && actual < 3 && predicted >= 0 && predicted < 3) matrix[actual][predicted] += 1;
  });
  const total = matrix.flat().reduce((sum, count) => sum + count, 0);
  const classMetrics = matrix.map((row, classId) => {
    const tp = row[classId];
    const support = row.reduce((sum, count) => sum + count, 0);
    const predictedCount = matrix.reduce((sum, actualRow) => sum + actualRow[classId], 0);
    const precision = predictedCount ? tp / predictedCount : 0;
    const recall = support ? tp / support : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    return { name: classNames[classId], precision, recall, f1, support };
  });
  const average = (key) => classMetrics.reduce((sum, metric) => sum + metric[key], 0) / classMetrics.length;
  const accuracy = total ? matrix.reduce((sum, row, index) => sum + row[index], 0) / total : 0;
  const percent = (value) => `${(value * 100).toFixed(2)}%`;

  byId("live-labeled-count").textContent = String(total);
  byId("live-accuracy").textContent = percent(accuracy);
  byId("live-precision").textContent = percent(average("precision"));
  byId("live-recall").textContent = percent(average("recall"));
  byId("live-macro-f1").textContent = percent(average("f1"));

  const body = byId("live-report-body");
  body.replaceChildren();
  const rows = [...classMetrics, {
    name: "Macro average", precision: average("precision"), recall: average("recall"),
    f1: average("f1"), support: total,
  }];
  rows.forEach((metric) => {
    const row = document.createElement("tr");
    [metric.name, percent(metric.precision), percent(metric.recall), percent(metric.f1), String(metric.support)]
      .forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      });
    if (metric.name === "Macro average") row.className = "macro-average-row";
    body.append(row);
  });
}

function drawKde(points) {
  const canvas = byId("live-kde");
  const empty = byId("kde-empty");
  const severe = points.filter((point) => Number(point.predicted_class_id) === 2);
  const geo = analyticsCoordinates(points);
  const available = geo.items.length >= 3 && severe.length > 0;
  empty.hidden = available;
  canvas.hidden = !available;
  chartPoints.kde = [];
  if (!available) return;
  const frame = canvasFrame(canvas, geo, "Predicted severe-damage KDE");
  paintSevereDensity(frame, geo.items, 56, 0.72);
  const ctx = frame.context;
  for (const point of geo.items) {
    const { x, y } = frame.project(point);
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, Math.PI * 2);
    ctx.fillStyle = classColors[point.classId] || "#1d2924";
    ctx.fill();
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.25;
    ctx.stroke();
    if (state.lastPrediction && point.id === state.lastPrediction.id) {
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, Math.PI * 2);
      ctx.strokeStyle = "#14231c";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    chartPoints.kde.push({
      px: x,
      py: y,
      text: `${classNames[point.classId]} (${(Number(point.confidence) * 100).toFixed(1)}%)\nLat ${Number(point.latitude).toFixed(4)}, Lon ${Number(point.longitude).toFixed(4)}`,
    });
  }
}

function giCategories(points) {
  const n = points.length;
  if (n < 20) return null;
  const centerLat = points.reduce((sum, point) => sum + Number(point.latitude), 0) / n;
  const lonScale = 111320 * Math.cos(centerLat * Math.PI / 180);
  const xy = points.map((point) => ({ x: Number(point.longitude) * lonScale, y: Number(point.latitude) * 111320, severe: Number(point.predicted_class_id) === 2 ? 1 : 0 }));
  const mean = xy.reduce((sum, point) => sum + point.severe, 0) / n;
  const sd = Math.sqrt(xy.reduce((sum, point) => sum + (point.severe - mean) ** 2, 0) / n);
  if (!sd) return null;
  const scored = xy.map((point, index) => {
    const neighbors = xy.filter((other) => Math.hypot(other.x - point.x, other.y - point.y) <= 1500);
    const weight = neighbors.length;
    const localSum = neighbors.reduce((sum, other) => sum + other.severe, 0);
    const denominator = sd * Math.sqrt((n * weight - weight * weight) / Math.max(1, n - 1));
    const z = denominator ? (localSum - mean * weight) / denominator : 0;
    const absolute = Math.abs(z);
    const t = 1 / (1 + 0.2316419 * absolute);
    const density = 0.3989423 * Math.exp(-0.5 * absolute * absolute);
    const tail = density * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
    return { ...points[index], z, p: Math.min(1, 2 * tail) };
  });
  const ordered = scored.map((point, index) => ({ index, p: point.p })).sort((a, b) => a.p - b.p);
  let fdrLimit = -1;
  ordered.forEach((entry, rank) => { if (entry.p <= 0.05 * (rank + 1) / n) fdrLimit = rank; });
  const fdrCutoff = fdrLimit < 0 ? -1 : ordered[fdrLimit].p;
  return scored.map((point) => ({
    ...point,
    category: point.p > fdrCutoff || fdrCutoff < 0
      ? "Not significant"
      : point.z > 0 ? "Hotspot (FDR 5%)" : "Coldspot (FDR 5%)",
  }));
}

function drawGi(points) {
  const canvas = byId("live-gi");
  const empty = byId("gi-empty");
  const geo = analyticsCoordinates(points);
  const categories = giCategories(points);
  const available = Boolean(categories && geo.items.length >= 20);
  empty.hidden = available;
  canvas.hidden = !available;
  chartPoints.gi = [];
  if (!available) return;
  const byIdMap = new Map(categories.map((point) => [point.id, point]));
  const frame = canvasFrame(canvas, geo, "Local Gi* severe-prediction categories");
  const colors = { "Hotspot (FDR 5%)": "#c93d3d", "Coldspot (FDR 5%)": "#3867c8", "Not significant": "#b8beb9" };
  for (const point of geo.items) {
    const entry = byIdMap.get(point.id);
    const { x, y } = frame.project(point);
    const category = entry?.category || "Not significant";
    frame.context.beginPath();
    frame.context.arc(x, y, 6, 0, Math.PI * 2);
    frame.context.fillStyle = colors[category];
    frame.context.fill();
    frame.context.strokeStyle = "#ffffff";
    frame.context.lineWidth = 1;
    frame.context.stroke();
    if (state.lastPrediction && point.id === state.lastPrediction.id) {
      frame.context.beginPath();
      frame.context.arc(x, y, 10, 0, Math.PI * 2);
      frame.context.strokeStyle = "#14231c";
      frame.context.lineWidth = 2;
      frame.context.stroke();
    }
    chartPoints.gi.push({
      px: x,
      py: y,
      text: `${category}\nz = ${entry ? entry.z.toFixed(2) : "—"}, p = ${entry ? entry.p.toFixed(4) : "—"}\n${classNames[point.classId]} · Lat ${Number(point.latitude).toFixed(4)}, Lon ${Number(point.longitude).toFixed(4)}`,
    });
  }
}

function bindCanvasTooltip(canvasId, tooltipId, storeKey) {
  const canvas = byId(canvasId);
  const tooltip = byId(tooltipId);
  if (!canvas || !tooltip) return;
  canvas.addEventListener("mousemove", (event) => {
    const items = chartPoints[storeKey];
    if (!items || !items.length || canvas.hidden) { tooltip.hidden = true; return; }
    const rect = canvas.getBoundingClientRect();
    const scaleX = 760 / Math.max(rect.width, 1);
    const scaleY = 480 / Math.max(rect.height, 1);
    const mx = (event.clientX - rect.left) * scaleX;
    const my = (event.clientY - rect.top) * scaleY;
    let nearest = null;
    let bestDist = 14;
    for (const item of items) {
      const dist = Math.hypot(item.px - mx, item.py - my);
      if (dist < bestDist) { bestDist = dist; nearest = item; }
    }
    if (!nearest) { tooltip.hidden = true; return; }
    tooltip.textContent = nearest.text;
    tooltip.hidden = false;
    const relX = event.clientX - rect.left;
    const relY = event.clientY - rect.top;
    const left = Math.min(Math.max(8, relX + 12), Math.max(8, rect.width - tooltip.offsetWidth - 8));
    const top = relY > tooltip.offsetHeight + 16 ? relY - tooltip.offsetHeight - 10 : relY + 14;
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  });
  canvas.addEventListener("mouseleave", () => { tooltip.hidden = true; });
}

function renderResultAnalyticsPreviews() {
  if (!state.lastPrediction || byId("result-panel").hidden) return;
  const previews = [
    ["live-confusion-matrix", "result-confusion-preview", "result-confusion-empty", "No labeled predictions yet. Save the known actual class above to build this matrix."],
    ["live-kde", "result-kde-preview", "result-kde-empty", "KDE needs at least 3 geolocated predictions, including a predicted severe case."],
    ["live-gi", "result-gi-preview", "result-gi-empty", "Gi* needs at least 20 geolocated predictions and variation in predicted severity."],
  ];
  for (const [sourceId, imageId, emptyId, emptyText] of previews) {
    const source = byId(sourceId); const image = byId(imageId); const empty = byId(emptyId);
    const available = !source.hidden;
    image.hidden = !available; empty.hidden = available; empty.textContent = emptyText;
    if (available) image.src = source.toDataURL("image/png");
  }
}

function updateSpatialReadiness(geolocated) {
  const severe = geolocated.filter((point) => Number(point.predicted_class_id) === 2).length;
  const labeled = state.analytics.filter((point) => point.actual_class_id != null).length;
  const kdeReady = geolocated.length >= 3 && severe > 0;
  const giReady = geolocated.length >= 20 && severe > 0 && severe < geolocated.length;
  byId("spatial-readiness-text").textContent = `Account totals: ${geolocated.length} geolocated predictions, ${severe} predicted severe, ${labeled} actual labels. KDE ${kdeReady ? "has its minimum inputs" : "needs 3 geolocated predictions including a severe prediction"}; Gi* ${giReady ? "has its minimum inputs" : "needs 20 geolocated predictions with severe/non-severe variation"}.`;
}

async function refreshAnalytics() {
  try {
    const response = await api("/api/analytics-history");
    state.analytics = response.predictions;
    const geolocated = state.analytics.filter((point) => point.latitude != null && point.longitude != null);
    byId("analytics-total").textContent = state.analytics.length;
    byId("analytics-geolocated").textContent = geolocated.length;
    byId("analytics-severe").textContent = state.analytics.filter((point) => Number(point.predicted_class_id) === 2).length;
    byId("analytics-labeled").textContent = state.analytics.filter((point) => point.actual_class_id != null).length;
    updateConfusionMatrix(state.analytics);
    updateLiveEvaluation(state.analytics);
    updateSpatialReadiness(geolocated);
    drawKde(geolocated);
    drawGi(geolocated);
    renderResultAnalyticsPreviews();
  } catch (error) { if (error.status === 401) showSignedOut(); }
}

async function saveActualLabel() {
  if (!state.lastPrediction) return;
  const classId = byId("actual-class-input").value;
  if (classId === "") { byId("actual-label-message").textContent = "Choose the actual class first."; return; }
  const button = byId("save-actual-label"); button.disabled = true;
  try {
    const response = await api(`/api/predictions/${encodeURIComponent(state.lastPrediction.id)}/label`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ actual_class_id: Number(classId) }),
    });
    state.lastPrediction = response.prediction;
    byId("actual-label-message").textContent = "Actual class saved. The live confusion matrix has been updated.";
    await refreshAnalytics();
  } catch (error) { byId("actual-label-message").textContent = error.message; }
  finally { button.disabled = false; }
}

async function refreshHistory() {
  try {
    const response = await api("/api/history");
    state.history = response.predictions;
    byId("history-count").textContent = state.history.length;
    renderHistoryTable();
    refreshAccountSummary();
  } catch (error) { if (error.status === 401) showSignedOut(); }
}

async function refreshAccountSummary() {
  try {
    const profile = await api("/api/account");
    byId("profile-email").textContent = profile.email;
    byId("profile-created").textContent = new Date(profile.created_at).toLocaleDateString();
    byId("profile-total").textContent = profile.prediction_count;
  } catch (error) { if (error.status === 401) showSignedOut(); }
}

async function refreshAccount() {
  await refreshAccountSummary();
}

async function refreshBootstrap(options = {}) {
  const response = await fetch("/api/bootstrap", { credentials: "same-origin", ...options });
  const data = await response.json();
  state.csrf = data.csrf_token;
  state.account = data.account;
  state.model = data.model;
  if (state.account) showSignedIn(state.account); else showSignedOut();
}

async function submitAuth(event) {
  event.preventDefault();
  clearAuthFieldErrors();
  const emailInput = byId("auth-email");
  const passwordInput = byId("auth-password");
  const confirmInput = byId("auth-confirm-password");
  let firstInvalid = null;

  const emailValue = emailInput.value.trim();
  if (!emailValue || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(emailValue)) {
    setFieldError("email", "auth-email", "Enter a valid email address.");
    firstInvalid = firstInvalid || emailInput;
  }
  if (!passwordInput.value) {
    setFieldError("password", "auth-password", "Enter your password.");
    firstInvalid = firstInvalid || passwordInput;
  } else if (state.authMode === "register" && passwordInput.value.length < 10) {
    setFieldError("password", "auth-password", "Use at least 10 characters.");
    firstInvalid = firstInvalid || passwordInput;
  }
  if (state.authMode === "register" && passwordInput.value !== confirmInput.value) {
    setFieldError("confirm_password", "auth-confirm-password", "Passwords do not match.");
    firstInvalid = firstInvalid || confirmInput;
  }
  if (firstInvalid) {
    firstInvalid.focus();
    return;
  }

  const message = byId("auth-message");
  const button = byId("auth-submit"); button.disabled = true;
  const authMode = state.authMode;
  const controller = new AbortController();
  const requestTimeout = setTimeout(() => controller.abort(), 20000);
  setMessage(message, state.authMode === "login" ? "Signing in…" : "Creating your account…");
  try {
    await api(`/api/${state.authMode}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: emailValue, password: passwordInput.value }),
      signal: controller.signal,
    });
    passwordInput.value = "";
    confirmInput.value = "";
    await refreshBootstrap({ signal: controller.signal });
    showToast(authMode === "login" ? "You’re signed in." : "Your account is ready.");
  } catch (error) {
    const text = error.name === "AbortError"
      ? "Sign-in timed out. Check that the app server is running, then try again."
      : error.message;
    setMessage(message, text, "error");
  } finally { clearTimeout(requestTimeout); button.disabled = false; }
}

function openPasswordResetFromUrl() {
  const token = new URLSearchParams(window.location.search).get("reset_token");
  if (!token) return;
  showSignedOut();
  byId("auth-switch").hidden = true;
  byId("auth-form").hidden = true;
  byId("forgot-password-link").hidden = true;
  byId("forgot-password-form").hidden = true;
  byId("new-password-form").hidden = false;
  byId("auth-card").scrollIntoView({ behavior: "smooth", block: "center" });
  byId("new-password").focus({ preventScroll: true });
}

async function requestPasswordReset(event) {
  event.preventDefault();
  setFieldError("recovery-email", "recovery-email", "");
  const email = byId("recovery-email");
  const value = email.value.trim();
  if (!value || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(value)) {
    setFieldError("recovery-email", "recovery-email", "Enter a valid email address.");
    email.focus();
    return;
  }
  const button = byId("recovery-submit");
  button.disabled = true;
  setMessage(byId("recovery-message"), "Sending reset link…");
  try {
    const result = await api("/api/password-reset/request", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: value }),
    });
    setMessage(byId("recovery-message"), result.message, "success");
  } catch (error) {
    setMessage(byId("recovery-message"), error.message, "error");
  } finally { button.disabled = false; }
}

async function submitNewPassword(event) {
  event.preventDefault();
  setFieldError("new-password", "new-password", "");
  setFieldError("confirm-password", "confirm-password", "");
  const password = byId("new-password");
  const confirmation = byId("confirm-password");
  if (password.value.length < 10) {
    setFieldError("new-password", "new-password", "Use at least 10 characters.");
    password.focus();
    return;
  }
  if (password.value !== confirmation.value) {
    setFieldError("confirm-password", "confirm-password", "The passwords do not match.");
    confirmation.focus();
    return;
  }
  const token = new URLSearchParams(window.location.search).get("reset_token");
  const button = byId("new-password-submit");
  button.disabled = true;
  setMessage(byId("new-password-message"), "Updating password…");
  try {
    const result = await api("/api/password-reset/confirm", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ token, password: password.value }),
    });
    password.value = "";
    confirmation.value = "";
    window.history.replaceState({}, "", window.location.pathname);
    await refreshBootstrap();
    showAuthMode("login");
    setMessage(byId("auth-message"), result.message, "success");
    byId("auth-card").scrollIntoView({ behavior: "smooth", block: "center" });
  } catch (error) {
    setMessage(byId("new-password-message"), error.message, "error");
  } finally { button.disabled = false; }
}

async function logout() {
  try { await api("/api/logout", { method: "POST" }); }
  finally { await refreshBootstrap(); }
}

async function runPrediction() {
  const form = new FormData();
  form.append("street_image", byId("street-file").files[0]);
  form.append("satellite_image", byId("satellite-file").files[0]);
  const latitude = byId("latitude-input").value.trim();
  const longitude = byId("longitude-input").value.trim();
  if (Boolean(latitude) !== Boolean(longitude)) {
    setMessage(byId("predict-message"), "Enter both latitude and longitude, or leave both blank.", "error");
    return;
  }
  if (latitude && longitude) {
    form.append("latitude", latitude);
    form.append("longitude", longitude);
  }
  const button = byId("predict-button"); button.disabled = true; button.textContent = "Enhancing images and predicting…";
  setMessage(byId("predict-message"), "Applying CLAHE and running the trained Swin-Tiny model. This can take several seconds.");
  try {
    const response = await api("/api/predict", { method: "POST", body: form });
    setMessage(byId("predict-message"), `Prediction saved to your account (${response.device.toUpperCase()}).`, "success");
    renderPrediction(response.prediction);
  } catch (error) {
    setMessage(byId("predict-message"), error.message, "error");
    if (error.status === 401) showSignedOut();
  } finally {
    button.textContent = "Run live prediction";
    updateUploadStepCount();
  }
}

byId("brand-link").addEventListener("click", (event) => {
  if (state.account) {
    event.preventDefault();
    showView("predict");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
});

document.querySelectorAll("[data-toggle-password]").forEach((button) => {
  button.addEventListener("click", () => {
    const target = byId(button.dataset.togglePassword);
    if (!target) return;
    const revealing = target.type === "password";
    target.type = revealing ? "text" : "password";
    button.textContent = revealing ? "Hide" : "Show";
    button.setAttribute("aria-label", revealing ? "Hide password" : "Show password");
    button.setAttribute("aria-pressed", String(revealing));
  });
});

[
  ["auth-email", "email"],
  ["auth-password", "password"],
  ["auth-confirm-password", "confirm_password"],
  ["recovery-email", "recovery-email"],
  ["new-password", "new-password"],
  ["confirm-password", "confirm-password"],
].forEach(([inputId, errorKey]) => {
  const input = byId(inputId);
  if (input) input.addEventListener("input", () => setFieldError(errorKey, inputId, ""));
});

byId("login-tab").addEventListener("click", () => showAuthMode("login"));
byId("register-tab").addEventListener("click", () => showAuthMode("register"));
byId("forgot-password-link").addEventListener("click", () => {
  byId("recovery-email").value = byId("auth-email").value;
  byId("auth-switch").hidden = true;
  byId("auth-form").hidden = true;
  byId("forgot-password-link").hidden = true;
  byId("forgot-password-form").hidden = false;
  byId("new-password-form").hidden = true;
  clearAuthFieldErrors();
  setMessage(byId("recovery-message"), "");
  byId("recovery-email").focus();
});
byId("recovery-back").addEventListener("click", () => showAuthMode("login"));
byId("forgot-password-form").addEventListener("submit", requestPasswordReset);
byId("new-password-form").addEventListener("submit", submitNewPassword);
byId("hero-register").addEventListener("click", (event) => {
  event.preventDefault();
  showAuthMode("register");
  byId("auth-card").scrollIntoView({ behavior: "smooth", block: "center" });
  byId("auth-email").focus({ preventScroll: true });
});
byId("nav-login").addEventListener("click", () => showAuthMode("login"));
byId("auth-form").addEventListener("submit", submitAuth);
byId("logout-button").addEventListener("click", logout);
byId("account-logout").addEventListener("click", logout);
byId("predict-button").addEventListener("click", runPrediction);
byId("result-open-spatial").addEventListener("click", () => showView("spatial"));
byId("save-actual-label").addEventListener("click", saveActualLabel);
byId("refresh-analytics").addEventListener("click", refreshAnalytics);
byId("metadata-template-button").addEventListener("click", downloadMetadataTemplate);
byId("print-report-button").addEventListener("click", printPredictionReport);
byId("batch-street-files").addEventListener("change", updateBatchSelection);
byId("batch-satellite-files").addEventListener("change", updateBatchSelection);
byId("batch-metadata-file").addEventListener("change", updateBatchSelection);
byId("batch-run-button").addEventListener("click", runBatchPredictions);
byId("batch-cancel-button").addEventListener("click", () => {
  batchCancelRequested = true;
  byId("batch-cancel-button").disabled = true;
  if (activeBatchController) activeBatchController.abort();
});
byId("batch-csv-button").addEventListener("click", downloadBatchCsv);
byId("history-search").addEventListener("input", renderHistoryTable);
byId("history-class").addEventListener("change", renderHistoryTable);
byId("history-csv-button").addEventListener("click", downloadHistoryCsv);
byId("history-search").addEventListener("keydown", (event) => {
  if (event.key === "Escape") { event.currentTarget.value = ""; renderHistoryTable(); }
});
document.querySelectorAll(".nav-tab").forEach((tab) => tab.addEventListener("click", () => showView(tab.dataset.view)));
bindImagePreview("street-file", "street-preview", "street-filename", "street-clear");
bindImagePreview("satellite-file", "satellite-preview", "satellite-filename", "satellite-clear");
bindCanvasTooltip("live-kde", "kde-tooltip", "kde");
bindCanvasTooltip("live-gi", "gi-tooltip", "gi");

refreshBootstrap().then(openPasswordResetFromUrl).catch(() => {
  showSignedOut();
  setMessage(byId("auth-message"), "The app server could not be reached. Start it from the project folder and reload.", "error");
});
