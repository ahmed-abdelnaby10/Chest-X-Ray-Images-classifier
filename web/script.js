// ---------- Config ----------
const FASTAPI_BASE_URL = "http://localhost:8000"; // change if needed
const ROUTES = {
  predict: "/predict",
  predictBatch: "/predict/batch",
};
const MODELS = [
  { value: "mobile_image_net", label: "Mobile Imagenet (default)" },
  { value: "efficient_net_b3", label: "EfficientNet-B3" },
];

// ---------- Elements ----------
const modelSelect = document.getElementById("modelSelect");
// tabs
const tabSingle = document.getElementById("tabSingle");
const tabBatch  = document.getElementById("tabBatch");
const panelSingle = document.getElementById("panelSingle");
const panelBatch  = document.getElementById("panelBatch");

// single
const dropSingle = document.getElementById("dropSingle");
const fileSingle = document.getElementById("fileSingle");
const previewSingle = document.getElementById("previewSingle");
const btnClearSingle = document.getElementById("btnClearSingle");
const btnPredictSingle = document.getElementById("btnPredictSingle");
const statusSingle = document.getElementById("statusSingle");
const resSingleWrap = document.getElementById("resSingleWrap");
const resSingleModel = document.getElementById("resSingleModel");
const resSingleLabel = document.getElementById("resSingleLabel");
const resSingleProb  = document.getElementById("resSingleProb");
const errSingle = document.getElementById("errSingle");

// batch
const dropBatch = document.getElementById("dropBatch");
const fileBatch = document.getElementById("fileBatch");
const previewBatch = document.getElementById("previewBatch");
const btnClearBatch = document.getElementById("btnClearBatch");
const btnPredictBatch = document.getElementById("btnPredictBatch");
const statusBatch = document.getElementById("statusBatch");
const resBatchWrap = document.getElementById("resBatchWrap");
const resBatchModel = document.getElementById("resBatchModel");
const resBatchCount = document.getElementById("resBatchCount");
const resBatchBody = document.getElementById("resBatchBody");
const errBatch = document.getElementById("errBatch");

// ---------- State ----------
let singleFile = null;
let batchFiles = [];

// ---------- Init ----------
initModelSelect();
initTabs();
bindSingle();
bindBatch();
updateSingleButtons();
updateBatchButtons();

// ---------- Model select ----------
function initModelSelect(){
  modelSelect.innerHTML = "";
  for (const m of MODELS){
    const opt = document.createElement("option");
    opt.value = m.value;
    opt.textContent = m.label;
    modelSelect.appendChild(opt);
  }
  modelSelect.value = "mobile_image_net";
}

// ---------- Tabs ----------
function initTabs(){
  tabSingle.addEventListener("click", () => setTab("single"));
  tabBatch.addEventListener("click", () => setTab("batch"));
}
function setTab(which){
  if (which === "single"){
    tabSingle.classList.add("active");
    tabBatch.classList.remove("active");
    panelSingle.classList.remove("hidden");
    panelBatch.classList.add("hidden");
  } else {
    tabBatch.classList.add("active");
    tabSingle.classList.remove("active");
    panelBatch.classList.remove("hidden");
    panelSingle.classList.add("hidden");
  }
}

// ---------- Helpers ----------
function isImage(file){ return file && file.type && file.type.startsWith("image/"); }
function setStatus(el, css, text){ el.innerHTML = text ? `<span class="pill ${css}">${text}</span>` : ""; }

// ---------- SINGLE ----------
function bindSingle(){
  // dropzone
  const openPicker = () => fileSingle.click();
  dropSingle.addEventListener("click", openPicker);
  dropSingle.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") openPicker(); });

  ["dragenter","dragover"].forEach(evt =>
    dropSingle.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); dropSingle.classList.add("dragover"); })
  );
  ["dragleave","drop"].forEach(evt =>
    dropSingle.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); dropSingle.classList.remove("dragover"); })
  );
  dropSingle.addEventListener("drop", e => {
    const f = [...e.dataTransfer.files].find(isImage);
    if (f) setSingleFile(f);
  });

  fileSingle.addEventListener("change", () => {
    const f = fileSingle.files[0];
    if (f && isImage(f)) setSingleFile(f);
  });

  btnClearSingle.addEventListener("click", clearSingle);
  btnPredictSingle.addEventListener("click", predictSingle);
}

function setSingleFile(file){
  if (file.size > 10 * 1024 * 1024) return; // 10MB
  singleFile = file;
  renderSinglePreview();
  updateSingleButtons();
}

function renderSinglePreview(){
  previewSingle.innerHTML = "";
  if (!singleFile) return;
  const url = URL.createObjectURL(singleFile);
  const item = document.createElement("div");
  item.className = "preview-item";
  item.innerHTML = `
    <img src="${url}" alt="${singleFile.name}">
    <div class="meta" title="${singleFile.name}">${singleFile.name}</div>
  `;
  previewSingle.appendChild(item);
}

function clearSingle(){
  singleFile = null;
  fileSingle.value = "";
  previewSingle.innerHTML = "";
  resSingleWrap.classList.add("hidden");
  errSingle.classList.add("hidden");
  setStatus(statusSingle);
  updateSingleButtons();
}

function updateSingleButtons(){
  btnPredictSingle.disabled = !singleFile;
}

async function predictSingle(){
  if (!singleFile) return;

  const form = new FormData();
  form.append("file", singleFile);

  const model = modelSelect.value || "mobile_image_net";
  const url = new URL(ROUTES.predict, FASTAPI_BASE_URL);
  url.searchParams.set("model", model);

  btnPredictSingle.disabled = true;
  setStatus(statusSingle, "status-warn", "Running inference…");
  errSingle.classList.add("hidden");
  resSingleWrap.classList.add("hidden");

  try{
    const res = await fetch(url.toString(), { method: "POST", body: form });
    if (!res.ok){
      const msg = await res.text();
      throw new Error(msg || `HTTP ${res.status}`);
    }
    const data = await res.json(); // {model,label,probability}

    resSingleModel.textContent = `model: ${data.model ?? model}`;
    resSingleLabel.textContent = data.label ?? "—";
    const p = typeof data.probability === "number"
      ? (data.probability <= 1 ? data.probability * 100 : data.probability)
      : null;
    resSingleProb.textContent = p != null ? `${p.toFixed(2)}%` : "—";

    resSingleWrap.classList.remove("hidden");
    setStatus(statusSingle, "status-ok", "✅ Prediction complete!");
  }catch(err){
    console.error(err);
    errSingle.textContent = `❌ ${err.message || err}`;
    errSingle.classList.remove("hidden");
    setStatus(statusSingle, "status-err", "Prediction failed.");
  }finally{
    btnPredictSingle.disabled = !singleFile;
  }
}

// ---------- BATCH ----------
function bindBatch(){
  const openPicker = () => fileBatch.click();
  dropBatch.addEventListener("click", openPicker);
  dropBatch.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") openPicker(); });

  ["dragenter","dragover"].forEach(evt =>
    dropBatch.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); dropBatch.classList.add("dragover"); })
  );
  ["dragleave","drop"].forEach(evt =>
    dropBatch.addEventListener(evt, e => { e.preventDefault(); e.stopPropagation(); dropBatch.classList.remove("dragover"); })
  );
  dropBatch.addEventListener("drop", e => addBatchFiles([...e.dataTransfer.files].filter(isImage)));

  fileBatch.addEventListener("change", () => addBatchFiles([...fileBatch.files].filter(isImage), true));

  btnClearBatch.addEventListener("click", clearBatch);
  btnPredictBatch.addEventListener("click", predictBatch);
}

function addBatchFiles(files, replace=false){
  if (replace) batchFiles = [];
  const filtered = files.filter(f => f.size <= 10 * 1024 * 1024);
  batchFiles.push(...filtered);
  renderBatchPreviews();
  updateBatchButtons();
}

function renderBatchPreviews(){
  previewBatch.innerHTML = "";
  batchFiles.forEach((file, idx) => {
    const url = URL.createObjectURL(file);
    const item = document.createElement("div");
    item.className = "preview-item";
    item.innerHTML = `
      <img src="${url}" alt="${file.name}">
      <div class="meta" title="${file.name}">${idx + 1}. ${file.name}</div>
    `;
    previewBatch.appendChild(item);
  });
}

function clearBatch(){
  batchFiles = [];
  fileBatch.value = "";
  previewBatch.innerHTML = "";
  resBatchBody.innerHTML = "";
  resBatchWrap.classList.add("hidden");
  errBatch.classList.add("hidden");
  setStatus(statusBatch);
  updateBatchButtons();
}

function updateBatchButtons(){
  btnPredictBatch.disabled = batchFiles.length === 0;
}

async function predictBatch(){
  if (!batchFiles.length) return;

  const form = new FormData();
  for (const f of batchFiles) form.append("files", f);

  const model = modelSelect.value || "mobile_image_net";
  const url = new URL(ROUTES.predictBatch, FASTAPI_BASE_URL);
  url.searchParams.set("model", model);

  btnPredictBatch.disabled = true;
  setStatus(statusBatch, "status-warn", "Running batch inference…");
  errBatch.classList.add("hidden");
  resBatchWrap.classList.add("hidden");

  try{
    const res = await fetch(url.toString(), { method: "POST", body: form });
    if (!res.ok){
      const msg = await res.text();
      throw new Error(msg || `HTTP ${res.status}`);
    }
    const data = await res.json(); // {model,count,results:[{file,label,probability}]}

    resBatchBody.innerHTML = "";
    (data.results || []).forEach((item, i) => {
      const conf = typeof item.probability === "number"
        ? (item.probability <= 1 ? item.probability * 100 : item.probability)
        : null;

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${i + 1}</td>
        <td title="${item.file || ""}">${item.file || "—"}</td>
        <td><b>${item.label ?? "—"}</b></td>
        <td>${conf != null ? conf.toFixed(2) + "%" : "—"}</td>
      `;
      resBatchBody.appendChild(tr);
    });

    resBatchModel.textContent = `model: ${data.model ?? model}`;
    resBatchCount.textContent = `count: ${data.count ?? (data.results?.length ?? 0)}`;
    resBatchWrap.classList.remove("hidden");
    setStatus(statusBatch, "status-ok", "✅ Prediction complete!");
  }catch(err){
    console.error(err);
    errBatch.textContent = `❌ ${err.message || err}`;
    errBatch.classList.remove("hidden");
    setStatus(statusBatch, "status-err", "Prediction failed.");
  }finally{
    btnPredictBatch.disabled = batchFiles.length === 0;
  }
}
