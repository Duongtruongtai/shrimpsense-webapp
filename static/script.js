// ===================== State =====================
let currentPondId = null;
let currentFile = null;
let lastResult = null;
let histChart = null;

// ===================== Navigation =====================
const screens = ["screen-ponds", "screen-pond-detail", "screen-capture", "screen-loading", "screen-result"];

function showScreen(id) {
  screens.forEach((s) => {
    document.getElementById(s).hidden = s !== id;
  });
  window.scrollTo(0, 0);
}

document.querySelectorAll("[data-nav]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.nav;
    if (target === "back-from-capture") {
      showScreen(currentPondId ? "screen-pond-detail" : "screen-ponds");
    } else {
      showScreen(target);
    }
  });
});

// ===================== API helpers =====================
async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Loi API");
  return res.json();
}
async function apiJson(url, method, body) {
  const res = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || "Loi API");
  return res.json();
}

// ===================== Pond list =====================
async function loadPonds() {
  const data = await apiGet("/api/ponds");
  const list = document.getElementById("pond-list");
  const empty = document.getElementById("pond-empty");
  list.innerHTML = "";
  if (!data.ponds.length) {
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  data.ponds.forEach((p) => {
    const card = document.createElement("div");
    card.className = "pond-card";
    const sub = p.last_stocking_date
      ? `${p.record_count} lần thả · tổng ${p.total_quantity.toLocaleString("vi-VN")} con · gần nhất ${formatDate(p.last_stocking_date)}`
      : "Chưa có lịch sử thả giống";
    card.innerHTML = `
      <div>
        <div class="pond-card-name">${escapeHtml(p.name)}</div>
        <div class="pond-card-sub">${sub}</div>
      </div>
      <div class="pond-card-arrow">›</div>
    `;
    card.addEventListener("click", () => openPond(p.id, p.name));
    list.appendChild(card);
  });
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}
function formatDate(iso) {
  const [y, m, d] = iso.split("-");
  return `${d}/${m}/${y}`;
}

document.getElementById("add-pond-btn").addEventListener("click", () => {
  document.getElementById("new-pond-name").value = "";
  document.getElementById("new-pond-note").value = "";
  document.getElementById("modal-add-pond").hidden = false;
});

document.getElementById("confirm-add-pond").addEventListener("click", async () => {
  const name = document.getElementById("new-pond-name").value.trim();
  if (!name) return;
  await apiJson("/api/ponds", "POST", { name, note: document.getElementById("new-pond-note").value.trim() || null });
  document.getElementById("modal-add-pond").hidden = true;
  loadPonds();
});

// ===================== Pond detail / history =====================
async function openPond(id, name) {
  currentPondId = id;
  document.getElementById("pond-detail-title").textContent = name;
  showScreen("screen-pond-detail");
  await loadHistory();
}

async function loadHistory() {
  const data = await apiGet(`/api/ponds/${currentPondId}/history`);
  document.getElementById("pond-detail-title").textContent = data.pond.name;
  const list = document.getElementById("history-list");
  const empty = document.getElementById("history-empty");
  list.innerHTML = "";
  if (!data.records.length) {
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  data.records.forEach((r) => {
    const card = document.createElement("div");
    card.className = "history-card";
    card.innerHTML = `
      <div class="history-main">
        <div class="species">${escapeHtml(r.species_name)}</div>
        <div class="meta">Ngày thả: ${formatDate(r.stocking_date)}${r.ai_count_result ? " · từ ảnh AI" : ""}</div>
      </div>
      <div class="history-qty">${r.quantity.toLocaleString("vi-VN")} con</div>
    `;
    list.appendChild(card);
  });
}

document.getElementById("delete-pond-btn").addEventListener("click", async () => {
  if (!currentPondId) return;
  if (!confirm("Xóa hồ này và toàn bộ lịch sử thả giống?")) return;
  await fetch(`/api/ponds/${currentPondId}`, { method: "DELETE" });
  currentPondId = null;
  showScreen("screen-ponds");
  loadPonds();
});

document.getElementById("open-capture-btn").addEventListener("click", () => {
  resetCaptureScreen();
  showScreen("screen-capture");
});

// ===================== Capture screen =====================
const dropZone = document.getElementById("drop-zone");
const cameraInput = document.getElementById("file-input-camera");
const galleryInput = document.getElementById("file-input-gallery");
const videoInput = document.getElementById("file-input-video");
const cameraBtn = document.getElementById("camera-btn");
const galleryBtn = document.getElementById("gallery-btn");
const videoBtn = document.getElementById("video-btn");
const previewImg = document.getElementById("preview-img");
const previewVideo = document.getElementById("preview-video");
const dropHint = document.querySelector(".drop-zone-hint");
const detectBtn = document.getElementById("detect-btn");
const errorMsg = document.getElementById("error-msg");
const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");
const samplesList = document.getElementById("samples-list");

function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.hidden = false;
}
function clearError() {
  errorMsg.hidden = true;
}

function resetCaptureScreen() {
  currentFile = null;
  previewImg.hidden = true;
  previewVideo.hidden = true;
  previewImg.src = "";
  dropHint.hidden = false;
  detectBtn.disabled = true;
  cameraInput.value = "";
  galleryInput.value = "";
  videoInput.value = "";
  clearError();
  [...samplesList.children].forEach((el) => el.classList.remove("selected"));
}

function setPreviewImage(file) {
  currentFile = file;
  previewVideo.hidden = true;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.hidden = false;
  dropHint.hidden = true;
  detectBtn.disabled = false;
  clearError();
  [...samplesList.children].forEach((el) => el.classList.remove("selected"));
}

async function setPreviewFromVideoFile(file) {
  dropHint.hidden = true;
  previewImg.hidden = true;
  previewVideo.hidden = false;
  previewVideo.src = URL.createObjectURL(file);
  try {
    const frameBlob = await extractFrameFromVideo(previewVideo);
    currentFile = new File([frameBlob], "video_frame.jpg", { type: "image/jpeg" });
    detectBtn.disabled = false;
    clearError();
  } catch (e) {
    showError("Không trích được khung hình từ video. Vui lòng thử quay lại hoặc chụp ảnh thường.");
  }
}

function extractFrameFromVideo(videoEl) {
  return new Promise((resolve, reject) => {
    const onReady = () => {
      // lay khung gan cuoi video (tom da boi vao khung hinh ro nhat thuong o giua/cuoi doan quay)
      const targetTime = Math.max(0, videoEl.duration - 0.3);
      const onSeeked = () => {
        const canvas = document.createElement("canvas");
        canvas.width = videoEl.videoWidth;
        canvas.height = videoEl.videoHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
        canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("canvas empty"))), "image/jpeg", 0.92);
      };
      videoEl.addEventListener("seeked", onSeeked, { once: true });
      videoEl.currentTime = targetTime;
    };
    if (videoEl.readyState >= 1) onReady();
    else videoEl.addEventListener("loadedmetadata", onReady, { once: true });
    videoEl.addEventListener("error", () => reject(new Error("video load error")), { once: true });
  });
}

cameraBtn.addEventListener("click", () => cameraInput.click());
galleryBtn.addEventListener("click", () => galleryInput.click());
videoBtn.addEventListener("click", () => videoInput.click());
dropZone.addEventListener("click", () => galleryInput.click());

cameraInput.addEventListener("change", () => {
  if (cameraInput.files && cameraInput.files[0]) setPreviewImage(cameraInput.files[0]);
});
galleryInput.addEventListener("change", () => {
  if (galleryInput.files && galleryInput.files[0]) setPreviewImage(galleryInput.files[0]);
});
videoInput.addEventListener("change", () => {
  if (videoInput.files && videoInput.files[0]) setPreviewFromVideoFile(videoInput.files[0]);
});

confSlider.addEventListener("input", () => {
  confValue.textContent = confSlider.value;
});

async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    samplesList.innerHTML = "";
    data.samples.forEach((src) => {
      const img = document.createElement("img");
      img.src = src;
      img.addEventListener("click", async () => {
        const resp = await fetch(src);
        const blob = await resp.blob();
        const file = new File([blob], src.split("/").pop(), { type: blob.type });
        setPreviewImage(file);
        [...samplesList.children].forEach((el) => el.classList.remove("selected"));
        img.classList.add("selected");
      });
      samplesList.appendChild(img);
    });
  } catch (e) {
    // khong co mau, bo qua
  }
}
loadSamples();

detectBtn.addEventListener("click", async () => {
  if (!currentFile) return;
  clearError();
  showScreen("screen-loading");

  const form = new FormData();
  form.append("file", currentFile);
  form.append("conf", confSlider.value);

  try {
    const res = await fetch("/api/detect", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Lỗi không xác định" }));
      throw new Error(err.detail || "Lỗi không xác định");
    }
    lastResult = await res.json();
    renderResult(lastResult);
    showScreen("screen-result");
  } catch (e) {
    showScreen("screen-capture");
    showError("Lỗi: " + e.message);
  }
});

// ===================== Result screen =====================
function renderResult(data) {
  document.getElementById("result-img").src = "data:image/jpeg;base64," + data.annotated_image_base64;
  document.getElementById("stat-total").textContent = data.total_count;
  document.getElementById("stat-mean").textContent = data.mean_relative_size_px;
  document.getElementById("stat-cv").textContent = data.cv_percent + "%";

  document.getElementById("count-nho").textContent = data.size_counts.nho;
  document.getElementById("count-vua").textContent = data.size_counts.vua;
  document.getElementById("count-lon").textContent = data.size_counts.lon;
  document.getElementById("pct-nho").textContent = data.size_percent.nho + "%";
  document.getElementById("pct-vua").textContent = data.size_percent.vua + "%";
  document.getElementById("pct-lon").textContent = data.size_percent.lon + "%";

  renderHistogram(data.relative_sizes_px);

  const info = document.getElementById("pipeline-info");
  if (data.inference_strategy === "tiled" && data.num_tiles > 1) {
    info.textContent = `Ảnh lớn (${data.image_width}×${data.image_height}px) được xử lý bằng cắt ${data.num_tiles} mảnh chồng lấp.`;
    info.hidden = false;
  } else {
    info.hidden = true;
  }
}

function renderHistogram(values) {
  const canvas = document.getElementById("hist-chart");
  if (typeof Chart === "undefined") {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  const ctx = canvas.getContext("2d");
  if (histChart) histChart.destroy();
  if (!values || values.length === 0) return;

  const min = Math.min(...values);
  const max = Math.max(...values);
  const binCount = Math.min(12, Math.max(4, Math.round(Math.sqrt(values.length))));
  const binSize = (max - min) / binCount || 1;
  const bins = new Array(binCount).fill(0);
  values.forEach((v) => {
    let idx = Math.floor((v - min) / binSize);
    if (idx >= binCount) idx = binCount - 1;
    if (idx < 0) idx = 0;
    bins[idx] += 1;
  });
  const labels = bins.map((_, i) => Math.round(min + i * binSize));

  histChart = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets: [{ label: "Số lượng", data: bins, backgroundColor: "#ED7D31", borderRadius: 4 }] },
    options: {
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Kích thước tương đối (px)" } },
        y: { title: { display: true, text: "Số lượng" }, beginAtZero: true },
      },
    },
  });
}

document.getElementById("reset-btn").addEventListener("click", () => {
  resetCaptureScreen();
  showScreen("screen-capture");
});

document.getElementById("save-history-btn").addEventListener("click", () => {
  if (!lastResult) return;
  document.getElementById("stocking-species").value = "";
  document.getElementById("stocking-quantity").value = lastResult.total_count;
  document.getElementById("stocking-date").value = new Date().toISOString().slice(0, 10);
  document.getElementById("modal-save-stocking").hidden = false;
});

document.getElementById("confirm-save-stocking").addEventListener("click", async () => {
  const species = document.getElementById("stocking-species").value.trim();
  const quantity = parseInt(document.getElementById("stocking-quantity").value, 10);
  const stockingDate = document.getElementById("stocking-date").value;
  if (!species || !quantity || !stockingDate) return;

  await apiJson(`/api/ponds/${currentPondId}/stocking`, "POST", {
    species_name: species,
    quantity,
    stocking_date: stockingDate,
    ai_count_result: lastResult
      ? { total_count: lastResult.total_count, size_counts: lastResult.size_counts, cv_percent: lastResult.cv_percent }
      : null,
  });
  document.getElementById("modal-save-stocking").hidden = true;
  await loadHistory();
  showScreen("screen-pond-detail");
});

// ===================== Modal close =====================
document.querySelectorAll("[data-close-modal]").forEach((btn) => {
  btn.addEventListener("click", () => {
    btn.closest(".modal-backdrop").hidden = true;
  });
});

// ===================== Service worker =====================
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/static/sw.js").catch(() => {});
  });
}

// ===================== Init =====================
loadPonds();
