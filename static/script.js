// ===================== State =====================
let currentPondId = null;
let currentPondName = null;
let currentFile = null;
let lastResult = null;
let histChart = null;
let donutChart = null;
let cameraStream = null;
let pendingDeleteRecordId = null;
let pendingDeletePondId = null;
let pendingDeleteIsGlobal = false;
let captureMode = "direct"; // "direct" | "sample" (dem theo mau the tich - Muc 6.2 bai bao)

document.querySelectorAll("#capture-mode-toggle .mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    captureMode = btn.dataset.mode;
    document.querySelectorAll("#capture-mode-toggle .mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("sample-mode-inputs").hidden = captureMode !== "sample";
  });
});

// ===================== Navigation =====================
const screens = [
  "screen-capture",
  "screen-ponds",
  "screen-pond-detail",
  "screen-loading",
  "screen-result",
  "screen-history-all",
];

function showScreen(id) {
  screens.forEach((s) => {
    document.getElementById(s).hidden = s !== id;
  });
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.nav === id);
  });
  if (id === "screen-capture") startCamera();
  else stopCamera();
  window.scrollTo(0, 0);
}

document.querySelectorAll("[data-nav]").forEach((btn) => {
  btn.addEventListener("click", () => showScreen(btn.dataset.nav));
});

function goHome() {
  currentPondId = null;
  currentPondName = null;
  updatePondBanner();
  resetCaptureScreen();
  showScreen("screen-capture");
}

document.getElementById("nav-ponds-btn").addEventListener("click", async () => {
  showScreen("screen-ponds");
  await loadPonds();
});

async function openHistoryAll() {
  showScreen("screen-history-all");
  await loadAllHistory();
}
document.getElementById("nav-history-btn").addEventListener("click", openHistoryAll);
document.getElementById("nav-history-btn-2").addEventListener("click", openHistoryAll);

function updatePondBanner() {
  const banner = document.getElementById("capture-pond-banner");
  if (currentPondId) {
    document.getElementById("capture-pond-name").textContent = currentPondName;
    banner.hidden = false;
  } else {
    banner.hidden = true;
  }
}
document.getElementById("capture-pond-clear").addEventListener("click", () => {
  currentPondId = null;
  currentPondName = null;
  updatePondBanner();
});

// ===================== Settings bottom sheet =====================
document.getElementById("open-settings-btn").addEventListener("click", () => {
  document.getElementById("sheet-settings").hidden = false;
});
document.querySelectorAll("[data-close-sheet]").forEach((btn) => {
  btn.addEventListener("click", () => {
    btn.closest(".sheet-backdrop").hidden = true;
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

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s;
  return d.innerHTML;
}
function formatDate(iso) {
  const [y, m, d] = iso.split("-");
  return `${d}/${m}/${y}`;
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
    const dateLine = p.last_stocking_date
      ? `Cập nhật gần nhất ${formatDate(p.last_stocking_date)} · ${p.record_count} lần thả`
      : "Chưa có lịch sử thả giống";
    card.innerHTML = `
      <div class="pond-card-top">
        <div class="pond-card-name">${escapeHtml(p.name)}</div>
        <div class="pond-card-arrow">›</div>
      </div>
      <div class="pond-card-stats">
        <div class="pond-card-qty">${(p.total_quantity || 0).toLocaleString("vi-VN")}<span>con hiện có</span></div>
        <div class="pond-card-date">${dateLine}</div>
      </div>
    `;
    card.addEventListener("click", () => openPond(p.id, p.name));
    list.appendChild(card);
  });
}

function openAddPondModal() {
  document.getElementById("new-pond-name").value = "";
  document.getElementById("new-pond-note").value = "";
  document.getElementById("modal-add-pond").hidden = false;
}
document.getElementById("add-pond-btn").addEventListener("click", openAddPondModal);
document.getElementById("add-pond-top-btn").addEventListener("click", openAddPondModal);

document.getElementById("confirm-add-pond").addEventListener("click", async () => {
  const name = document.getElementById("new-pond-name").value.trim();
  if (!name) return;
  await apiJson("/api/ponds", "POST", { name, note: document.getElementById("new-pond-note").value.trim() || null });
  document.getElementById("modal-add-pond").hidden = true;
  loadPonds();
});

// ===================== Pond detail / history (timeline + swipe-to-delete) =====================
async function openPond(id, name) {
  currentPondId = id;
  currentPondName = name;
  document.getElementById("pond-detail-title").textContent = name;
  showScreen("screen-pond-detail");
  await loadHistory();
}

async function loadHistory() {
  const data = await apiGet(`/api/ponds/${currentPondId}/history`);
  document.getElementById("pond-detail-title").textContent = data.pond.name;
  currentPondName = data.pond.name;
  updateFeedCalc(data.records);
  const list = document.getElementById("history-list");
  const empty = document.getElementById("history-empty");
  list.innerHTML = "";
  if (!data.records.length) {
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  data.records.forEach((r) => {
    const photo = r.ai_count_result && r.ai_count_result.annotated_image_base64;
    const item = document.createElement("div");
    item.className = "timeline-item";
    item.innerHTML = `
      <span class="timeline-dot"></span>
      <div class="timeline-card-wrap">
        <div class="timeline-delete-bg">Xóa 🗑</div>
        <div class="timeline-card" data-record-id="${r.id}">
          ${photo ? `<img class="history-thumb" src="data:image/jpeg;base64,${photo}" />` : ""}
          <div class="history-main">
            <div class="species">${escapeHtml(r.species_name)}</div>
            <div class="meta">Ngày thả: ${formatDate(r.stocking_date)}${photo ? " · có ảnh đếm AI" : ""}</div>
          </div>
          <div class="history-qty">${r.quantity.toLocaleString("vi-VN")} con</div>
        </div>
      </div>
    `;
    const cardEl = item.querySelector(".timeline-card");
    if (photo) {
      cardEl.querySelector(".history-thumb").addEventListener("click", (e) => {
        e.stopPropagation();
        openImageViewer(`data:image/jpeg;base64,${photo}`);
      });
    }
    item.querySelector(".timeline-delete-bg").addEventListener("click", () => openDeleteConfirm(r.id, currentPondId, false));
    attachSwipeToDelete(cardEl, r.id, currentPondId, false);
    list.appendChild(item);
  });
}

// ===================== Lich su tong (moi ho gop lai) =====================
async function loadAllHistory() {
  const data = await apiGet("/api/history");
  const list = document.getElementById("history-all-list");
  const empty = document.getElementById("history-all-empty");
  list.innerHTML = "";
  if (!data.records.length) {
    empty.hidden = false;
    return;
  }
  empty.hidden = true;
  data.records.forEach((r) => {
    const photo = r.ai_count_result && r.ai_count_result.annotated_image_base64;
    const item = document.createElement("div");
    item.className = "timeline-item";
    item.innerHTML = `
      <span class="timeline-dot"></span>
      <div class="timeline-card-wrap">
        <div class="timeline-delete-bg">Xóa 🗑</div>
        <div class="timeline-card" data-record-id="${r.id}">
          ${photo ? `<img class="history-thumb" src="data:image/jpeg;base64,${photo}" />` : ""}
          <div class="history-main">
            <div class="species">${escapeHtml(r.species_name)}<span class="history-pond-tag">${escapeHtml(r.pond_name)}</span></div>
            <div class="meta">Ngày thả: ${formatDate(r.stocking_date)}${photo ? " · có ảnh đếm AI" : ""}</div>
          </div>
          <div class="history-qty">${r.quantity.toLocaleString("vi-VN")} con</div>
        </div>
      </div>
    `;
    const cardEl = item.querySelector(".timeline-card");
    if (photo) {
      cardEl.querySelector(".history-thumb").addEventListener("click", (e) => {
        e.stopPropagation();
        openImageViewer(`data:image/jpeg;base64,${photo}`);
      });
    }
    item.querySelector(".timeline-delete-bg").addEventListener("click", () => openDeleteConfirm(r.id, r.pond_id, true));
    attachSwipeToDelete(cardEl, r.id, r.pond_id, true);
    list.appendChild(item);
  });
}

function attachSwipeToDelete(cardEl, recordId, pondId, isGlobal) {
  const REVEAL = -80;
  let startX = 0;
  let dx = 0;
  let dragging = false;

  cardEl.addEventListener("pointerdown", (e) => {
    dragging = true;
    startX = e.clientX;
    cardEl.setPointerCapture(e.pointerId);
    cardEl.style.transition = "none";
  });
  cardEl.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    dx = Math.min(0, Math.max(REVEAL * 1.2, e.clientX - startX));
    cardEl.style.transform = `translateX(${dx}px)`;
  });
  function endDrag() {
    if (!dragging) return;
    dragging = false;
    cardEl.style.transition = "transform 0.15s ease";
    if (dx < REVEAL / 2) {
      cardEl.style.transform = `translateX(${REVEAL}px)`;
    } else {
      cardEl.style.transform = "translateX(0)";
    }
    if (Math.abs(dx) < 4) {
      // coi nhu 1 cu tap/click, khong phai vuot
    }
    dx = 0;
  }
  cardEl.addEventListener("pointerup", endDrag);
  cardEl.addEventListener("pointercancel", endDrag);
}

function openDeleteConfirm(recordId, pondId, isGlobal) {
  pendingDeleteRecordId = recordId;
  pendingDeletePondId = pondId;
  pendingDeleteIsGlobal = !!isGlobal;
  document.getElementById("modal-confirm-delete").hidden = false;
}
document.getElementById("cancel-delete-record").addEventListener("click", () => {
  document.getElementById("modal-confirm-delete").hidden = true;
  pendingDeleteRecordId = null;
  pendingDeletePondId = null;
  if (pendingDeleteIsGlobal) loadAllHistory();
  else loadHistory(); // snap moi the ve vi tri dong lai
  pendingDeleteIsGlobal = false;
});
document.getElementById("confirm-delete-record").addEventListener("click", async () => {
  if (pendingDeleteRecordId == null || pendingDeletePondId == null) return;
  await fetch(`/api/ponds/${pendingDeletePondId}/stocking/${pendingDeleteRecordId}`, { method: "DELETE" });
  const wasGlobal = pendingDeleteIsGlobal;
  pendingDeleteRecordId = null;
  pendingDeletePondId = null;
  pendingDeleteIsGlobal = false;
  document.getElementById("modal-confirm-delete").hidden = true;
  if (wasGlobal) await loadAllHistory();
  else await loadHistory();
});

document.getElementById("delete-pond-btn").addEventListener("click", async () => {
  if (!currentPondId) return;
  if (!confirm("Xóa TOÀN BỘ hồ này và toàn bộ lịch sử thả giống? Hành động này không thể hoàn tác.")) return;
  await fetch(`/api/ponds/${currentPondId}`, { method: "DELETE" });
  currentPondId = null;
  currentPondName = null;
  showScreen("screen-ponds");
  loadPonds();
});

document.getElementById("open-capture-btn").addEventListener("click", () => {
  resetCaptureScreen();
  updatePondBanner();
  showScreen("screen-capture");
});

function openImageViewer(src) {
  document.getElementById("viewer-img").src = src;
  document.getElementById("modal-image-viewer").hidden = false;
}

// ===================== Live camera viewfinder =====================
const viewfinderVideo = document.getElementById("viewfinder-video");
const viewfinderHint = document.getElementById("viewfinder-hint");

async function startCamera() {
  if (cameraStream || currentFile) return; // da chay hoac dang xem preview
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1280 } },
      audio: false,
    });
    viewfinderVideo.srcObject = cameraStream;
    viewfinderVideo.hidden = false;
    viewfinderHint.querySelector("p").textContent = "Căn khay tôm vào khung hình rồi bấm nút chụp";
  } catch (e) {
    // khong co quyen / khong co camera -> giu hint, dung nut Chup anh (file input) lam fallback
    cameraStream = null;
  }
}

function stopCamera() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((t) => t.stop());
    cameraStream = null;
  }
  viewfinderVideo.hidden = true;
  viewfinderVideo.srcObject = null;
}

// ===================== Capture screen =====================
const cameraInput = document.getElementById("file-input-camera");
const galleryInput = document.getElementById("file-input-gallery");
const videoInput = document.getElementById("file-input-video");
const fabBtn = document.getElementById("fab-capture-btn");
const galleryBtn = document.getElementById("gallery-btn");
const videoBtn = document.getElementById("video-btn");
const previewImg = document.getElementById("preview-img");
const previewVideo = document.getElementById("preview-video");
const errorMsg = document.getElementById("error-msg");
const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");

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
  cameraInput.value = "";
  galleryInput.value = "";
  videoInput.value = "";
  clearError();
  startCamera();
}

function setPreviewImage(file) {
  if (!file || file.size < 2048) {
    // Anh qua nho (<2KB) gan nhu chac chan la file rong/hong, vd camera
    // tra ve 0 byte do loi phan quyen - bao loi ngay thay vi gui len
    // server roi nguoi dung thay "0 con tom" ma khong hieu vi sao.
    currentFile = null;
    showError("Ảnh chụp bị lỗi hoặc rỗng, vui lòng thử chụp lại.");
    return false;
  }
  currentFile = file;
  previewVideo.hidden = true;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.hidden = false;
  clearError();
  stopCamera();
  return true;
}

async function setPreviewFromVideoFile(file) {
  previewImg.hidden = true;
  previewVideo.hidden = false;
  previewVideo.src = URL.createObjectURL(file);
  stopCamera();
  try {
    const frameBlob = await extractFrameFromVideo(previewVideo);
    currentFile = new File([frameBlob], "video_frame.jpg", { type: "image/jpeg" });
    clearError();
  } catch (e) {
    showError("Không trích được khung hình từ video. Vui lòng thử quay lại hoặc chụp ảnh thường.");
  }
}

function extractFrameFromVideo(videoEl) {
  return new Promise((resolve, reject) => {
    const onReady = () => {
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

// QUAN TRONG: luon dung camera goc cua may (input file capture) thay vi
// chup tu luong video truc tiep (getUserMedia). Ly do: Safari tren iOS o
// che do PWA da cai (standalone) co nhieu loi WebKit da biet khi dung
// getUserMedia - co the cap quyen thanh cong nhung tra ve khung hinh
// den/trong, khien anh chup duoc khong co noi dung that va model tra ve
// 0 ket qua (dung nhu loi nguoi dung gap phai). Luong video "viewfinder"
// chi de xem truoc cho dep giao dien; ANH THAT DUA VAO MODEL luon qua
// cameraInput (da kiem chung on dinh tren moi trinh duyet/thiet bi).
fabBtn.addEventListener("click", () => {
  cameraInput.click();
});
galleryBtn.addEventListener("click", () => galleryInput.click());
videoBtn.addEventListener("click", () => videoInput.click());

cameraInput.addEventListener("change", () => {
  if (cameraInput.files && cameraInput.files[0]) {
    if (setPreviewImage(cameraInput.files[0])) runDetection();
  }
});
galleryInput.addEventListener("change", () => {
  if (galleryInput.files && galleryInput.files[0]) {
    if (setPreviewImage(galleryInput.files[0])) runDetection();
  }
});
videoInput.addEventListener("change", async () => {
  if (videoInput.files && videoInput.files[0]) {
    await setPreviewFromVideoFile(videoInput.files[0]);
    if (currentFile) runDetection();
  }
});

confSlider.addEventListener("input", () => {
  confValue.textContent = confSlider.value;
});

// Chụp/chọn ảnh và đếm AI là một thao tác gộp: không còn nút "Đếm tôm giống"
// riêng, runDetection() được gọi ngay sau khi có ảnh từ camera/thư viện/video.
//
// Suy luận chạy TRỰC TIẾP trong trình duyệt (client-side, qua onnxruntime-web
// - xem webapp/static/js/app-bridge.js), KHÔNG còn gửi ảnh lên server. Lần
// mở app đầu tiên cần mạng để tải model (~10MB) + thư viện onnxruntime-web;
// sau đó service worker cache lại để dùng ngoại tuyến các lần sau.
async function runDetection() {
  if (!currentFile) return;
  clearError();
  showScreen("screen-loading");

  const loadingText = document.querySelector("#screen-loading .loading-text");
  const sampleModeActive = captureMode === "sample";
  const sampleVol = parseFloat(document.getElementById("sample-vol").value) || 0;
  const sampleTotalVol = parseFloat(document.getElementById("sample-total-vol").value) || 0;

  try {
    if (!window.ShrimpSenseInfer) {
      throw new Error(
        "Chưa tải xong mô-đun suy luận AI. Vui lòng đợi vài giây rồi thử lại, hoặc tải lại trang."
      );
    }
    lastResult = await window.ShrimpSenseInfer.runDetectionClientSide(
      currentFile,
      parseFloat(confSlider.value),
      (status) => {
        if (loadingText) loadingText.textContent = status;
      }
    );
    // Che do "Dem theo mau": anh vua chup la MOT MAU the tich nho, suy ra
    // tong so toan bo thau/be theo ti le the tich (Muc 6.2 bai bao) - dung
    // cho mat do qua cao de detector dem truc tiep ca thau (Muc 5.4, Hinh 10).
    lastResult.sample_mode = sampleModeActive;
    if (sampleModeActive) {
      lastResult.sample_volume = sampleVol;
      lastResult.sample_total_volume = sampleTotalVol;
      lastResult.sample_estimated_total =
        sampleVol > 0 ? Math.round(lastResult.total_count * (sampleTotalVol / sampleVol)) : lastResult.total_count;
    }
    renderResult(lastResult);
    showScreen("screen-result");
  } catch (e) {
    showScreen("screen-capture");
    showError("Lỗi: " + e.message);
  }
}

// ===================== Result dashboard =====================
function renderResult(data) {
  document.getElementById("result-img").src = "data:image/jpeg;base64," + data.annotated_image_base64;
  resetZoom();
  document.getElementById("stat-total").textContent = data.total_count;
  document.getElementById("stat-mean").textContent = data.mean_relative_size_px;
  // mm chi hien thi neu tram da hieu chinh ArUco 1 lan (scripts/calibrate_station.py,
  // xem Muc 3.7 bai bao) - binh thuong se an neu chua hieu chinh.
  const mmBadge = document.getElementById("stat-mean-mm");
  if (data.calibrated && typeof data.mean_relative_size_mm === "number") {
    mmBadge.textContent = `(≈ ${data.mean_relative_size_mm} mm)`;
    mmBadge.hidden = false;
  } else {
    mmBadge.hidden = true;
  }
  document.getElementById("zero-hint").hidden = data.total_count > 0;

  const sampleCard = document.getElementById("sample-result-card");
  if (data.sample_mode) {
    document.getElementById("sample-count-in-sample").textContent = data.total_count;
    document.getElementById("sample-vol-display").textContent = data.sample_volume;
    document.getElementById("sample-total-vol-display").textContent = data.sample_total_volume;
    document.getElementById("sample-estimated-total").textContent = data.sample_estimated_total + " con";
    sampleCard.hidden = false;
  } else {
    sampleCard.hidden = true;
  }

  const cvTag = document.getElementById("cv-tag");
  cvTag.textContent = `CV ${data.cv_percent}%`;
  cvTag.classList.remove("good", "warn");
  if (data.cv_percent < 15) {
    cvTag.classList.add("good");
    cvTag.textContent += " · Rất đều";
  } else if (data.cv_percent > 25) {
    cvTag.classList.add("warn");
    cvTag.textContent += " · Thiếu đồng đều";
  }

  document.getElementById("count-nho").textContent = data.size_counts.nho;
  document.getElementById("count-vua").textContent = data.size_counts.vua;
  document.getElementById("count-lon").textContent = data.size_counts.lon;
  document.getElementById("pct-nho").textContent = data.size_percent.nho + "%";
  document.getElementById("pct-vua").textContent = data.size_percent.vua + "%";
  document.getElementById("pct-lon").textContent = data.size_percent.lon + "%";

  renderDonut(data.size_counts);
  renderHistogram(data.relative_sizes_px);

  const info = document.getElementById("pipeline-info");
  const parts = [];
  if (data.inference_strategy === "tiled" && data.num_tiles > 1) {
    parts.push(`Ảnh lớn (${data.image_width}×${data.image_height}px) được xử lý bằng cắt ${data.num_tiles} mảnh chồng lấp.`);
  }
  if (typeof data.client_inference_latency_ms === "number") {
    // Do tre suy luan THAT, do ngay tren thiet bi dang chay app (khong
    // phai so lieu CPU x86 trong bai bao, Bang 5) - xem Muc 1.4 bai bao.
    parts.push(`Thời gian xử lý trên thiết bị này: ${data.client_inference_latency_ms} ms.`);
  }
  if (parts.length) {
    info.textContent = parts.join(" ");
    info.hidden = false;
  } else {
    info.hidden = true;
  }
}

function renderDonut(sizeCounts) {
  const canvas = document.getElementById("donut-chart");
  if (typeof Chart === "undefined") {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  if (donutChart) donutChart.destroy();
  donutChart = new Chart(canvas.getContext("2d"), {
    type: "doughnut",
    data: {
      labels: ["Nhỏ", "Vừa", "Lớn"],
      datasets: [
        {
          data: [sizeCounts.nho, sizeCounts.vua, sizeCounts.lon],
          backgroundColor: ["#ED7D31", "#2CA02C", "#D62728"],
          borderWidth: 0,
        },
      ],
    },
    options: { cutout: "65%", plugins: { legend: { display: false }, tooltip: { enabled: true } } },
  });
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
    data: { labels, datasets: [{ label: "Số lượng", data: bins, backgroundColor: "#0F766E", borderRadius: 4 }] },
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

function fillPrintReport() {
  if (!lastResult) return;
  const now = new Date();
  const code = `SS-${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, "0")}${String(now.getDate()).padStart(2, "0")}-${String(now.getHours()).padStart(2, "0")}${String(now.getMinutes()).padStart(2, "0")}`;
  document.getElementById("print-code").textContent = code;
  document.getElementById("print-date").textContent = now.toLocaleDateString("vi-VN");
  document.getElementById("print-pond-name").textContent = currentPondName || "— (chưa gán hồ)";
  const speciesInput = document.getElementById("stocking-species");
  document.getElementById("print-species").textContent = (speciesInput && speciesInput.value.trim()) || "Tôm giống (postlarvae)";

  document.getElementById("print-total").textContent = lastResult.total_count;
  document.getElementById("print-cv").textContent = `${lastResult.cv_percent}%`;
  const sizeText =
    lastResult.calibrated && typeof lastResult.mean_relative_size_mm === "number"
      ? `≈ ${lastResult.mean_relative_size_mm} mm`
      : `${lastResult.mean_relative_size_px} px`;
  document.getElementById("print-size").textContent = sizeText;

  document.getElementById("print-nho").textContent = lastResult.size_counts.nho;
  document.getElementById("print-vua").textContent = lastResult.size_counts.vua;
  document.getElementById("print-lon").textContent = lastResult.size_counts.lon;
  document.getElementById("print-pct-nho").textContent = `${lastResult.size_percent.nho}%`;
  document.getElementById("print-pct-vua").textContent = `${lastResult.size_percent.vua}%`;
  document.getElementById("print-pct-lon").textContent = `${lastResult.size_percent.lon}%`;

  document.getElementById("print-photo").src = "data:image/jpeg;base64," + lastResult.annotated_image_base64;
}

document.getElementById("export-pdf-btn").addEventListener("click", () => {
  fillPrintReport();
  window.print();
});

// ===================== Pinch-to-zoom tren anh ket qua =====================
const zoomWrap = document.getElementById("zoom-wrap");
const resultImg = document.getElementById("result-img");
let zoomScale = 1;
let zoomTranslate = { x: 0, y: 0 };
let pinchStartDist = 0;
let pinchStartScale = 1;
let panStart = null;

function applyZoomTransform() {
  resultImg.style.transform = `translate(${zoomTranslate.x}px, ${zoomTranslate.y}px) scale(${zoomScale})`;
}
function resetZoom() {
  zoomScale = 1;
  zoomTranslate = { x: 0, y: 0 };
  applyZoomTransform();
}

zoomWrap.addEventListener(
  "touchstart",
  (e) => {
    if (e.touches.length === 2) {
      const [a, b] = e.touches;
      pinchStartDist = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
      pinchStartScale = zoomScale;
    } else if (e.touches.length === 1 && zoomScale > 1) {
      panStart = { x: e.touches[0].clientX - zoomTranslate.x, y: e.touches[0].clientY - zoomTranslate.y };
    }
  },
  { passive: true }
);

zoomWrap.addEventListener(
  "touchmove",
  (e) => {
    if (e.touches.length === 2 && pinchStartDist) {
      const [a, b] = e.touches;
      const dist = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
      zoomScale = Math.min(4, Math.max(1, pinchStartScale * (dist / pinchStartDist)));
      applyZoomTransform();
    } else if (e.touches.length === 1 && panStart) {
      zoomTranslate.x = e.touches[0].clientX - panStart.x;
      zoomTranslate.y = e.touches[0].clientY - panStart.y;
      applyZoomTransform();
    }
  },
  { passive: true }
);

zoomWrap.addEventListener("touchend", (e) => {
  if (e.touches.length === 0) {
    pinchStartDist = 0;
    panStart = null;
    if (zoomScale <= 1.02) resetZoom();
  }
});

zoomWrap.addEventListener("dblclick", resetZoom);

// ===================== Save to history =====================
document.getElementById("save-history-btn").addEventListener("click", async () => {
  if (!lastResult) return;
  document.getElementById("stocking-species").value = "";
  document.getElementById("stocking-quantity").value = lastResult.sample_mode
    ? lastResult.sample_estimated_total
    : lastResult.total_count;
  document.getElementById("stocking-date").value = new Date().toISOString().slice(0, 10);

  const picker = document.getElementById("stocking-pond-picker");
  if (currentPondId) {
    picker.hidden = true;
  } else {
    picker.hidden = false;
    const select = document.getElementById("stocking-pond-select");
    select.innerHTML = "";
    const data = await apiGet("/api/ponds");
    data.ponds.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      select.appendChild(opt);
    });
    const optNew = document.createElement("option");
    optNew.value = "__new__";
    optNew.textContent = "+ Tạo hồ mới…";
    select.appendChild(optNew);
    if (!data.ponds.length) select.value = "__new__";
  }

  document.getElementById("modal-save-stocking").hidden = false;
});

document.getElementById("confirm-save-stocking").addEventListener("click", async () => {
  const species = document.getElementById("stocking-species").value.trim();
  const quantity = parseInt(document.getElementById("stocking-quantity").value, 10);
  const stockingDate = document.getElementById("stocking-date").value;
  if (!species || !quantity || !stockingDate) return;

  let targetPondId = currentPondId;
  if (!targetPondId) {
    const select = document.getElementById("stocking-pond-select");
    if (select.value === "__new__") {
      const name = prompt("Tên hồ mới:");
      if (!name || !name.trim()) return;
      const pond = await apiJson("/api/ponds", "POST", { name: name.trim() });
      targetPondId = pond.id;
    } else {
      targetPondId = parseInt(select.value, 10);
    }
  }
  if (!targetPondId) return;

  await apiJson(`/api/ponds/${targetPondId}/stocking`, "POST", {
    species_name: species,
    quantity,
    stocking_date: stockingDate,
    ai_count_result: lastResult
      ? {
          total_count: lastResult.total_count,
          size_counts: lastResult.size_counts,
          cv_percent: lastResult.cv_percent,
          annotated_image_base64: lastResult.annotated_image_base64,
          calibrated: lastResult.calibrated,
          mean_relative_size_mm: lastResult.mean_relative_size_mm,
          relative_sizes_mm: lastResult.relative_sizes_mm,
          px_to_mm: lastResult.px_to_mm,
          sample_mode: lastResult.sample_mode || false,
          sample_volume: lastResult.sample_volume,
          sample_total_volume: lastResult.sample_total_volume,
          sample_estimated_total: lastResult.sample_estimated_total,
        }
      : null,
  });
  document.getElementById("modal-save-stocking").hidden = true;

  if (currentPondId) {
    await loadHistory();
  }
  await openNextPondPrompt();
});

// ===================== Chup tiep ho nao? (sau khi luu) =====================
async function openNextPondPrompt() {
  const list = document.getElementById("next-pond-list");
  list.innerHTML = "";
  const data = await apiGet("/api/ponds");
  if (!data.ponds.length) {
    // chua co ho nao khac de goi y - bo qua man hinh chon, ve thang trang chu
    goHome();
    return;
  }
  data.ponds.forEach((p) => {
    const item = document.createElement("div");
    item.className = "pond-pick-item";
    item.innerHTML = `<span>${escapeHtml(p.name)}</span><span class="pond-pick-arrow">›</span>`;
    item.addEventListener("click", () => {
      currentPondId = p.id;
      currentPondName = p.name;
      document.getElementById("modal-next-pond").hidden = true;
      resetCaptureScreen();
      updatePondBanner();
      showScreen("screen-capture");
    });
    list.appendChild(item);
  });
  document.getElementById("modal-next-pond").hidden = false;
}
document.getElementById("next-pond-done").addEventListener("click", () => {
  document.getElementById("modal-next-pond").hidden = true;
  goHome();
});

// ===================== Modal close =====================
document.querySelectorAll("[data-close-modal]").forEach((btn) => {
  btn.addEventListener("click", () => {
    btn.closest(".modal-backdrop").hidden = true;
  });
});

// ===================== Tinh thuc an & du kien thu hoach =====================
// Bang tham khao chung cho tom the chan trang tham canh, chi so theo TUOI
// THUC (so ngay ke tu luc bien thai thanh PL1, KHONG phai so ngay nuoi
// trong ao) -> trong luong TB uoc tinh -> % cho an/ngay theo sinh khoi.
// Tom giong luc tha KHONG phai moi no - da co tuoi PL san (PL10/PL12/PL15),
// nen tuoi thuc = tuoi PL luc tha + so ngay da nuoi trong ao (xem
// updateFeedCalc). Day la SO LIEU THAM KHAO NGANH, khong phai so do thuc
// te - nguoi dung nen can mau that dinh ky de hieu chinh (xem ghi chu
// trong giao dien).
const GROWTH_TABLE = [
  { day: 8, weight: 0.001, pct: 25 },
  { day: 12, weight: 0.002, pct: 22 },
  { day: 15, weight: 0.004, pct: 20 },
  { day: 20, weight: 0.01, pct: 17 },
  { day: 25, weight: 0.05, pct: 14 },
  { day: 30, weight: 0.15, pct: 12 },
  { day: 40, weight: 0.8, pct: 9 },
  { day: 50, weight: 2.0, pct: 7.5 },
  { day: 60, weight: 4.0, pct: 6.5 },
  { day: 70, weight: 6.5, pct: 5.8 },
  { day: 80, weight: 9.5, pct: 5.2 },
  { day: 90, weight: 12.5, pct: 4.7 },
  { day: 100, weight: 15.5, pct: 4.2 },
  { day: 110, weight: 18.5, pct: 3.8 },
  { day: 120, weight: 21.5, pct: 3.5 },
];

function interpolateGrowth(days) {
  if (days <= GROWTH_TABLE[0].day) return { weight: GROWTH_TABLE[0].weight, pct: GROWTH_TABLE[0].pct };
  const last = GROWTH_TABLE[GROWTH_TABLE.length - 1];
  if (days >= last.day) return { weight: last.weight, pct: last.pct };
  for (let i = 0; i < GROWTH_TABLE.length - 1; i++) {
    const a = GROWTH_TABLE[i];
    const b = GROWTH_TABLE[i + 1];
    if (days >= a.day && days <= b.day) {
      const t = (days - a.day) / (b.day - a.day);
      return { weight: a.weight + t * (b.weight - a.weight), pct: a.pct + t * (b.pct - a.pct) };
    }
  }
  return { weight: last.weight, pct: last.pct };
}

function daysSince(dateStr) {
  const d1 = new Date(dateStr + "T00:00:00");
  const d2 = new Date();
  d2.setHours(0, 0, 0, 0);
  return Math.max(0, Math.round((d2 - d1) / 86400000));
}

function addDaysToDateStr(dateStr, n) {
  const d = new Date(dateStr + "T00:00:00");
  d.setDate(d.getDate() + n);
  return d;
}

let feedCalcState = null;

function updateFeedCalc(records) {
  const card = document.getElementById("feed-calc-card");
  const empty = document.getElementById("feed-calc-empty");
  if (!records || !records.length) {
    card.hidden = true;
    empty.hidden = false;
    feedCalcState = null;
    return;
  }
  card.hidden = false;
  empty.hidden = true;

  const totalQty = records.reduce((s, r) => s + r.quantity, 0);
  const latestDate = records.reduce((max, r) => (r.stocking_date > max ? r.stocking_date : max), records[0].stocking_date);
  const daysOld = daysSince(latestDate);

  document.getElementById("feed-total-qty").textContent = totalQty.toLocaleString("vi-VN") + " con";
  document.getElementById("feed-days-old").textContent = daysOld + " ngày";

  feedCalcState = { totalQty, latestDate, daysOld };

  recomputeGrowthEstimate();
  recomputeHarvest();
}

function recomputeGrowthEstimate() {
  if (!feedCalcState) return;
  const plStage = parseInt(document.getElementById("feed-pl-stage").value, 10) || 12;
  const trueAge = plStage + feedCalcState.daysOld;
  document.getElementById("feed-true-age").textContent = trueAge + " ngày (≈ PL" + trueAge + ")";

  const g = interpolateGrowth(trueAge);
  document.getElementById("feed-avg-weight").value = g.weight.toFixed(3);
  document.getElementById("feed-pct").value = g.pct.toFixed(1);

  recomputeFeed();
}

function recomputeHarvest() {
  if (!feedCalcState) return;
  const n = parseInt(document.getElementById("feed-harvest-days").value, 10) || 100;
  const harvestDate = addDaysToDateStr(feedCalcState.latestDate, n);
  document.getElementById("feed-harvest-date").textContent = harvestDate.toLocaleDateString("vi-VN");
}

function formatKgOrGram(kg) {
  // Tom giong moi tha (PL) rat nhe, sinh khoi/thuc an co the chi vai chuc
  // gram - hien "0.00 kg" se trong nhu loi, nen tu doi sang gram khi < 1kg.
  if (kg < 1) return (kg * 1000).toFixed(1) + " g";
  return kg.toFixed(2) + " kg";
}

function recomputeFeed() {
  if (!feedCalcState) return;
  const weight = parseFloat(document.getElementById("feed-avg-weight").value) || 0;
  const pct = parseFloat(document.getElementById("feed-pct").value) || 0;
  const biomassKg = (feedCalcState.totalQty * weight) / 1000;
  const feedKg = biomassKg * (pct / 100);
  document.getElementById("feed-biomass").textContent = formatKgOrGram(biomassKg);
  document.getElementById("feed-amount").textContent = formatKgOrGram(feedKg);
}

document.getElementById("feed-pl-stage").addEventListener("input", recomputeGrowthEstimate);
document.getElementById("feed-harvest-days").addEventListener("input", recomputeHarvest);
document.getElementById("feed-avg-weight").addEventListener("input", recomputeFeed);
document.getElementById("feed-pct").addEventListener("input", recomputeFeed);

// ===================== Service worker =====================
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/static/sw.js").catch(() => {});
  });
}

// ===================== Init =====================
startCamera();
