// ===================== State =====================
let currentPondId = null;
let currentPondName = null;
let currentFile = null;
let lastResult = null;
let histChart = null;
let donutChart = null;
let cameraStream = null;
let pendingDeleteRecordId = null;

// ===================== Navigation =====================
const screens = ["screen-capture", "screen-ponds", "screen-pond-detail", "screen-loading", "screen-result"];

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
    item.querySelector(".timeline-delete-bg").addEventListener("click", () => openDeleteConfirm(r.id));
    attachSwipeToDelete(cardEl, r.id);
    list.appendChild(item);
  });
}

function attachSwipeToDelete(cardEl, recordId) {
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

function openDeleteConfirm(recordId) {
  pendingDeleteRecordId = recordId;
  document.getElementById("modal-confirm-delete").hidden = false;
}
document.getElementById("cancel-delete-record").addEventListener("click", () => {
  document.getElementById("modal-confirm-delete").hidden = true;
  pendingDeleteRecordId = null;
  loadHistory(); // snap moi the ve vi tri dong lai
});
document.getElementById("confirm-delete-record").addEventListener("click", async () => {
  if (pendingDeleteRecordId == null) return;
  await fetch(`/api/ponds/${currentPondId}/stocking/${pendingDeleteRecordId}`, { method: "DELETE" });
  pendingDeleteRecordId = null;
  document.getElementById("modal-confirm-delete").hidden = true;
  await loadHistory();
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
async function runDetection() {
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
    if (e instanceof TypeError) {
      // fetch() nem TypeError khi khong ket noi duoc server (mat mang,
      // link hong/het han...) - "Failed to fetch" rat kho hieu voi
      // nguoi dung thuong, thay bang thong bao ro nghia hon.
      showError("Không kết nối được tới máy chủ. Kiểm tra lại mạng, hoặc link đang dùng có thể đã hết hạn.");
    } else {
      showError("Lỗi: " + e.message);
    }
  }
}

// ===================== Result dashboard =====================
function renderResult(data) {
  document.getElementById("result-img").src = "data:image/jpeg;base64," + data.annotated_image_base64;
  resetZoom();
  document.getElementById("stat-total").textContent = data.total_count;
  document.getElementById("stat-mean").textContent = data.mean_relative_size_px;
  document.getElementById("zero-hint").hidden = data.total_count > 0;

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
  if (data.inference_strategy === "tiled" && data.num_tiles > 1) {
    info.textContent = `Ảnh lớn (${data.image_width}×${data.image_height}px) được xử lý bằng cắt ${data.num_tiles} mảnh chồng lấp.`;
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

document.getElementById("export-pdf-btn").addEventListener("click", () => {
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
  document.getElementById("stocking-quantity").value = lastResult.total_count;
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
        }
      : null,
  });
  document.getElementById("modal-save-stocking").hidden = true;

  if (currentPondId) {
    await loadHistory();
    showScreen("screen-pond-detail");
  } else {
    goHome();
  }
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
startCamera();
