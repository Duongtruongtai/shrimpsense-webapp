const dropZone = document.getElementById("drop-zone");
const cameraInput = document.getElementById("file-input-camera");
const galleryInput = document.getElementById("file-input-gallery");
const cameraBtn = document.getElementById("camera-btn");
const galleryBtn = document.getElementById("gallery-btn");
const previewImg = document.getElementById("preview-img");
const dropHint = document.querySelector(".drop-zone-hint");
const detectBtn = document.getElementById("detect-btn");
const errorMsg = document.getElementById("error-msg");
const modelSelect = document.getElementById("model-select");
const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");
const samplesList = document.getElementById("samples-list");

const uploadSection = document.getElementById("upload-section");
const resultSection = document.getElementById("result-section");
const loadingSection = document.getElementById("loading-section");
const resetBtn = document.getElementById("reset-btn");

let currentFile = null;
let histChart = null;

function showError(msg) {
  errorMsg.textContent = msg;
  errorMsg.hidden = false;
}
function clearError() {
  errorMsg.hidden = true;
  errorMsg.textContent = "";
}

function setPreview(file) {
  currentFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.hidden = false;
  dropHint.hidden = true;
  detectBtn.disabled = false;
  clearError();
  [...samplesList.children].forEach((el) => el.classList.remove("selected"));
}

cameraBtn.addEventListener("click", () => cameraInput.click());
galleryBtn.addEventListener("click", () => galleryInput.click());
dropZone.addEventListener("click", () => galleryInput.click());

cameraInput.addEventListener("change", () => {
  if (cameraInput.files && cameraInput.files[0]) setPreview(cameraInput.files[0]);
});
galleryInput.addEventListener("change", () => {
  if (galleryInput.files && galleryInput.files[0]) setPreview(galleryInput.files[0]);
});

["dragover", "dragenter"].forEach((evt) =>
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  })
);
dropZone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files && e.dataTransfer.files[0];
  if (file) setPreview(file);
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
        setPreview(file);
        [...samplesList.children].forEach((el) => el.classList.remove("selected"));
        img.classList.add("selected");
      });
      samplesList.appendChild(img);
    });
  } catch (e) {
    // khong co mau, bo qua yen lang
  }
}
loadSamples();

detectBtn.addEventListener("click", async () => {
  if (!currentFile) return;
  clearError();
  uploadSection.hidden = true;
  loadingSection.hidden = false;

  const form = new FormData();
  form.append("file", currentFile);
  form.append("model", modelSelect.value);
  form.append("conf", confSlider.value);

  try {
    const res = await fetch("/api/detect", { method: "POST", body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Loi khong xac dinh" }));
      throw new Error(err.detail || "Loi khong xac dinh");
    }
    const data = await res.json();
    renderResult(data);
    loadingSection.hidden = true;
    resultSection.hidden = false;
  } catch (e) {
    loadingSection.hidden = true;
    uploadSection.hidden = false;
    showError("Loi: " + e.message);
  }
});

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
  if (data.num_tiles > 1) {
    const saved = data.num_raw_detections_before_merge - data.total_count;
    info.textContent =
      `Ảnh lớn (${data.image_width}×${data.image_height}px) được xử lý bằng pipeline cắt ${data.num_tiles} mảnh ` +
      `chồng lấp + gộp Soft-NMS (loại ${saved} phát hiện trùng lặp ở biên mảnh).`;
    info.hidden = false;
  } else {
    info.hidden = true;
  }
}

function renderHistogram(values) {
  const canvas = document.getElementById("hist-chart");
  if (typeof Chart === "undefined") {
    // CDN Chart.js khong tai duoc (vi du mat mang tren dien thoai) - bo qua
    // bieu do, cac so lieu khac (tong dem, breakdown kich thuoc) van hien thi binh thuong.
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
    data: {
      labels,
      datasets: [
        {
          label: "Số lượng",
          data: bins,
          backgroundColor: "#f5820b",
          borderRadius: 4,
        },
      ],
    },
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

resetBtn.addEventListener("click", () => {
  currentFile = null;
  previewImg.hidden = true;
  previewImg.src = "";
  dropHint.hidden = false;
  detectBtn.disabled = true;
  cameraInput.value = "";
  galleryInput.value = "";
  [...samplesList.children].forEach((el) => el.classList.remove("selected"));
  resultSection.hidden = true;
  uploadSection.hidden = false;
});

if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/static/sw.js").catch(() => {
      // Khong chan trang neu dang ky that bai (vd: dang chay qua http
      // khong phai localhost/https - PWA yeu cau boi canh bao mat)
    });
  });
}
