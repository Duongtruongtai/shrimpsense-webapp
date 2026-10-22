// Service worker cho ShrimpSense PWA - cache "vo" giao dien tinh
// (HTML/CSS/JS/icon) VA toan bo tai nguyen suy luan AI client-side (model
// ONNX, nguong kich thuoc, thu vien onnxruntime-web) de app dung duoc
// NGOAI TUYEN hoan toan sau lan mo dau tien (xem Muc 1.4/3.6 bai bao).
// /api/* (quan ly ho giong) van KHONG cache vi la du lieu dong.
const CACHE_NAME = "shrimpsense-shell-v10";
const SHELL_FILES = [
  "/",
  "/static/style.css",
  "/static/script.js",
  "/static/icons/icon-192.png",
  "/static/icons/icon-512.png",
  "/static/js/merge.js",
  "/static/js/yolo.js",
  "/static/js/sizing.js",
  "/static/js/pipeline.js",
  "/static/js/app-bridge.js",
  "/static/app-models/yolo11n_best.onnx",
  "/static/app-models/size_thresholds.json",
  "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/ort.min.js",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_FILES)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  // Khong bao gio cache API - luon lay du lieu moi tu server. calibration.json
  // cung KHONG cache - file nay co the doi neu tram duoc hieu chinh lai
  // (scripts/calibrate_station.py), phai luon doc ban moi nhat.
  if (url.pathname.startsWith("/api/")) return;
  if (url.pathname.endsWith("/app-models/calibration.json")) return;

  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) return cached;
      return fetch(event.request)
        .then((res) => {
          // Cache-as-you-go: luu lai moi tai nguyen tai duoc thanh cong
          // (vd cac file .wasm cua onnxruntime-web khong nam san trong
          // SHELL_FILES) de lan sau dung ngoai tuyen duoc luon.
          if (res && res.ok) {
            const resClone = res.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, resClone)).catch(() => {});
          }
          return res;
        })
        .catch(() => cached);
    })
  );
});
