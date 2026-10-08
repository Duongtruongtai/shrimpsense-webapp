// Service worker toi gian cho ShrimpSense PWA - chi cache "vo" giao dien
// tinh (HTML/CSS/JS/icon) de mo app nhanh hon va co bieu tuong ngoai man
// hinh chinh; KHONG cache /api/* vi ket qua detect la du lieu dong.
const CACHE_NAME = "shrimpsense-shell-v2";
const SHELL_FILES = [
  "/",
  "/static/style.css",
  "/static/script.js",
  "/static/icons/icon-192.png",
  "/static/icons/icon-512.png",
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
  // Khong bao gio cache API - luon lay du lieu moi tu server
  if (url.pathname.startsWith("/api/")) return;

  event.respondWith(
    caches.match(event.request).then((cached) => {
      if (cached) return cached;
      return fetch(event.request).catch(() => cached);
    })
  );
});
