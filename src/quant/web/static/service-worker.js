/* Quant Monitor service worker: caches the static app shell for offline/installable use.
 *
 * Live market data (REST /api/* and the /ws/snapshot WebSocket) is intentionally NOT
 * cached: it is always fetched from the network. When offline, the cached shell still
 * loads and the dashboard shows its offline/connection error banner.
 */

const CACHE_NAME = "quant-monitor-shell-v12";
const SHELL_ASSETS = [
  "/",
  "/static/styles.css",
  "/static/app.js",
  "/static/manifest.webmanifest",
  "/static/icon-192.png",
  "/static/icon-512.png",
  "/static/icon-maskable-512.png",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then((cache) =>
        Promise.all(
          SHELL_ASSETS.map((asset) =>
            fetch(new Request(asset, { cache: "reload" })).then((resp) => {
              if (!resp || !resp.ok || resp.type !== "basic") {
                throw new Error(
                  `Failed to precache ${asset}: ${resp ? resp.status : "no response"}`
                );
              }
              return cache.put(asset, resp);
            })
          )
        )
      )
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
      )
      .then(() => self.clients.claim())
  );
});

function _offlineFallbackResponse() {
  return new Response("Offline", {
    status: 503,
    statusText: "Service Unavailable",
    headers: { "Content-Type": "text/plain; charset=utf-8" },
  });
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  if (req.method !== "GET") return;

  const url = new URL(req.url);

  // Only handle same-origin requests.
  if (url.origin !== self.location.origin) {
    return;
  }

  // Never intercept API or WebSocket traffic.
  if (url.pathname.startsWith("/api/") || url.pathname.startsWith("/ws/")) {
    return;
  }

  // App-shell navigation: network-first, fall back to the cached shell on error/offline.
  if (req.mode === "navigate") {
    event.respondWith(
      fetch(req)
        .then((resp) => {
          if (resp && resp.ok && resp.type === "basic") {
            const copy = resp.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put("/", copy));
            return resp;
          }
          return caches.match("/").then((cached) => cached || resp || _offlineFallbackResponse());
        })
        .catch(() =>
          caches.match("/").then((cached) => cached || _offlineFallbackResponse())
        )
    );
    return;
  }

  // Static assets: network-first, falling back to the cached shell. This keeps the
  // live dashboard fresh when online while still loading from cache when offline.
  const cacheKey = new URL(req.url);
  cacheKey.search = "";
  event.respondWith(
    fetch(req)
      .then((resp) => {
        if (resp && resp.ok && resp.type === "basic") {
          const copy = resp.clone();
          caches.open(CACHE_NAME).then((cache) => cache.put(cacheKey, copy));
          return resp;
        }
        return caches
          .match(cacheKey)
          .then((cached) => cached || resp || _offlineFallbackResponse());
      })
      .catch(() =>
        caches.match(cacheKey).then((cached) => cached || _offlineFallbackResponse())
      )
  );
});
