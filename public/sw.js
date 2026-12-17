/**
 * TriageLens Offline Service Worker
 *
 * Caching strategy:
 *   - Network-only (never cached): /version.json, *.apk, /api/*, /sw.js, cross-origin APIs
 *   - Network-first (with offline shell fallback): HTML navigations (/ and /app)
 *   - Cache-first (offline-ready): /mediapipe/** and /assets/**
 *   - Stale-while-revalidate: remaining same-origin static assets
 */

const CACHE_NAME = 'triagelens-core-v17';
const CORE_PRECACHE_ASSETS = [
  '/',
  '/index.html',
  '/manifest.webmanifest',
];
const OPTIONAL_PRECACHE_ASSETS = [
  '/app',
  '/mediapipe/face_mesh/face_mesh.binarypb',
  '/mediapipe/face_mesh/face_mesh_solution_packed_assets.data',
  '/mediapipe/face_mesh/face_mesh_solution_packed_assets_loader.js',
  '/mediapipe/face_mesh/face_mesh_solution_simd_wasm_bin.data',
  '/mediapipe/face_mesh/face_mesh_solution_simd_wasm_bin.js',
  '/mediapipe/face_mesh/face_mesh_solution_simd_wasm_bin.wasm',
  '/mediapipe/face_mesh/face_mesh_solution_wasm_bin.js',
  '/mediapipe/face_mesh/face_mesh_solution_wasm_bin.wasm',
];

function isBypassedPath(pathname, request) {
  if (request.cache === 'no-store') return true;
  if (pathname === '/version.json') return true;
  if (pathname === '/sw.js') return true;
  if (pathname.endsWith('.apk')) return true;
  if (pathname.startsWith('/api/')) return true;
  return false;
}

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches
      .open(CACHE_NAME)
      .then(async (cache) => {
        await cache.addAll(CORE_PRECACHE_ASSETS).catch(() => {});
        await Promise.allSettled(
          OPTIONAL_PRECACHE_ASSETS.map((assetUrl) => cache.add(assetUrl))
        );
      })
      .then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((cacheNames) =>
        Promise.all(
          cacheNames
            .filter((name) => name !== CACHE_NAME)
            .map((name) => caches.delete(name))
        )
      )
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);

  // Skip cross-origin requests (e.g., Gemini, OpenRouter, GitHub APK redirects, Google Fonts)
  if (url.origin !== self.location.origin) {
    return;
  }

  // Never intercept or cache manifests, APK installers, API routes, or SW script itself
  if (isBypassedPath(url.pathname, event.request)) {
    return;
  }

  // 1. Navigation requests (/ and /app): Network-First so new deployments don't break hashed assets
  if (
    event.request.mode === 'navigate' ||
    url.pathname === '/app' ||
    url.pathname.startsWith('/app/')
  ) {
    event.respondWith(
      fetch(event.request)
        .then((networkResponse) => {
          if (networkResponse && networkResponse.status === 200 && networkResponse.type === 'basic') {
            const copy = networkResponse.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
          }
          return networkResponse;
        })
        .catch(async () => {
          return (
            (await caches.match(event.request)) ||
            (await caches.match('/index.html')) ||
            (await caches.match('/')) ||
            new Response('Offline', { status: 503, statusText: 'Service Unavailable' })
          );
        })
    );
    return;
  }

  // 2. MediaPipe WASM/model assets & hashed Vite bundles: Cache-First for reliable offline scans
  if (url.pathname.startsWith('/mediapipe/') || url.pathname.startsWith('/assets/')) {
    event.respondWith(
      caches.match(event.request).then((cachedResponse) => {
        if (cachedResponse) {
          return cachedResponse;
        }
        return fetch(event.request)
          .then((networkResponse) => {
            if (networkResponse && networkResponse.status === 200 && networkResponse.type === 'basic') {
              const copy = networkResponse.clone();
              caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
            }
            return networkResponse;
          })
          .catch(() => new Response('Network unavailable', { status: 503, statusText: 'Service Unavailable' }));
      })
    );
    return;
  }

  // 3. Other same-origin static assets: Stale-While-Revalidate
  event.respondWith(
    caches.match(event.request).then((cachedResponse) => {
      const networkPromise = fetch(event.request)
        .then((networkResponse) => {
          if (networkResponse && networkResponse.status === 200 && networkResponse.type === 'basic') {
            const copy = networkResponse.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(event.request, copy));
          }
          return networkResponse;
        })
        .catch(() => cachedResponse || new Response('Network unavailable', { status: 503, statusText: 'Service Unavailable' }));

      return cachedResponse || networkPromise;
    })
  );
});
