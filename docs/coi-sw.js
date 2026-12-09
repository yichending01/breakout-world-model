// A service worker that adds two response headers to this site's pages, and does nothing else.
//
// Why: the model runs several times faster on more than one thread, and a browser only allows
// threads (SharedArrayBuffer) on a page served with these two headers. A static host such as
// GitHub Pages cannot set headers, so this worker adds them on the way through. It is registered
// only when a reader presses Play (see demo.js); the page then reloads once, under the worker.
//
// With these headers the page may only load things from other sites that allow it (CORS, or a
// Cross-Origin-Resource-Policy header). Everything this page uses is its own, apart from the
// ONNX runtime on jsDelivr, which sends that header.

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.cache === "only-if-cached" && request.mode !== "same-origin") return; // a browser quirk: such requests cannot be refetched
  event.respondWith(
    fetch(request).then((response) => {
      if (response.status === 0) return response; // an opaque response from another site: cannot be changed
      const headers = new Headers(response.headers);
      headers.set("Cross-Origin-Opener-Policy", "same-origin");
      headers.set("Cross-Origin-Embedder-Policy", "require-corp");
      return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
    })
  );
});
