// The website's offline helper (a "service worker"): the browser runs it alongside the page and asks it for
// every file the page loads. The page's "Save for offline" button puts the files in a cache on the phone
// (see saveOffline in website.html); this hands them back from there when there's no connection.
//
//   clips, checks, Essentia   never change once made (a new clip gets a new name), so the saved copy is used first
//   everything else           (the page, the answers, the model) is fetched fresh when online, so a rebuild shows
//                             up, and the saved copy is used when the network fails or takes over 4 seconds

const CACHE = "ragam-files";
const FIXED = /\/(clips|checks)\/|essentia/;

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", event => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", event => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== location.origin) return;     // answers to the form go straight out
  event.respondWith(FIXED.test(url.pathname) ? savedFirst(event.request) : freshFirst(event.request));
});

async function saved(request) {
  const cache = await caches.open(CACHE);
  const kept = await cache.match(request, {ignoreSearch: true});
  if (kept || request.mode !== "navigate") return kept;
  return cache.match(new URL("index.html", self.registration.scope).href);      // "./" is the page itself
}

async function savedFirst(request) {
  return (await saved(request)) || fetch(request);
}

async function freshFirst(request) {
  const asked = fetch(request);
  const late = new Promise(resolve => setTimeout(() => resolve("late"), 4000));
  try {
    const reply = await Promise.race([asked, late]);
    if (reply !== "late" && reply.ok) {
      const cache = await caches.open(CACHE);
      // Keep the fresh copy, but only of files already saved (so friends who never press Save store nothing).
      if (await cache.match(request, {ignoreSearch: true})) await cache.put(request, reply.clone());
      return reply;
    }
  } catch (e) { /* offline */ }
  return (await saved(request)) || asked;     // nothing saved: wait for the network after all
}
