// Guarda el reconocedor de voz para bajarlo una sola vez y abre la app sin conexión.
const APP='readback-app-3',VOZ='readback-voz-1';
self.addEventListener('install',()=>self.skipWaiting());
self.addEventListener('activate',e=>e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(n=>n!==APP&&n!==VOZ).map(n=>caches.delete(n)))).then(()=>self.clients.claim())));
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);if(e.request.method!=='GET'||u.origin!==location.origin)return;
  if(u.pathname.includes('/voz/')&&!u.pathname.endsWith('oido.js'))e.respondWith(caches.open(VOZ).then(async c=>{const h=await c.match(e.request);if(h)return h;const r=await fetch(e.request);if(r.ok)c.put(e.request,r.clone()).catch(()=>{});return r}));
  else e.respondWith(fetch(e.request).then(r=>{if(r.ok){const k=r.clone();caches.open(APP).then(c=>c.put(e.request,k)).catch(()=>{})}return r}).catch(()=>caches.match(e.request)))});
