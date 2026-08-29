// api.js — talks to the Python engine (server.py) on the same origin.
// In dev, Vite proxies /api to http://127.0.0.1:8000 (see vite.config.js);
// in production this IS the same origin, since server.py serves the built app.

async function post(path, payload) {
  const r = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!r.ok) throw new Error(`engine ${path} failed`);
  return r.json();
}

export async function health() {
  try {
    const r = await fetch('/api/health');
    if (!r.ok) return null;
    return await r.json();
  } catch {
    return null;
  }
}

export async function results() {
  try {
    const r = await fetch('/api/results');
    if (!r.ok) return null;
    return await r.json();
  } catch {
    return null;
  }
}

export const trim = (payload) => post('/api/trim', payload);
export const dedup = (payload) => post('/api/dedup', payload);
export const rag = (payload) => post('/api/rag', payload);
export const distill = (payload) => post('/api/distill', payload);
export const cacheCheck = (payload) => post('/api/cache_check', payload);
