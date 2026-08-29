import { useEffect, useState } from 'react';
import { health } from '../lib/api.js';

/** Polls /api/health once on mount. Everything in the app degrades
 * gracefully if this never resolves — server.py just isn't running. */
export function useEngine() {
  const [state, setState] = useState({ checked: false, connected: false, embeddings: false });

  useEffect(() => {
    let cancelled = false;
    health().then((h) => {
      if (cancelled) return;
      setState({ checked: true, connected: !!h, embeddings: !!(h && h.embeddings) });
    });
    return () => { cancelled = true; };
  }, []);

  return state;
}
