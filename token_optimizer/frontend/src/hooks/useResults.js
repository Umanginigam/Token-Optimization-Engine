import { useEffect, useState } from 'react';
import { results } from '../lib/api.js';

/** Fetches /api/results once the engine is up. Returns
 * { curve, bench, leaderboard } — any of which may be null/empty if the
 * corresponding benchmarks/run_*.py hasn't been run yet. */
export function useResults(engineConnected) {
  const [data, setData] = useState(null);

  useEffect(() => {
    if (!engineConnected) return;
    let cancelled = false;
    results().then((r) => { if (!cancelled) setData(r); });
    return () => { cancelled = true; };
  }, [engineConnected]);

  return data;
}
