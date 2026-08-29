// parseResults.js — normalizes bench.json (Phase 5) or curve.json (Phase 3)
// into the shape BenchmarkChart / BenchmarkTable expect. Ported from the
// old web/js/parse.js.

function fromBench(rows) {
  const base = rows.find((r) => r.significance === 'base') || rows[0];

  const points = rows
    .filter((r) => r.significance !== 'base')
    .map((r) => ({
      label: r.config,
      saved: r.tokens_saved_pct,
      f1: r.f1,
      d: r.f1_delta,
      sig: r.significance === 'ns' ? 'ns' : 'real',
    }));

  const table = rows.map((r) => ({
    cfg: r.config,
    saved: r.tokens_saved_pct,
    d: r.f1_delta || 0,
    sig: r.significance === 'base' ? 'base' : r.significance === 'ns' ? 'ns' : 'real',
  }));

  return { kind: 'bench', title: 'Phase 5 benchmark', baselineF1: base.f1, points, table };
}

function fromCurve(obj) {
  const baseF1 = (obj.baseline && obj.baseline.f1) ?? obj.points[0].f1;
  const rec = obj.recommended;

  const points = obj.points
    .filter((p) => p.tokens_saved_pct > 0.01)
    .map((p) => ({
      label: p.keep_ratio != null ? p.keep_ratio.toFixed(2) : '',
      saved: p.tokens_saved_pct,
      f1: p.f1,
      d: p.f1_delta || 0,
      sig: 'ns',
      rec: !!(rec && Math.abs(p.keep_ratio - rec.keep_ratio) < 1e-6),
    }));

  const table = obj.points.map((p) => ({
    cfg: p.keep_ratio >= 1 ? 'baseline' : 'keep ' + p.keep_ratio.toFixed(2),
    saved: p.tokens_saved_pct,
    d: p.f1_delta || 0,
    sig: p.keep_ratio >= 1 ? 'base' : 'ns',
  }));

  return { kind: 'bench', title: 'your trim/cache sweep', baselineF1: baseF1, points, table };
}

export function parseResults(obj) {
  if (Array.isArray(obj) && obj[0] && 'config' in obj[0]) return fromBench(obj);
  if (obj && obj.points) return fromCurve(obj);
  throw new Error('unrecognized results file');
}
