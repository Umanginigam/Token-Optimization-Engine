// parseResults.js — normalizes bench.json (Phase 5) or curve.json (Phase 3)
// into the shape BenchmarkChart / BenchmarkTable expect. Ported from the
// old web/js/parse.js.

// Engine significance strings -> dashboard verdicts.
//   '+ real' -> 'gain'    quality improved beyond the noise band
//   '- real' -> 'cost'    quality dropped beyond the noise band
//   'ns'     -> 'ns'      no change detected (see MDE; not proof of safety)
//   missing  -> 'unknown' no interval was saved — never shown as safe
export function toVerdict(significance) {
  if (significance === 'base') return 'base';
  if (significance === '+ real') return 'gain';
  if (significance === '- real') return 'cost';
  if (significance === 'ns') return 'ns';
  return 'unknown';
}

function fromBench(rows) {
  const base = rows.find((r) => r.significance === 'base') || rows[0];

  const points = rows
    .filter((r) => r.significance !== 'base')
    .map((r) => ({
      label: r.config,
      saved: r.tokens_saved_pct,
      f1: r.f1,
      d: r.f1_delta,
      sig: toVerdict(r.significance),
    }));

  const table = rows.map((r) => ({
    cfg: r.config,
    saved: r.tokens_saved_pct,
    d: r.f1_delta || 0,
    sig: toVerdict(r.significance),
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
      sig: toVerdict(p.f1_significance),
      ciLow: p.f1_delta_ci_low ?? null,
      ciHigh: p.f1_delta_ci_high ?? null,
      mde: p.f1_mde ?? null,
      rec: !!(rec && Math.abs(p.keep_ratio - rec.keep_ratio) < 1e-6),
    }));

  const table = obj.points.map((p) => ({
    cfg: p.keep_ratio >= 1 ? 'baseline' : 'keep ' + p.keep_ratio.toFixed(2),
    saved: p.tokens_saved_pct,
    d: p.f1_delta || 0,
    sig: p.keep_ratio >= 1 ? 'base' : toVerdict(p.f1_significance),
    ciLow: p.f1_delta_ci_low ?? null,
    ciHigh: p.f1_delta_ci_high ?? null,
    mde: p.f1_mde ?? null,
  }));

  return { kind: 'bench', title: 'your trim/cache sweep', baselineF1: baseF1, points, table };
}

export function parseResults(obj) {
  if (Array.isArray(obj) && obj[0] && 'config' in obj[0]) return fromBench(obj);
  if (obj && obj.points) return fromCurve(obj);
  throw new Error('unrecognized results file');
}
