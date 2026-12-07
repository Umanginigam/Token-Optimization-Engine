import { motion } from 'framer-motion';

export function BenchmarkTable({ data }) {
  if (!data) return null;
  const rows = data.table || [];

  return (
    <div>
      <h3 className="font-mono text-[11px] tracking-[.16em] uppercase text-muted mb-3">Benchmark table</h3>
      <table className="w-full border-collapse text-[13px]">
        <thead>
          <tr>
            {['config', 'tok saved', 'F1 Δ', 'verdict'].map((h, i) => (
              <th key={h} className={'font-mono text-[10px] tracking-[.1em] uppercase text-faint font-medium py-2.5 px-2 border-b border-line ' + (i === 0 ? 'text-left' : 'text-right')}>
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <motion.tr key={i} initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: i * 0.04 }}>
              <td className="font-body font-medium text-ink py-2.5 px-2 border-b border-line text-left">{r.cfg}</td>
              <td className="font-mono py-2.5 px-2 border-b border-line text-right">{r.saved.toFixed(1)}%</td>
              <td className="font-mono py-2.5 px-2 border-b border-line text-right">
                {r.sig === 'base' ? '—' : (r.d >= 0 ? '+' : '') + r.d.toFixed(2)}
                {r.ciLow != null && r.ciHigh != null && (
                  <span className="block text-[10px] text-faint">
                    [{r.ciLow.toFixed(1)}, {r.ciHigh.toFixed(1)}]
                  </span>
                )}
              </td>
              <td className="py-2.5 px-2 border-b border-line text-right">
                <Verdict sig={r.sig} />
              </td>
            </motion.tr>
          ))}
        </tbody>
      </table>
      <p className="text-[11.5px] text-faint mt-3.5 leading-relaxed">
        <span className="font-mono text-mint">ns</span> = no quality change detected; the 95% interval spans zero.
        At small n that is not proof of safety — check the MDE. <span className="font-mono text-amber">real cost</span> =
        quality dropped beyond the noise band. <span className="font-mono text-sky">+ real</span> = quality
        improved beyond the noise band. <span className="font-mono text-muted">unknown</span> = no interval was
        saved for this point.
      </p>
    </div>
  );
}

function Verdict({ sig }) {
  const styles = {
    base: 'bg-white/[.05] text-muted',
    ns: 'bg-mint-soft text-mint',
    gain: 'bg-sky-soft text-sky',
    cost: 'bg-amber-soft text-amber',
    unknown: 'bg-white/[.05] text-faint',
  };
  const text = {
    base: 'baseline',
    ns: 'no loss detected',
    gain: '+ real gain',
    cost: 'real cost',
    unknown: 'unknown',
  };
  const key = styles[sig] ? sig : 'unknown';
  return (
    <span className={'font-mono text-[10.5px] px-2 py-0.5 rounded-full tracking-wide ' + styles[key]}>
      {text[key]}
    </span>
  );
}
