import { motion } from 'framer-motion';

export function Leaderboard({ entries }) {
  if (!entries || !entries.length) {
    return (
      <div className="rounded bg-panel2 border border-line px-6 py-8 text-center text-faint text-[13px]">
        No results yet — run any <span className="font-mono">benchmarks/run_*.py</span> script to populate this.
      </div>
    );
  }

  const max = Math.max(...entries.map((e) => e.tokens_saved_pct || 0), 1);
  const sorted = [...entries].sort((a, b) => (b.tokens_saved_pct || 0) - (a.tokens_saved_pct || 0));

  return (
    <div className="flex flex-col gap-px bg-line border border-line rounded overflow-hidden">
      {sorted.map((e, i) => {
        const pct = e.tokens_saved_pct || 0;
        const width = Math.max(2, (pct / max) * 100);
        const emHeld = Math.abs((e.em_after ?? 0) - (e.em_before ?? 0)) < 0.01;
        const f1Held = Math.abs((e.f1_after ?? 0) - (e.f1_before ?? 0)) < 0.01;
        const held = emHeld && f1Held;

        return (
          <motion.div
            key={e.optimizer || e.label}
            initial={{ opacity: 0, x: -16 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true, margin: '-40px' }}
            transition={{ delay: i * 0.07, duration: 0.4, ease: [0.16, 0.8, 0.28, 1] }}
            title={e.config || ''}
            className="grid grid-cols-[170px_1fr_66px_auto] items-center gap-4 px-5 py-3.5 bg-panel2 max-md:grid-cols-1 max-md:gap-2"
          >
            <div className="text-[13.5px] font-semibold">{e.label || e.optimizer}</div>

            <div className="h-4 rounded bg-bg2 relative overflow-hidden">
              <motion.div
                initial={{ width: 0 }}
                whileInView={{ width: `${width}%` }}
                viewport={{ once: true }}
                transition={{ delay: i * 0.07 + 0.15, duration: 0.8, ease: [0.16, 0.8, 0.28, 1] }}
                className="absolute inset-y-0 left-0 rounded bg-mint"
              />
            </div>

            <div className="font-mono text-[14px] text-right font-semibold">{pct.toFixed(1)}%</div>

            <div className="flex items-center gap-2.5 flex-wrap justify-end max-md:justify-start">
              <span
                className={
                  'font-mono text-[10px] px-2 py-0.5 rounded-full tracking-wide ' +
                  (held ? 'bg-mint-soft text-mint' : 'bg-amber-soft text-amber')
                }
              >
                {held ? 'quality held' : 'quality cost — see config'}
              </span>
              <span className="font-mono text-[10.5px] text-faint whitespace-nowrap">
                {e.real_model ? e.model : e.model + ' · offline estimate'} · n={e.n}
              </span>
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}
