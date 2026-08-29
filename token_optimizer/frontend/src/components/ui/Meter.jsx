import { motion } from 'framer-motion';
import * as Fmt from '../../lib/format.js';

const TICKS = Array.from({ length: 40 });

/** The signature piece: an animated fill bar + before/after/saved readouts.
 * `before`/`after` are token counts; the bar's width and every number
 * animate to their new value instead of snapping. */
export function Meter({ before, after, label = 'Token meter' }) {
  const saved = Math.max(0, before - after);
  const pct = before ? saved / before : 0;
  const keptPct = before ? (after / before) * 100 : 100;

  return (
    <div>
      <div className="mb-2.5 flex items-baseline justify-between">
        <span className="font-mono text-[11px] tracking-[.14em] uppercase text-muted">{label}</span>
        <motion.span
          key={Math.round(pct * 100)}
          initial={{ opacity: 0.3 }}
          animate={{ opacity: 1 }}
          className="font-mono text-[15px] font-bold text-mint"
        >
          {pct > 0 ? '−' : ''}{Math.round(pct * 100)}% tokens
        </motion.span>
      </div>

      <div className="relative h-[34px] rounded-lg bg-bg2 border border-line2 overflow-hidden">
        <motion.div
          animate={{ width: `${keptPct}%` }}
          transition={{ duration: 0.6, ease: [0.2, 0.7, 0.2, 1] }}
          className="absolute inset-y-0 left-0 bg-mint-soft border-r-2 border-mint"
        />
        <div className="absolute inset-0 flex justify-between px-0.5 pointer-events-none">
          {TICKS.map((_, i) => (
            <i key={i} className="w-px bg-line2" />
          ))}
        </div>
        <div className="absolute right-2.5 top-1/2 -translate-y-1/2 font-mono text-[11px] text-mint tracking-[.06em]">
          {pct > 0 ? `−${Math.round(pct * 100)}% sent` : 'full context'}
        </div>
      </div>

      <div className="mt-4 grid grid-cols-3 gap-2.5">
        <Readout k="Tokens before" v={before} />
        <Readout k="Tokens after" v={after} good />
        <Readout k="Saved" v={saved} good />
      </div>
    </div>
  );
}

function Readout({ k, v, good }) {
  return (
    <div className="rounded-[10px] border border-line bg-bg2 px-3.5 py-3">
      <div className="font-mono text-[10px] tracking-[.12em] uppercase text-faint">{k}</div>
      <motion.div
        key={v}
        initial={{ opacity: 0.4, y: -2 }}
        animate={{ opacity: 1, y: 0 }}
        className={'mt-1.5 font-mono text-[22px] font-bold tracking-tight ' + (good ? 'text-mint' : 'text-ink')}
      >
        {Fmt.number(v)} <small className="text-muted text-xs font-medium">tok</small>
      </motion.div>
    </div>
  );
}
