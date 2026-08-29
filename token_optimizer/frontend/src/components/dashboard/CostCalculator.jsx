import { useState } from 'react';
import { motion } from 'framer-motion';
import * as Fmt from '../../lib/format.js';

/** A standalone "translate % saved into $/month" tool — deliberately NOT
 * wired to the sandbox's live state, so it's one honest, simple calculator
 * rather than a fifth thing competing for attention up in the sandbox. */
export function CostCalculator() {
  const [savedPct, setSavedPct] = useState(50);
  const [price, setPrice] = useState(0.15);
  const [requestsPerDay, setRequestsPerDay] = useState(50000);
  const [avgTokens, setAvgTokens] = useState(600);

  const monthlyRequests = requestsPerDay * 30;
  const costBefore = (monthlyRequests * avgTokens) / 1e6 * price;
  const costAfter = costBefore * (1 - savedPct / 100);
  const saved = Math.max(0, costBefore - costAfter);

  return (
    <div className="rounded bg-gradient-to-b from-panel to-panel2 border border-line p-6">
      <div className="grid sm:grid-cols-4 gap-4 mb-6">
        <NumField label="Tokens saved %" value={savedPct} onChange={setSavedPct} suffix="%" />
        <NumField label="$ / 1M input tokens" value={price} onChange={setPrice} step="0.01" />
        <NumField label="Requests / day" value={requestsPerDay} onChange={setRequestsPerDay} />
        <NumField label="Avg tokens / request" value={avgTokens} onChange={setAvgTokens} />
      </div>

      <div className="grid sm:grid-cols-3 gap-4 items-end">
        <Stat label="Monthly spend · before" value={Fmt.money(costBefore)} />
        <Stat label="Monthly spend · after" value={Fmt.money(costAfter)} good />
        <div>
          <div className="font-mono text-[10px] tracking-[.12em] uppercase text-faint">You stop paying</div>
          <motion.div key={saved} initial={{ opacity: 0.3, y: -3 }} animate={{ opacity: 1, y: 0 }} className="font-mono font-bold text-[clamp(30px,5vw,44px)] text-mint tracking-tight leading-none mt-1.5">
            {Fmt.money(saved)}<small className="text-muted text-sm font-medium ml-1">/mo</small>
          </motion.div>
        </div>
      </div>

      <p className="text-[11.5px] text-faint mt-5">
        Estimate only — input-token cost, at your own savings %. Output tokens and caching gains stack on top.
        Reproduce it for real with <span className="font-mono">run_bench.py</span>.
      </p>
    </div>
  );
}

function NumField({ label, value, onChange, suffix, step }) {
  return (
    <div>
      <label className="block text-[11px] text-faint mb-1.5">{label}</label>
      <div className="relative">
        <input
          type="number"
          step={step}
          value={value}
          onChange={(e) => onChange(+e.target.value)}
          className="w-full font-mono text-[13px] rounded-lg border border-line2 bg-bg2 px-3 py-2 text-ink focus:outline-none focus:border-mint-line"
        />
        {suffix && <span className="absolute right-3 top-1/2 -translate-y-1/2 text-faint text-xs">{suffix}</span>}
      </div>
    </div>
  );
}

function Stat({ label, value, good }) {
  return (
    <div>
      <div className="font-mono text-[10px] tracking-[.12em] uppercase text-faint">{label}</div>
      <div className={'font-mono text-[26px] font-bold mt-1.5 ' + (good ? 'text-mint' : 'text-ink')}>{value}</div>
    </div>
  );
}
