import { useMemo, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { useResults } from '../hooks/useResults.js';
import { Leaderboard } from './dashboard/Leaderboard.jsx';
import { BenchmarkChart } from './dashboard/BenchmarkChart.jsx';
import { BenchmarkTable } from './dashboard/BenchmarkTable.jsx';
import { CostCalculator } from './dashboard/CostCalculator.jsx';
import { parseResults } from '../lib/parseResults.js';
import { SAMPLE_BENCHMARK } from '../lib/sampleData.js';

const reveal = {
  hidden: { opacity: 0, y: 20 },
  show: { opacity: 1, y: 0, transition: { duration: 0.5, ease: [0.16, 0.8, 0.28, 1] } },
};

export function DashboardView({ engine }) {
  const results = useResults(engine.connected);
  const [uploaded, setUploaded] = useState(null);
  const [uploadNote, setUploadNote] = useState('');
  const fileRef = useRef(null);

  const chartData = useMemo(() => {
    if (uploaded) return uploaded;
    const auto = results && (results.bench || results.curve);
    if (auto) {
      try {
        const parsed = parseResults(results.bench || results.curve);
        return { ...parsed, title: 'auto-loaded from results/ — live from the engine' };
      } catch { /* fall through to sample */ }
    }
    return SAMPLE_BENCHMARK;
  }, [uploaded, results]);

  function onFile(e) {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = parseResults(JSON.parse(reader.result));
        setUploaded(parsed);
        setUploadNote(`loaded ${file.name} — showing your real numbers`);
      } catch {
        setUploadNote("couldn't read that file — expected curve.json or bench.json");
      }
    };
    reader.readAsText(file);
  }

  return (
    <div className="pb-24">
      <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} className="mb-10">
        <div className="font-mono text-[11px] tracking-[.22em] uppercase text-mint font-medium">
          The proof, not the pitch
        </div>
        <h1 className="font-display font-semibold text-[clamp(28px,4.5vw,42px)] tracking-tight mt-3">
          Every optimizer, measured
        </h1>
        <p className="text-muted max-w-[60ch] mt-2">
          Written by the benchmark scripts themselves — <span className="font-mono text-ink/80">results/*.json</span>,
          refreshed every time you run one. Re-run any <span className="font-mono text-ink/80">run_*.py</span> and
          this updates.
        </p>
      </motion.div>

      <motion.section variants={reveal} initial="hidden" whileInView="show" viewport={{ once: true, margin: '-60px' }} className="mb-14">
        <h2 className="font-display font-semibold text-xl mb-4">The leaderboard</h2>
        <Leaderboard entries={results ? results.leaderboard : null} />
      </motion.section>

      <motion.section variants={reveal} initial="hidden" whileInView="show" viewport={{ once: true, margin: '-60px' }} className="mb-14">
        <h2 className="font-display font-semibold text-xl mb-1">Savings vs quality — with confidence</h2>
        <p className="text-muted text-sm max-w-[60ch] mb-5">
          A point sits high (quality held) and far right (tokens saved) when the strategy is working.
        </p>
        <div className="grid lg:grid-cols-[1.15fr_.85fr] gap-4">
          <div className="rounded bg-gradient-to-b from-panel to-panel2 border border-line p-5">
            <BenchmarkChart data={chartData} />
            <div className="font-mono text-[11px] text-faint text-center mt-2 tracking-wide">{chartData.title}</div>
            <div className="flex items-center gap-3 flex-wrap mt-4">
              <button
                onClick={() => fileRef.current.click()}
                className="font-mono text-xs tracking-wide text-ink bg-bg2 border border-line2 rounded-lg px-3.5 py-2 hover:border-mint-line transition"
              >
                Load your results ↑
              </button>
              <input ref={fileRef} type="file" accept="application/json" hidden onChange={onFile} />
              <span className="text-[11.5px] text-faint">{uploadNote || 'reads curve.json (sweep) or bench.json (Phase 5 table)'}</span>
            </div>
          </div>
          <div className="rounded bg-gradient-to-b from-panel to-panel2 border border-line p-5">
            <BenchmarkTable data={chartData} />
          </div>
        </div>
      </motion.section>

      <motion.section variants={reveal} initial="hidden" whileInView="show" viewport={{ once: true, margin: '-60px' }}>
        <h2 className="font-display font-semibold text-xl mb-1">What this saves per month</h2>
        <p className="text-muted text-sm max-w-[60ch] mb-5">Plug in your own numbers — not tied to the sandbox above.</p>
        <CostCalculator />
      </motion.section>
    </div>
  );
}
