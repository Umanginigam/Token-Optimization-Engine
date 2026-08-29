import { useState } from 'react';
import { motion } from 'framer-motion';
import { TrimPanel } from './panels/TrimPanel.jsx';
import { DedupPanel } from './panels/DedupPanel.jsx';
import { RagPanel } from './panels/RagPanel.jsx';
import { DistillPanel } from './panels/DistillPanel.jsx';
import { CachePanel } from './panels/CachePanel.jsx';

const TABS = [
  { id: 'trim', label: 'Trim', Panel: TrimPanel },
  { id: 'dedup', label: 'Dedup', Panel: DedupPanel },
  { id: 'rag', label: 'Token-Aware RAG', Panel: RagPanel },
  { id: 'distill', label: 'Prompt Distill', Panel: DistillPanel },
  { id: 'cache', label: 'Cache', Panel: CachePanel },
];

export function SandboxView({ engine }) {
  const [active, setActive] = useState('trim');
  const ActivePanel = TABS.find((t) => t.id === active).Panel;

  return (
    <section>
      <motion.div initial={{ opacity: 0, y: 14 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4 }}>
        <div className="font-mono text-[11px] tracking-[.22em] uppercase text-mint font-medium">
          Same answers, fewer tokens — measured, not claimed
        </div>
        <h1 className="font-display font-semibold text-[clamp(30px,5vw,48px)] leading-[1.03] tracking-tight mt-4 mb-3 max-w-[16ch]">
          Watch the prompt shrink and the bill <span className="text-mint">drop.</span>
        </h1>
        <p className="text-[17px] text-muted max-w-[56ch]">
          Pick an optimizer, edit the sample, and watch the real engine respond — every number
          here is reproducible from the harness, quality checks included.
        </p>
      </motion.div>

      <div className="flex gap-0.5 mt-8 border-b border-line flex-wrap" role="tablist">
        {TABS.map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={active === t.id}
            onClick={() => setActive(t.id)}
            className={
              'relative font-mono text-xs tracking-wide px-4 py-2.5 top-px transition-colors ' +
              (active === t.id ? 'text-mint' : 'text-muted hover:text-ink')
            }
          >
            {t.label}
            {active === t.id && (
              <motion.div layoutId="tab-underline" className="absolute left-0 right-0 -bottom-px h-0.5 bg-mint" />
            )}
          </button>
        ))}
      </div>

      {/* Enter-only animation, no AnimatePresence/exit choreography: with an
          exit animation queued (mode="wait" OR concurrent-with-exit), fast
          successive tab clicks can race and leave the panel unmounted with
          nothing queued to replace it. Swapping instantly and animating only
          the entrance has no such race — verified against real rapid
          clicking, not just a single switch. */}
      <motion.div
        key={active}
        initial={{ opacity: 0, x: 8 }}
        animate={{ opacity: 1, x: 0 }}
        transition={{ duration: 0.25 }}
      >
        <ActivePanel engine={engine} />
      </motion.div>
    </section>
  );
}
