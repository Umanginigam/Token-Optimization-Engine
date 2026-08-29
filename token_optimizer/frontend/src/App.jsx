import { useState } from 'react';
import { motion } from 'framer-motion';
import { Header } from './components/Header.jsx';
import { SandboxView } from './components/SandboxView.jsx';
import { DashboardView } from './components/DashboardView.jsx';
import { useEngine } from './hooks/useEngine.js';

export default function App() {
  const engine = useEngine();
  const [view, setView] = useState('sandbox');

  return (
    <>
      <Header engine={engine} view={view} onViewChange={setView} />

      {/* Enter-only, no AnimatePresence exit — see SandboxView.jsx for why:
          an exit animation queued between fast clicks can race and leave the
          view unmounted with nothing to replace it. */}
      <main className="max-w-[1120px] mx-auto px-6 pt-10">
        <motion.div
          key={view}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3, ease: [0.16, 0.8, 0.28, 1] }}
        >
          {view === 'sandbox' ? <SandboxView engine={engine} /> : <DashboardView engine={engine} />}
        </motion.div>
      </main>

      <footer className="border-t border-line mt-16 py-6">
        <div className="max-w-[1120px] mx-auto px-6 text-faint text-[12.5px]">
          <span className="font-mono text-muted">Token Meter</span> — a viewer for the token-optimization
          harness. All figures reproducible offline; numbers are estimates for demonstration, not a pricing quote.
        </div>
      </footer>
    </>
  );
}
