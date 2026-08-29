import { motion } from 'framer-motion';

export function Header({ engine, view, onViewChange }) {
  return (
    <header className="border-b border-line sticky top-0 z-20 backdrop-blur-md bg-[rgba(11,21,20,.82)]">
      <div className="max-w-[1120px] mx-auto px-6 h-[62px] flex items-center justify-between">
        <div className="flex items-center gap-3">
          <motion.span
            animate={{ opacity: [1, 0.45, 1] }}
            transition={{ duration: 2.6, repeat: Infinity, ease: 'easeInOut' }}
            className="w-[11px] h-[11px] rounded-[3px] bg-mint shadow-[0_0_0_3px_rgba(67,214,163,.13)]"
          />
          <b className="font-display font-bold tracking-tight text-[16px]">Token&nbsp;Meter</b>
          <span className="font-mono text-[11px] text-faint tracking-[.12em] hidden sm:inline">
            optimization console
          </span>
        </div>

        <div className="flex items-center gap-4">
          <nav className="flex gap-1 rounded-lg border border-line2 p-0.5">
            {[
              ['sandbox', 'Sandbox'],
              ['dashboard', 'Dashboard'],
            ].map(([id, label]) => (
              <button
                key={id}
                onClick={() => onViewChange(id)}
                className={
                  'relative font-mono text-[11px] tracking-wide px-3 py-1.5 rounded-md transition-colors ' +
                  (view === id ? 'text-bg' : 'text-muted hover:text-ink')
                }
              >
                {view === id && (
                  <motion.span layoutId="nav-pill" className="absolute inset-0 rounded-md bg-mint" transition={{ type: 'spring', stiffness: 500, damping: 35 }} />
                )}
                <span className="relative">{label}</span>
              </button>
            ))}
          </nav>

          <span
            className={
              'font-mono text-[11px] tracking-wide px-2.5 py-1 rounded-full border whitespace-nowrap hidden md:inline-block ' +
              (engine.connected ? 'text-mint border-mint-line bg-mint-soft' : 'text-faint border-line2')
            }
          >
            {!engine.checked ? 'engine: checking…' : engine.connected ? 'engine: connected' : 'engine: offline · estimate mode'}
          </span>
        </div>
      </div>
    </header>
  );
}
