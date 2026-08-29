import { motion, AnimatePresence } from 'framer-motion';

/** units: [{ text, keep }] — kept/dropped inline, with a legend. Used by
 * Trim, Dedup, and RAG (a "unit" is a sentence for the first two, a chunk
 * for RAG — same visual language either way). */
export function HighlightedText({ units, dropLabel = 'dropped', keepLabel = 'kept — ranked most relevant' }) {
  return (
    <div>
      <div className="rounded-[10px] border border-line2 bg-bg2 p-3.5 text-[13.5px] leading-[1.62] max-h-[230px] overflow-auto">
        <AnimatePresence mode="popLayout">
          {units.map((u, i) => (
            <motion.span
              layout
              key={i}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className={u.keep ? 'text-ink' : 'text-faint line-through decoration-red/70'}
            >
              {u.text}{' '}
            </motion.span>
          ))}
        </AnimatePresence>
      </div>
      <div className="mt-2.5 flex gap-4 text-[11px] text-muted">
        <span className="inline-flex items-center gap-1.5">
          <i className="w-2.5 h-2.5 rounded-[3px] bg-ink inline-block" /> {keepLabel}
        </span>
        <span className="inline-flex items-center gap-1.5">
          <i className="w-2.5 h-2.5 rounded-[3px] bg-red/60 inline-block" /> {dropLabel}
        </span>
      </div>
    </div>
  );
}
