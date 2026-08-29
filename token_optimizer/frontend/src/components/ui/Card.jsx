import { motion } from 'framer-motion';

export function Card({ children, className = '', flashKey, ...props }) {
  return (
    <motion.div
      layout
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: [0.16, 0.8, 0.28, 1] }}
      key={flashKey}
      whileHover={{ y: -2 }}
      className={
        'rounded bg-gradient-to-b from-panel to-panel2 border border-line p-5 shadow-[0_1px_0_rgba(255,255,255,.02)_inset] ' +
        className
      }
      {...props}
    >
      {children}
    </motion.div>
  );
}

export function CardTitle({ children }) {
  return (
    <h3 className="font-mono text-[11px] tracking-[.16em] uppercase text-muted font-medium mb-3.5">
      {children}
    </h3>
  );
}
