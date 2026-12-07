import { motion } from 'framer-motion';

const W = 560, H = 340;
const PAD = { l: 52, r: 24, t: 22, b: 46 };

/** Savings-vs-quality scatter, hand-built SVG (no chart library, so it
 * inherits the same design tokens everywhere else does). Points and the
 * connecting line draw themselves in on first view. */
export function BenchmarkChart({ data }) {
  if (!data) return null;

  const xs = data.points.map((p) => p.saved);
  const ys = data.points.map((p) => p.f1);
  const allY = ys.concat([data.baselineF1]);

  let ymin = Math.min(...allY), ymax = Math.max(...allY);
  const yr = ymax - ymin || 1;
  ymin -= yr * 0.35;
  ymax += yr * 0.35;

  const xmin = 0;
  const xmax = Math.max(100, Math.ceil(Math.max(...xs) / 10) * 10);

  const X = (v) => PAD.l + ((v - xmin) / (xmax - xmin)) * (W - PAD.l - PAD.r);
  const Y = (v) => H - PAD.b - ((v - ymin) / (ymax - ymin)) * (H - PAD.t - PAD.b);

  const gridRows = Array.from({ length: 5 }, (_, i) => {
    const y = PAD.t + (i * (H - PAD.t - PAD.b)) / 4;
    const val = ymax - (i * (ymax - ymin)) / 4;
    return { y, val };
  });

  const step = Math.round(xmax / 5 / 5) * 5 || 20;
  const xTicks = [];
  for (let v = 0; v <= xmax; v += step) xTicks.push(v);

  const sorted = [...data.points].sort((a, b) => a.saved - b.saved);
  const linePoints = sorted.map((p) => `${X(p.saved)},${Y(p.f1)}`).join(' ');

  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Savings versus quality scatter" className="block w-full h-auto">
      {gridRows.map((g, i) => (
        <g key={i}>
          <line x1={PAD.l} y1={g.y} x2={W - PAD.r} y2={g.y} stroke="#1E332F" strokeWidth="1" />
          <text x={PAD.l - 9} y={g.y + 4} textAnchor="end" fill="#5C726C" fontFamily="JetBrains Mono, monospace" fontSize="10">
            {g.val.toFixed(0)}
          </text>
        </g>
      ))}

      {xTicks.map((v) => (
        <text key={v} x={X(v)} y={H - PAD.b + 22} textAnchor="middle" fill="#5C726C" fontFamily="JetBrains Mono, monospace" fontSize="10">
          {v}%
        </text>
      ))}

      <line x1={PAD.l} y1={Y(data.baselineF1)} x2={W - PAD.r} y2={Y(data.baselineF1)} stroke="#8AA39D" strokeWidth="1" strokeDasharray="4 4" />
      <text x={W - PAD.r} y={Y(data.baselineF1) - 7} textAnchor="end" fill="#8AA39D" fontFamily="JetBrains Mono, monospace" fontSize="10">
        baseline F1 {data.baselineF1.toFixed(1)}
      </text>

      <motion.polyline
        points={linePoints}
        fill="none"
        stroke="rgba(67,214,163,.35)"
        strokeWidth="1.5"
        initial={{ pathLength: 0 }}
        animate={{ pathLength: 1 }}
        transition={{ duration: 0.9, ease: [0.16, 0.8, 0.28, 1] }}
      />

      {data.points.map((p, i) => {
        const col = VERDICT_COLOR[p.sig] || VERDICT_COLOR.unknown;
        return (
          <motion.g
            key={i}
            initial={{ opacity: 0, scale: 0 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.15 + i * 0.06, type: 'spring', stiffness: 300, damping: 18 }}
            style={{ transformOrigin: `${X(p.saved)}px ${Y(p.f1)}px` }}
          >
            {p.rec && <circle cx={X(p.saved)} cy={Y(p.f1)} r="11" fill="none" stroke="#43D6A3" strokeWidth="1.5" opacity=".55" />}
            <circle cx={X(p.saved)} cy={Y(p.f1)} r="5.5" fill={col} />
            <text x={X(p.saved)} y={Y(p.f1) - 13} textAnchor="middle" fill="#8AA39D" fontFamily="JetBrains Mono, monospace" fontSize="9.5">
              {p.label}
            </text>
          </motion.g>
        );
      })}

      <text x={PAD.l + (W - PAD.l - PAD.r) / 2} y={H - 6} textAnchor="middle" fill="#8AA39D" fontFamily="JetBrains Mono, monospace" fontSize="10" letterSpacing="1">
        TOKENS SAVED →
      </text>
      <text transform={`translate(14,${PAD.t + (H - PAD.t - PAD.b) / 2}) rotate(-90)`} textAnchor="middle" fill="#8AA39D" fontFamily="JetBrains Mono, monospace" fontSize="10" letterSpacing="1">
        F1 QUALITY
      </text>
    </svg>
  );
}

// Point colours by verdict. Missing significance is grey, never mint.
const VERDICT_COLOR = {
  ns: '#43D6A3',      // mint  — no change detected
  gain: '#6FB7E8',    // sky   — real improvement
  cost: '#E7A54E',    // amber — real quality cost
  unknown: '#5C726C', // faint — no interval saved
};
