export function Label({ children }) {
  return <label className="block text-xs text-muted font-medium mt-3.5 mb-1.5">{children}</label>;
}

export function TextArea(props) {
  return (
    <textarea
      {...props}
      className="w-full min-h-[150px] rounded-lg border border-line2 bg-bg2 px-3 py-2.5 text-[13.5px] leading-[1.55] text-ink resize-y focus:outline-none focus:border-mint-line"
    />
  );
}

export function TextInput(props) {
  return (
    <input
      type="text"
      {...props}
      className="w-full rounded-lg border border-line2 bg-bg2 px-3 py-2.5 text-[13.5px] text-ink focus:outline-none focus:border-mint-line"
    />
  );
}

export function Slider({ value, onChange, min = 0, max = 100, step = 1, id }) {
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <input
      id={id}
      type="range"
      className="slider flex-1"
      style={{ '--fill': `${fill}%` }}
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(+e.target.value)}
    />
  );
}

export function RunButton({ onClick, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="font-mono text-[12.5px] tracking-[.03em] text-bg bg-mint border border-mint rounded-lg px-4 py-2.5 font-semibold hover:opacity-90 active:translate-y-px transition"
    >
      {children}
    </button>
  );
}
