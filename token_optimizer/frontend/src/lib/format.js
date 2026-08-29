// format.js — small display helpers shared across the UI.

export function estimateTokens(s) {
  if (!s || !s.trim()) return 0;
  return Math.max(1, Math.round(s.trim().split(/\s+/).length * 1.3));
}

export function number(n) {
  return (n ?? 0).toLocaleString('en-US');
}

export function money(n) {
  if (n >= 1000) return '$' + (n / 1000).toFixed(n >= 10000 ? 0 : 1) + 'k';
  return '$' + n.toFixed(n < 10 ? 2 : 0);
}
