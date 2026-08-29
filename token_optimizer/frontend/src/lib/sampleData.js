// sampleData.js — what the Dashboard chart shows before real results/ exist.
// Real numbers from a HotpotQA semantic-cache threshold sweep (baseline F1 67.08).

export const SAMPLE_BENCHMARK = {
  kind: 'cache',
  title: 'HotpotQA semantic-cache threshold sweep',
  baselineF1: 67.08,
  points: [
    { label: '0.99', saved: 68.5, f1: 67.19, d: +0.11, sig: 'ns' },
    { label: '0.95', saved: 76.6, f1: 66.86, d: -0.23, sig: 'ns', rec: true },
    { label: '0.90', saved: 77.6, f1: 66.64, d: -0.44, sig: 'ns' },
    { label: '0.85', saved: 77.6, f1: 66.64, d: -0.44, sig: 'ns' },
    { label: '0.80', saved: 77.6, f1: 66.64, d: -0.44, sig: 'ns' },
  ],
  table: [
    { cfg: 'baseline', saved: 0.0, d: 0.0, sig: 'base' },
    { cfg: 'cache 0.99', saved: 68.5, d: +0.11, sig: 'ns' },
    { cfg: 'cache 0.95', saved: 76.6, d: -0.23, sig: 'ns' },
    { cfg: 'cache 0.90', saved: 77.6, d: -0.44, sig: 'ns' },
  ],
};
