// trimEstimate.js — the relevance trimmer, ported 1:1 from harness/trim.py
// (and from the old web/js/trim.js). TF-IDF cosine similarity between the
// question and each context sentence, keeping the top `keepRatio` fraction.
//
// This is what renders INSTANTLY while the live engine call is in flight,
// and what the Trim panel falls back to if the engine is unreachable.

const CHUNK_WORDS = 25;

function normalize(s) {
  return s
    .toLowerCase()
    .replace(/[^\w\s]/g, ' ')
    .replace(/\b(a|an|the)\b/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function tokenize(s) {
  return normalize(s).split(' ').filter(Boolean);
}

export function splitSentences(text) {
  text = (text || '').trim();
  if (!text) return [];

  let parts = text
    .replace(/([.!?])\s+/g, '$1\u0000')
    .split('\u0000')
    .map((x) => x.trim())
    .filter(Boolean);
  if (parts.length >= 2) return parts;

  parts = text.split(/[\r\n]+/).map((x) => x.trim()).filter(Boolean);
  if (parts.length >= 2) return parts;

  const words = text.split(/\s+/).filter(Boolean);
  if (words.length > CHUNK_WORDS) {
    const chunks = [];
    for (let i = 0; i < words.length; i += CHUNK_WORDS) {
      chunks.push(words.slice(i, i + CHUNK_WORDS).join(' '));
    }
    return chunks;
  }
  return [text];
}

function makeIdf(docs) {
  const N = docs.length;
  const df = {};
  docs.forEach((d) => new Set(d).forEach((w) => (df[w] = (df[w] || 0) + 1)));
  return (w) => Math.log((N + 1) / ((df[w] || 0) + 1)) + 1;
}

export function scoreSentences(question, sentences) {
  const docs = sentences.map(tokenize);
  const q = tokenize(question);
  const idf = makeIdf(docs);

  const qtf = {};
  q.forEach((w) => (qtf[w] = (qtf[w] || 0) + 1));
  const qvec = {};
  Object.keys(qtf).forEach((w) => (qvec[w] = qtf[w] * idf(w)));
  const qnorm = Math.sqrt(Object.values(qvec).reduce((a, v) => a + v * v, 0)) || 1;

  return docs.map((d) => {
    const tf = {};
    d.forEach((w) => (tf[w] = (tf[w] || 0) + 1));
    const dv = {};
    Object.keys(tf).forEach((w) => (dv[w] = tf[w] * idf(w)));

    let dot = 0;
    Object.keys(qvec).forEach((w) => { if (dv[w]) dot += qvec[w] * dv[w]; });

    const dnorm = Math.sqrt(Object.values(dv).reduce((a, v) => a + v * v, 0)) || 1;
    return dot / (qnorm * dnorm);
  });
}

/** Returns [{ text, keep }] in original order. */
export function trimContext(question, context, keepRatio) {
  const S = splitSentences(context);
  if (S.length <= 1) return S.map((s) => ({ text: s, keep: true }));

  const scores = scoreSentences(question, S);
  const k = Math.min(S.length, Math.max(1, Math.ceil(S.length * keepRatio)));
  const top = new Set(
    Array.from(scores.keys())
      .sort((a, b) => scores[b] - scores[a])
      .slice(0, k)
  );
  return S.map((s, i) => ({ text: s, keep: top.has(i) }));
}
