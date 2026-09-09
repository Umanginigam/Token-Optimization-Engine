import { useState } from 'react';
import { motion } from 'framer-motion';
import { Card, CardTitle } from '../ui/Card.jsx';
import { Label, TextInput, Slider, RunButton } from '../ui/Field.jsx';
import { Meter } from '../ui/Meter.jsx';
import { EngineOffNote } from '../ui/EngineOffNote.jsx';
import { useDebouncedEffect } from '../../hooks/useDebouncedCallback.js';
import * as Api from '../../lib/api.js';

const SAMPLE_STORED = 'How many planets are in the solar system?';
const SAMPLE_NEW = 'How many planets does the solar system have?';

export function CachePanel({ engine }) {
  const [stored, setStored] = useState(SAMPLE_STORED);
  const [fresh, setFresh] = useState(SAMPLE_NEW);
  const [threshold, setThreshold] = useState(50);
  const [result, setResult] = useState(null);
  const t = threshold / 100;

  useDebouncedEffect(() => {
    if (!engine.connected) { setResult(null); return; }
    Api.cacheCheck({ stored_question: stored, new_question: fresh, threshold: t })
      .then(setResult).catch(() => {});
  }, [stored, fresh, t, engine.connected]);

  return (
    <div className="grid md:grid-cols-2 gap-4 mt-6">
      <Card>
        <CardTitle>Input · two requests</CardTitle>
        <Label>Already answered</Label>
        <TextInput value={stored} onChange={(e) => setStored(e.target.value)} />
        <Label>New incoming question</Label>
        <TextInput value={fresh} onChange={(e) => setFresh(e.target.value)} />

        <div className="flex items-center gap-3 mt-3.5">
          <RunButton onClick={() => {}}>Check cache ↻</RunButton>
          <span className="text-[11px] text-faint">cache hits avoid the measured prompt tokens shown below</span>
        </div>

        <div className="flex items-center gap-3.5 mt-4">
          <div className="flex-1">
            <Label>Similarity threshold</Label>
            <Slider value={threshold} onChange={setThreshold} min={30} max={99} />
          </div>
          <div className="font-mono font-bold text-[15px] min-w-[46px] text-right">{t.toFixed(2)}</div>
        </div>
      </Card>

      <Card flashKey={result ? result.hit : 'off'}>
        <CardTitle>Output · hit or miss</CardTitle>
        {result ? (
          <>
            <div className="flex items-center gap-3.5 flex-wrap mb-5">
              {/* Enter-only, no AnimatePresence exit — see SandboxView.jsx
                  for why: rapid result changes (fast typing) can race an
                  exit animation and leave nothing rendered. */}
              <motion.span
                key={result.hit}
                initial={{ scale: 0.9, opacity: 0 }}
                animate={{ scale: 1, opacity: 1 }}
                transition={{ type: 'spring', stiffness: 400, damping: 22 }}
                className={
                  'font-mono text-[12.5px] font-bold px-4 py-2 rounded-lg tracking-wide ' +
                  (result.hit
                    ? 'bg-mint-soft text-mint border border-mint-line'
                    : 'bg-red/10 text-red border border-red/35')
                }
              >
                {result.hit ? 'CACHE HIT' : 'CACHE MISS'}
              </motion.span>
              <span className="text-[21px] font-bold tracking-tight">{result.similarity.toFixed(3)}</span>
              <span className="text-muted text-[12.5px]">similarity to the stored question</span>
            </div>
            <Meter before={result.tokens_before} after={result.tokens_after} />
          </>
        ) : (
          <EngineOffNote />
        )}
      </Card>
    </div>
  );
}
