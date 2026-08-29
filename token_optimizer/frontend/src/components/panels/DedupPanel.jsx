import { useState } from 'react';
import { Card, CardTitle } from '../ui/Card.jsx';
import { Label, TextArea, Slider, RunButton } from '../ui/Field.jsx';
import { Meter } from '../ui/Meter.jsx';
import { HighlightedText } from '../ui/HighlightedText.jsx';
import { EngineOffNote } from '../ui/EngineOffNote.jsx';
import { useDebouncedEffect } from '../../hooks/useDebouncedCallback.js';
import * as Api from '../../lib/api.js';

const SAMPLE_CTX =
  'The Eiffel Tower is located in Paris, France. ' +
  'It is named after the engineer Gustave Eiffel. ' +
  'The tower was completed in 1889. ' +
  'The Eiffel Tower is located in Paris. ' +
  'It was the tallest man-made structure in the world for 41 years.';

export function DedupPanel({ engine }) {
  const [context, setContext] = useState(SAMPLE_CTX);
  const [threshold, setThreshold] = useState(80);
  const [result, setResult] = useState(null);
  const t = threshold / 100;

  useDebouncedEffect(() => {
    if (!engine.connected) { setResult(null); return; }
    Api.dedup({ context, threshold: t }).then(setResult).catch(() => {});
  }, [context, t, engine.connected]);

  return (
    <div className="grid md:grid-cols-2 gap-4 mt-6">
      <Card>
        <CardTitle>Input · context with a near-duplicate</CardTitle>
        <Label>Context (retrieved chunks / sentences)</Label>
        <TextArea value={context} onChange={(e) => setContext(e.target.value)} />

        <div className="flex items-center gap-3 mt-3.5">
          <RunButton onClick={() => {}}>Run dedup ↻</RunButton>
          <span className="text-[11px] text-faint">drops a sentence that just restates one already kept</span>
        </div>

        <div className="flex items-center gap-3.5 mt-4">
          <div className="flex-1">
            <Label>Similarity threshold</Label>
            <Slider value={threshold} onChange={setThreshold} min={50} max={99} />
          </div>
          <div className="font-mono font-bold text-[15px] min-w-[46px] text-right">{t.toFixed(2)}</div>
        </div>
      </Card>

      <Card flashKey={result ? result.tokens_after : 'off'}>
        <CardTitle>Output · deduplicated context</CardTitle>
        {result ? (
          <>
            <Meter before={result.tokens_before} after={result.tokens_after} />
            <div className="mt-4">
              <Label>Result <span className="text-muted">(kept vs dropped as duplicate)</span></Label>
              <HighlightedText
                units={result.sentences.map((s) => ({ text: s.text, keep: s.keep }))}
                dropLabel="dropped — duplicate"
                keepLabel="kept"
              />
            </div>
          </>
        ) : (
          <EngineOffNote />
        )}
      </Card>
    </div>
  );
}
