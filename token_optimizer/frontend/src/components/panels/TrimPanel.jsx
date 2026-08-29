import { useMemo, useState } from 'react';
import { Card, CardTitle } from '../ui/Card.jsx';
import { Label, TextArea, TextInput, Slider, RunButton } from '../ui/Field.jsx';
import { Meter } from '../ui/Meter.jsx';
import { HighlightedText } from '../ui/HighlightedText.jsx';
import { EngineOffNote } from '../ui/EngineOffNote.jsx';
import { useDebouncedEffect } from '../../hooks/useDebouncedCallback.js';
import { trimContext } from '../../lib/trimEstimate.js';
import * as Fmt from '../../lib/format.js';
import * as Api from '../../lib/api.js';

const SAMPLE_Q = 'In what year did the Eiffel Tower officially open to the public?';
const SAMPLE_CTX =
  'The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. ' +
  'It is named after the engineer Gustave Eiffel, whose company designed and built the tower. ' +
  "Locals initially criticized it as an eyesore that clashed with the city's classical architecture. " +
  'Construction began in 1887 and took just over two years to complete. ' +
  "The tower officially opened to the public in 1889 as the entrance arch to the World's Fair. " +
  'It stands 330 metres tall, roughly the height of an 81-storey building. ' +
  'It was the tallest man-made structure in the world for 41 years until the Chrysler Building surpassed it. ' +
  'Today it is one of the most visited paid monuments on the planet, drawing millions of visitors each year.';

export function TrimPanel({ engine }) {
  const [question, setQuestion] = useState(SAMPLE_Q);
  const [context, setContext] = useState(SAMPLE_CTX);
  const [keepRatio, setKeepRatio] = useState(50);
  const [engineResult, setEngineResult] = useState(null);
  const ratio = keepRatio / 100;

  const local = useMemo(() => {
    const parts = trimContext(question, context, ratio);
    const before = Fmt.estimateTokens(context);
    const kept = parts.filter((p) => p.keep).map((p) => p.text).join(' ');
    const after = Fmt.estimateTokens(kept);
    return { parts, before, after };
  }, [question, context, ratio]);

  useDebouncedEffect(() => {
    if (!engine.connected) { setEngineResult(null); return; }
    Api.trim({ question, context, keep_ratio: ratio, relevance: 'lexical' })
      .then((res) => setEngineResult(res))
      .catch(() => {});
  }, [question, context, ratio, engine.connected]);

  const showing = engineResult
    ? { parts: engineResult.sentences.map((s) => ({ text: s.text, keep: s.keep })), before: engineResult.tokens_before, after: engineResult.tokens_after }
    : local;

  return (
    <div className="grid md:grid-cols-2 gap-4 mt-6">
      <Card>
        <CardTitle>Input · a real request</CardTitle>
        <Label>Question</Label>
        <TextInput value={question} onChange={(e) => setQuestion(e.target.value)} />
        <Label>Context sent to the model</Label>
        <TextArea value={context} onChange={(e) => setContext(e.target.value)} />

        <div className="flex items-center gap-3 mt-3.5">
          <RunButton onClick={() => {}}>Run trim ↻</RunButton>
          <span className="text-[11px] text-faint">updates live as you type</span>
        </div>

        <div className="flex items-center gap-3.5 mt-4">
          <div className="flex-1">
            <Label>Context retained (keep_ratio)</Label>
            <Slider value={keepRatio} onChange={setKeepRatio} min={10} max={100} step={5} />
          </div>
          <div className="font-mono font-bold text-[15px] min-w-[46px] text-right">{keepRatio}%</div>
        </div>

        <p className="text-[11px] text-faint mt-2">
          {engine.connected ? `live engine · ${engineResult ? engineResult.relevance_used : 'syncing…'} · real tokens` : 'local estimate (start server.py for real tokens)'}
        </p>
      </Card>

      <Card flashKey={showing.after}>
        <CardTitle>Output · what actually gets sent</CardTitle>
        <Meter before={showing.before} after={showing.after} />
        <div className="mt-4">
          <Label>Trimmed context <span className="text-muted">(kept vs dropped)</span></Label>
          <HighlightedText units={showing.parts} />
        </div>
      </Card>
    </div>
  );
}
