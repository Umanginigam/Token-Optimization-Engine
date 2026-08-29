import { useState } from 'react';
import { Card, CardTitle } from '../ui/Card.jsx';
import { Label, TextArea, TextInput, RunButton } from '../ui/Field.jsx';
import { Meter } from '../ui/Meter.jsx';
import { HighlightedText } from '../ui/HighlightedText.jsx';
import { EngineOffNote } from '../ui/EngineOffNote.jsx';
import { useDebouncedEffect } from '../../hooks/useDebouncedCallback.js';
import * as Api from '../../lib/api.js';

const SAMPLE_Q = 'What year did the Eiffel Tower open?';
const SAMPLE_CTX =
  "The Eiffel Tower opened in 1889 for the World's Fair.\n" +
  'The Louvre Museum is one of the largest art museums in the world.\n' +
  'The Great Wall of China stretches thousands of kilometers.';

export function RagPanel({ engine }) {
  const [question, setQuestion] = useState(SAMPLE_Q);
  const [context, setContext] = useState(SAMPLE_CTX);
  const [budget, setBudget] = useState(25);
  const [result, setResult] = useState(null);

  useDebouncedEffect(() => {
    if (!engine.connected) { setResult(null); return; }
    Api.rag({ question, context, max_tokens: budget || 60 }).then(setResult).catch(() => {});
  }, [question, context, budget, engine.connected]);

  return (
    <div className="grid md:grid-cols-2 gap-4 mt-6">
      <Card>
        <CardTitle>Input · retrieved chunks (one per line)</CardTitle>
        <Label>Question</Label>
        <TextInput value={question} onChange={(e) => setQuestion(e.target.value)} />
        <Label>Retrieved chunks</Label>
        <TextArea value={context} onChange={(e) => setContext(e.target.value)} />

        <div className="flex items-center gap-3 mt-3.5">
          <RunButton onClick={() => {}}>Pack chunks ↻</RunButton>
          <span className="text-[11px] text-faint">packs the best-fitting chunks into the budget, not just top-K</span>
        </div>

        <Label>Token budget</Label>
        <TextInput
          inputMode="numeric"
          value={budget}
          onChange={(e) => setBudget(e.target.value.replace(/\D/g, ''))}
        />
      </Card>

      <Card flashKey={result ? result.tokens_after : 'off'}>
        <CardTitle>Output · packed chunks</CardTitle>
        {result ? (
          <>
            <Meter before={result.tokens_before} after={result.tokens_after} />
            <div className="mt-4">
              <Label>Result <span className="text-muted">(kept vs dropped chunk)</span></Label>
              <HighlightedText
                units={result.sentences.map((s) => ({ text: s.text, keep: s.keep }))}
                dropLabel="dropped — didn't fit"
                keepLabel="kept — fits the budget"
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
