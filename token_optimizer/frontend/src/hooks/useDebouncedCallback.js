import { useEffect, useRef } from 'react';

/** Calls `fn` `delay`ms after the last time any value in `deps` changed.
 * Used by every sandbox panel to sync with the live engine as you type,
 * without firing a request on every keystroke. */
export function useDebouncedEffect(fn, deps, delay = 250) {
  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    const t = setTimeout(() => fnRef.current(), delay);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, delay]);
}
