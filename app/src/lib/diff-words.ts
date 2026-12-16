// Run: jiti src/lib/diff-words.test.ts
//
// Word-level / intra-line diff for the renderer's DiffView (VST-045). The main
// process emits a flat DiffLine[] (line-level only); this helper runs jsdiff's
// diffWords on an adjacent del+add pair to highlight *what* changed within the
// line, not just which lines changed. Pure + deterministic; no IPC, no
// persistence — computed on render.
import { diffWordsWithSpace } from 'diff'
import type { DiffLine } from '../lib/types'

export interface WordSpan {
  text: string
  /** true when this span is part of the word-level change (added or removed). */
  changed: boolean
}

export interface LineWordDiff {
  /** removed-side spans (for the del line); empty if unchanged. */
  removed: WordSpan[]
  /** added-side spans (for the add line); empty if unchanged. */
  added: WordSpan[]
}

/**
 * Compute word-level spans for one adjacent del+add line pair. Returns null if
 * the two lines are identical (no intra-line change to show) so the caller can
 * fall back to plain rendering. Uses diffWordsWithSpace so leading/trailing
 * whitespace differences are treated as their own tokens (preserves indentation
 * changes as visible spans rather than merging them into adjacent words).
 */
export function diffWordsInLine(oldLine: string, newLine: string): LineWordDiff | null {
  if (oldLine === newLine) return null
  // Guard against pathological inputs: very long lines produce huge part arrays
  // and the value here is readability of normal source edits, not whole-file
  // regurgitation. Above the cap, fall back to line-level rendering (null).
  if (oldLine.length > 4000 || newLine.length > 4000) return null

  const parts = diffWordsWithSpace(oldLine, newLine)
  const removed: WordSpan[] = []
  const added: WordSpan[] = []
  for (const part of parts) {
    if (!part.value) continue
    if (part.added) added.push({ text: part.value, changed: true })
    else if (part.removed) removed.push({ text: part.value, changed: true })
    else {
      // A shared (unchanged) span belongs to both sides as context.
      removed.push({ text: part.value, changed: false })
      added.push({ text: part.value, changed: false })
    }
  }
  // If diffWords produced no changed spans (e.g. only a trailing-space diff got
  // collapsed), treat as unchanged so the caller renders plain.
  const hasChange = removed.some((s) => s.changed) || added.some((s) => s.changed)
  if (!hasChange) return null
  return { removed, added }
}

// Pair del/add runs by position, keyed by both line indices; leave unmatched lines plain.
export function pairWordDiffs(diff: DiffLine[]): Map<number, LineWordDiff> {
  const out = new Map<number, LineWordDiff>()
  for (let i = 0; i < diff.length;) {
    if (diff[i].type !== 'del') { i++; continue }
    let addStart = i
    while (addStart < diff.length && diff[addStart].type === 'del') addStart++
    let end = addStart
    while (end < diff.length && diff[end].type === 'add') end++
    // A replaced block lists all of its removed lines before its added ones: the k-th del pairs with the k-th add.
    for (let k = 0; k < Math.min(addStart - i, end - addStart); k++) {
      const wd = diffWordsInLine(diff[i + k].text, diff[addStart + k].text)
      if (wd) {
        out.set(i + k, wd)
        out.set(addStart + k, wd)
      }
    }
    i = end
  }
  return out
}
