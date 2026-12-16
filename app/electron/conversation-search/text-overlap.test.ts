import assert from 'node:assert/strict'
import { indexSearchTokens, matchingTerms, originalSearchRanges, searchExcerpt, searchTerms } from './text'

// The index already holds 'src/src' from the separator inside 'libsrc/src/src', so matching must agree with it.
const path = 'open vendor/libsrc/src/src/index.ts'
assert.ok(indexSearchTokens(path, 10_000).includes('src/src'))
assert.deepEqual(matchingTerms(path, searchTerms('src/src')), ['src/src'])
assert.deepEqual(originalSearchRanges(path, searchTerms('src/src')), [{ start: 19, end: 26 }])

// Hyphenated repeats: the rejected infix at 'aha-' or 'atom-' no longer hides the boundary match right after it.
for (const [text, query, start] of [['say aha-ha-ha', 'ha-ha', 8], ['atom-tom-tom', 'tom-tom', 5], ['v1-1-1 build', '1-1', 3]] as const) {
  assert.deepEqual(matchingTerms(text, searchTerms(query)), searchTerms(query), `${query} in ${text}`)
  assert.equal(originalSearchRanges(text, searchTerms(query))[0]?.start, start, `${query} in ${text}`)
}
const snippet = searchExcerpt(path, searchTerms('src/src'))
assert.deepEqual(snippet.highlights.map((range) => snippet.excerpt.slice(range.start, range.end)), ['src/src'])

// Infixes alone are still excluded, and accepted matches keep their non-overlapping highlights.
assert.deepEqual(matchingTerms('invoice fixtures', searchTerms('voice')), [])
assert.deepEqual(matchingTerms('libsrc/xsrc', searchTerms('src')), [])
assert.deepEqual(originalSearchRanges('tom-tom-tom-tom', searchTerms('tom-tom')), [{ start: 0, end: 7 }, { start: 8, end: 15 }])
assert.deepEqual(originalSearchRanges('aa-aa-aa', searchTerms('aa')), [{ start: 0, end: 2 }, { start: 3, end: 5 }, { start: 6, end: 8 }])

// A long run of rejected candidates stays linear and finds the single boundary match at its end.
const long = 'x' + 'ab'.repeat(200_000) + ' abab'
assert.deepEqual(matchingTerms(long, searchTerms('abab')), ['abab'])

console.log('Search matching finds a boundary match that overlaps a rejected infix candidate')
