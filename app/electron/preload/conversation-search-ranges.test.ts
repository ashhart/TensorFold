import assert from 'node:assert/strict'
import { normalizedTermRanges, originalSearchRanges, searchExcerpt, searchTerms } from '../../shared/conversation-search-text'

const text = 'beta ' + 'plain '.repeat(60) + 'alpha '.repeat(70)
const terms = searchTerms('alpha beta')
const ranges = originalSearchRanges(text, terms)
assert.equal(ranges[0].start, 0, 'the earliest result survives when another term has more than 64 matches')
assert.equal(ranges.length, 64, 'the combined highlight budget remains bounded')
assert.deepEqual(ranges, originalSearchRanges(text, [...terms].reverse()), 'query order cannot change visible highlights')
const excerpt = searchExcerpt(text, terms)
assert.ok(excerpt.excerpt.startsWith('beta '), 'the excerpt anchors on the earliest match')
assert.deepEqual(excerpt, searchExcerpt(text, [...terms].reverse()))
assert.deepEqual(excerpt.highlights[0], { start: 0, end: 4 })
assert.deepEqual(normalizedTermRanges('beta alpha alpha', terms, 2), [{ start: 0, end: 4 }, { start: 5, end: 10 }])
assert.deepEqual(normalizedTermRanges('beta alpha', terms, 0), [])
assert.deepEqual(originalSearchRanges('Café cafe\u0301', ['cafe']), [{ start: 0, end: 4 }, { start: 5, end: 10 }])
assert.deepEqual(originalSearchRanges('libsrc/src/src', ['src/src']), [{ start: 7, end: 14 }])
assert.deepEqual(normalizedTermRanges('alphabet', ['al', 'alpha'], 1), [{ start: 0, end: 5 }])
console.log('PASS conversation search keeps the earliest bounded highlights independently of query order')
