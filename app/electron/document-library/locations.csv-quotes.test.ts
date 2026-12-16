import assert from 'node:assert/strict'
import { documentSections } from './locations'

const rows = (content: string, extension: '.csv' | '.tsv') => documentSections(content, extension).map(section => {
  assert.equal(section.location.kind, 'table')
  const location = section.location as Extract<typeof section.location, { kind: 'table' }>
  return { text: section.text, row: location.rowStart, columns: location.columnEnd }
})

// An inch mark inside an unquoted field is literal text, not the start of a quoted field.
assert.deepEqual(rows('size,label\n12" pipe,steel\n3,brass\n', '.csv'), [
  { text: 'size,label', row: 1, columns: 2 },
  { text: '12" pipe,steel', row: 2, columns: 2 },
  { text: '3,brass', row: 3, columns: 2 },
])
assert.deepEqual(rows('name\tnote\nbolt\t5" long\nnut\tm6\n', '.tsv'), [
  { text: 'name\tnote', row: 1, columns: 2 },
  { text: 'bolt\t5" long', row: 2, columns: 2 },
  { text: 'nut\tm6', row: 3, columns: 2 },
])
assert.deepEqual(rows('a"b,c\nd,e', '.csv'), [{ text: 'a"b,c', row: 1, columns: 2 }, { text: 'd,e', row: 2, columns: 2 }])

// Quoted fields keep their delimiters, escaped quotes and newlines inside one logical record.
assert.deepEqual(rows('a,b\n"x, ""y""\nz",2\nlast,3\n', '.csv'), [
  { text: 'a,b', row: 1, columns: 2 },
  { text: '"x, ""y""\nz",2', row: 2, columns: 2 },
  { text: 'last,3', row: 3, columns: 2 },
])
assert.deepEqual(rows('id,"note"\n1,"said ""hi"", left"\n', '.csv'), [
  { text: 'id,"note"', row: 1, columns: 2 },
  { text: '1,"said ""hi"", left"', row: 2, columns: 2 },
])

// A quote that opens a field and never closes is still refused.
assert.throws(() => documentSections('Name,Body\nA,"unterminated\n', '.csv'), /unterminated quoted field/)
assert.throws(() => documentSections('"open\n', '.csv'), /unterminated quoted field/)

console.log('PASS delimited documents: mid-field quotes are literal, quoted fields stay intact, unterminated quotes are refused')
