import assert from 'node:assert/strict'
import { normalizeAttachments } from './attachment-policy'

const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const emoji = '\u{1F600}'
const ocr = 'scanned page'
const [doc] = normalizeAttachments([{
  id: `${'i'.repeat(159)}${emoji}`, kind: 'document', name: `${'a'.repeat(239)}${emoji}.txt`, text: `notes\n${ocr}`,
  warnings: [`${'w'.repeat(499)}${emoji} more`],
  extraction: { method: 'apple-vision', state: 'accepted', text: ocr, warnings: [`${'o'.repeat(499)}${emoji} more`] },
}])!
assert.equal(doc.name, 'a'.repeat(239), 'a filename cut drops the split emoji')
assert.equal(doc.id, 'i'.repeat(159), 'an id cut drops the split emoji')
assert.deepEqual(doc.kind === 'document' && doc.warnings, ['w'.repeat(499)], 'a warning cut drops the split emoji')
assert.deepEqual(doc.kind === 'document' && doc.extraction?.warnings, ['o'.repeat(499)], 'an OCR warning cut drops it')

const [fits] = normalizeAttachments([{ kind: 'document', name: `${'a'.repeat(238)}${emoji}.txt`, text: 'x' }])!
assert.equal(fits.name, `${'a'.repeat(238)}${emoji}`, 'an emoji that fits the cut is kept whole')
assert.ok(!loneSurrogate.test(fits.name))
console.log('attachment surrogate cuts: ok')
