import assert from 'node:assert/strict'
import { fileToAttachment, filesToAttachments, isTextLike } from './attachments'

// Linux reports a picked .so as application/x-sharedlib and a .swf as application/x-shockwave-flash.
const binary = new Uint8Array([0x7f, 0x45, 0x4c, 0x46, 2, 1, 1, 0, 0, 0xff, 0xfe])
for (const [name, type] of [['libfoo.so', 'application/x-sharedlib'], ['intro.swf', 'application/x-shockwave-flash']]) {
  assert.equal(isTextLike(new File([binary], name, { type })), false, `${type} is not read as text`)
  const attachment = await fileToAttachment(new File([binary], name, { type }))
  assert.equal(attachment.status, 'error', `${name} is refused instead of attached as garbled text`)
  assert.match(attachment.error ?? '', /no supported text extractor/)
}
const [batched] = await filesToAttachments([new File([binary], 'libfoo.so', { type: 'application/x-sharedlib' })])
assert.equal(batched.status, 'error', 'A shared library in a selection is refused too')

// Controls: text subtypes, parameters and suffixed types are still read as text.
for (const type of ['application/json', 'application/json; charset=utf-8', 'application/xml', 'application/x-yaml', 'application/yaml',
  'application/javascript', 'application/x-sh', 'application/x-shellscript', 'application/toml', 'application/x-toml', 'application/json-patch+json']) {
  assert.equal(isTextLike(new File([''], 'notes', { type })), true, `${type} is text`)
}
const script = await fileToAttachment(new File(['echo ok\n'], 'run', { type: 'application/x-shellscript' }))
assert.equal(script.status, 'ready')
assert.equal(script.text, 'echo ok\n')
assert.equal(isTextLike(new File([''], 'notes', { type: 'application/octet-stream' })), false)

console.log('attachments: a text MIME subtype must match whole, so binaries such as x-sharedlib are refused')
