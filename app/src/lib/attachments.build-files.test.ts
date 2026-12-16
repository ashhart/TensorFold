import assert from 'node:assert/strict'
import { fileToAttachment, filesToAttachments, isTextLike } from './attachments'

// Browsers give extension-less build files an empty MIME type, so only the name says they are text.
for (const name of ['Dockerfile', 'dockerfile', 'Containerfile', 'Makefile', 'GNUmakefile']) {
  const attachment = await fileToAttachment(new File(['FROM node:22\nRUN make\n'], name, { type: '' }))
  assert.equal(attachment.status, 'ready', `${name} is read as text`)
  assert.equal(attachment.kind, 'document')
  assert.equal(attachment.text, 'FROM node:22\nRUN make\n')
}
const [batched] = await filesToAttachments([new File(['all:\n\techo ok\n'], 'Makefile', { type: '' })])
assert.equal(batched.status, 'ready', 'A Makefile in a selection is read as text')

// Controls: extension matches are unchanged, and other extension-less or binary names are still refused.
assert.equal(isTextLike(new File([''], 'app.dockerfile', { type: '' })), true)
assert.equal(isTextLike(new File([''], '.env', { type: '' })), true)
for (const name of ['Dockerfile.png', 'mydockerfile', 'makefiles', 'README', 'c', 'archive.bin']) {
  assert.equal(isTextLike(new File([''], name, { type: '' })), false, `${name} is not treated as text`)
}
const refused = await fileToAttachment(new File([new Uint8Array([0, 1, 2])], 'archive.bin', { type: '' }))
assert.equal(refused.status, 'error')

console.log('attachments: Dockerfile, Containerfile and Makefile attach as text')
