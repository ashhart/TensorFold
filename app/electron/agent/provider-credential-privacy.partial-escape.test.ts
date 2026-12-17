import assert from 'node:assert/strict'
import { credentialChunkStream, credentialTextStream } from './provider-credential-privacy.ts'

// Non-ASCII credentials percent-encode to escapes that start with a hex letter (é is %C3%A9).
const key = 'FICTIONAL_ONLY_été_key'
const forms = [encodeURIComponent(key), encodeURIComponent(key).replace(/%[0-9A-F]{2}/g, (part) => part.toLowerCase())]
for (const form of forms) {
  for (let at = 1; at < form.length; at++) {
    const stream = credentialTextStream(key)
    const text = stream.push(`Before ${form.slice(0, at)}`) + stream.push(`${form.slice(at)} after.`) + stream.finish()
    assert.equal(text, 'Before [redacted credential] after.', `split at ${at} of ${form}`)
    const tagged = credentialChunkStream(key)
    const chunks = [...tagged.push('content', `Before ${form.slice(0, at)}`), ...tagged.push('reasoning', `${form.slice(at)} after.`), ...tagged.finish()]
    assert.equal(chunks.map((chunk) => chunk.text).join(''), 'Before [redacted credential] after.', `tagged split at ${at}`)
  }
}
const plain = credentialTextStream(key)
assert.equal(plain.push('Spent 40%') + plain.push('c of the budget.') + plain.finish(), 'Spent 40%c of the budget.')
console.log('provider-credential-privacy: a lower-case escape split mid-way is still redacted')
