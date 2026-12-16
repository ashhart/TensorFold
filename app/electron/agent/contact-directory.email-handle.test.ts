import assert from 'node:assert/strict'
import { emptyContactDirectory, learnContacts, normalizeHandle, resolveName } from './contact-directory'

assert.equal(normalizeHandle('phone', 'Anna1@Example.Test'), 'anna1@example.test', 'an Apple ID email keeps its address')
assert.equal(normalizeHandle('phone', '447700900123@example.net'), '+447700900123', 'a WhatsApp JID is still a phone')

const dir = learnContacts(emptyContactDirectory(1), [
  { platform: 'phone', handle: 'anna1@example.test', name: 'Anna Berg', source: 'imessage' },
  { platform: 'phone', handle: 'ben1@example.com', name: 'Ben Ortiz', source: 'imessage' },
  { platform: 'phone', handle: 'maya@example.com', name: 'Maya Chen', source: 'imessage' },
  { platform: 'phone', handle: '+1', name: 'Short Code', source: 'imessage' },
], 2)
assert.equal(resolveName(dir, 'phone', 'anna1@example.test'), 'Anna Berg', 'two email handles ending in 1 are two contacts')
assert.equal(resolveName(dir, 'phone', 'ben1@example.com'), 'Ben Ortiz')
assert.equal(resolveName(dir, 'phone', 'Maya@Example.com'), 'Maya Chen', 'an email without digits is learned too')
assert.equal(resolveName(dir, 'phone', '+1'), 'Short Code')
