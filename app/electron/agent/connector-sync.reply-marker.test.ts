import assert from 'node:assert/strict'
import { injectReplyContext } from './connector-sync'

const reply = { id: '1', author: 'Maya', text: 'Can you confirm pricing?' }
assert.equal(
  injectReplyContext('In reply to your question: yes, 20% off.', reply),
  'In reply to Maya: "Can you confirm pricing?"\nIn reply to your question: yes, 20% off.',
  'a message that itself starts with "In reply to" still gets its quoted parent',
)
assert.equal(injectReplyContext('In reply to Maya.', { id: '2', author: 'Maya', text: null }), 'In reply to Maya.')
const once = injectReplyContext('Yes, 20% off.', reply)
assert.equal(injectReplyContext(once, reply), once, 're-deriving the same event does not stack the quote line')
console.log('connector-sync reply marker: ok')
