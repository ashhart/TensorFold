import assert from 'node:assert/strict'
import { userMentionedHosts, webFetchNeedsApproval } from './web-fetch-vetting.ts'

// A link followed by sentence punctuation vets its host, whatever the TLD.
const typed = ['read https://heise.de, then https://docs.rs; and https://lwn.net! is https://example.xyz?']
assert.deepEqual([...userMentionedHosts(typed)].sort(), ['docs.rs', 'example.xyz', 'heise.de', 'lwn.net'])
assert.equal(webFetchNeedsApproval({ url: 'https://heise.de/news' }, ['summarise https://heise.de, thanks']), false)
assert.equal(webFetchNeedsApproval({ url: 'https://docs.rs/serde' }, ['see https://docs.rs: the serde page']), false)

// Punctuation inside a link is kept, and hosts the user never typed still need approval.
assert.deepEqual([...userMentionedHosts(['https://a.example.de/x,y'])], ['a.example.de'])
assert.equal(webFetchNeedsApproval({ url: 'https://evil.de/?d=1' }, ['read https://heise.de, thanks']), true)
console.log('web-fetch-vetting: trailing punctuation does not join the host')
