import assert from 'node:assert/strict'
import { selectChannelPrompt } from './channel-prompt'

const sources = {
  email: { sources: [{ id: 'em_1', enabled: true, channelPrompt: 'Formal sign-off required.' } as any] },
  slack: { sources: [{ id: 'sl_1', enabled: true, channelPrompt: 'Keep replies short.' } as any] },
}

for (const key of ['email:INBOX:4812', 'email:[Gmail]/All Mail:77', 'email:Archive/2026:9', 'email:draft:1a2b3c4d', 'email:3f2a9c']) {
  assert.equal(selectChannelPrompt(key, sources), 'Formal sign-off required.', `${key} gets the email channel prompt`)
}
assert.equal(selectChannelPrompt('slack:sl_1:C42:1700000000.1', sources), 'Keep replies short.')
assert.equal(selectChannelPrompt('slack:other:C42', sources), null, 'other platforms still match by source id')
assert.equal(selectChannelPrompt('email:INBOX:4812', { email: { sources: [{ id: 'em_1', enabled: false, channelPrompt: 'Off.' } as any] } }), null)
