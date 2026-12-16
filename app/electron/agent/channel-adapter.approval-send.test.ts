import assert from 'node:assert/strict'
import { requestApprovalViaChannel, type ChannelAdapter } from './channel-adapter'

const request = { title: 'Send reply', summary: 'to Maya', command: 'imsg send' }
const offline: ChannelAdapter = { platform: 'imessage', send: async () => { throw new Error('Messages needs Automation permission.') } }
const missing: ChannelAdapter = { platform: 'whatsapp', send: () => { throw new Error('WhatsApp bridge is not connected for this account.') } }

const thrown = await requestApprovalViaChannel([offline], 'imessage:+447700900123', request)
assert.deepEqual(thrown, { ok: false, error: 'Messages needs Automation permission.', fallbackToApp: true }, 'a throwing plain-text send falls back to the app')
const sync = await requestApprovalViaChannel([missing], 'whatsapp:wa_1:447700900123@s.whatsapp.net', request)
assert.deepEqual(sync, { ok: false, error: 'WhatsApp bridge is not connected for this account.', fallbackToApp: true })

const refused: ChannelAdapter = { platform: 'imessage', send: async () => ({ ok: false, error: 'not delivered' }) }
assert.deepEqual(await requestApprovalViaChannel([refused], 'imessage:+447700900123', request), { ok: false, error: 'not delivered', fallbackToApp: true })
