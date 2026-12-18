import assert from 'node:assert/strict'
import { harness, load, settle } from '../reading/reading-test-harness'

const hook = harness()
let finishPoll: (result: any) => void = () => {}
const api = { platform: 'desktop', pollTelegram: () => new Promise((resolve) => { finishPoll = resolve }) }
const { useBotConnectors } = load('src/components/settings/useBotConnectors.ts', {
  react: hook.hooks, '../../lib/ipc': { api },
  '../../lib/whatsapp-status': { applyWhatsAppRuntimeSnapshot: (value: unknown) => value, applyWhatsAppStatusPush: (value: unknown) => value },
})
let draft: any = {
  imessage: { enabled: false },
  botControl: { telegram: { enabled: true, lastUpdateId: 10 }, whatsapp: { enabled: false } },
  whatsapp: { sources: [] },
}
const draftRef = { current: draft }
const saved: any[] = []
const commit = (next: any) => { saved.push(next); draft = next; draftRef.current = next }
const render = () => hook.render(() => useBotConnectors({ draft, setDraft: () => {}, commit, patch: () => {}, draftRef }, () => {}))

const polling = render().pollTelegram()
render().toggleImessage(true)
assert.equal(draft.imessage.enabled, true, 'iMessage is switched on while the poll runs')
finishPoll({ ok: true, processed: 2, skipped: 0, lastUpdateId: 12 })
await polling
await settle()
const last = saved.at(-1)
assert.equal(last.botControl.telegram.lastUpdateId, 12, 'The poll result is saved')
assert.equal(last.botControl.telegram.enabled, true)
assert.equal(last.imessage.enabled, true, 'A setting changed while Telegram was polling is not reverted')
console.log('A Telegram poll result is saved on top of settings changed while the poll was running.')
