import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../../reading/reading-test-harness'
import { stampSecretRotations } from '../../../../electron/agent/secret-rotation'
import * as connectionState from './messaging-connection-state'

const hooks = harness()
const persistence = load('src/components/settings/connectors/useMessagingDraftState.ts', { react: hooks.hooks })
const { TelegramConnector } = load('src/components/settings/connectors/TelegramConnector.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../lib/ipc': { api: { verifyTelegram: async () => ({ ok: true, username: 'example_bot' }) } },
  '../../../lib/brand': { BrandIcon: 'span' }, '../../ui': { Button: 'button', Field: 'label', Input: 'input', Toggle: 'input' }, '../shared': { Section: 'section' },
  './MessagingSetupGuide': { MessagingSetupGuide: 'div' }, './messaging-connection-state': connectionState,
  './TelegramRemoteSettingsPanel': { TelegramRemoteSettingsPanel: 'div' }, './useMessagingDraftState': persistence,
})
const saved = { enabled: true, botToken: '••••••••', allowedChatIds: '12345', allowedUserIds: '67890', polling: false, lastUpdateId: null, lastPollAt: null, lastError: null, secretRotations: { botToken: 1 } }
let draft: any = { botControl: { telegram: saved } }, persisted: any = draft, stamp = 1
const saves: any[] = []
const ctx = {
  get draft() { return draft }, get persistedSettings() { return persisted }, setDraft: (next: any) => { draft = typeof next === 'function' ? next(draft) : next },
  save: async (next: any) => {
    const before = persisted.botControl.telegram, telegram = next.botControl.telegram
    const stamped = stampSecretRotations(telegram, before, { botToken: [telegram.botToken, before.botToken] }, ++stamp)
    saves.push(telegram); draft = persisted = { ...next, botControl: { ...next.botControl, telegram: stamped } }
  },
}
const render = () => { hooks.render(() => TelegramConnector({ ctx })); hooks.flush(); return hooks.render(() => TelegramConnector({ ctx })) }
const button = (label: string) => { const node = find(render(), (item) => item.type === 'button' && item.props.children === label); assert.ok(node, label); return node }
const status = () => { const node = find(render(), (item) => item.type === 'p' && item.props.role === 'status' && !text(item).startsWith('These are unsaved')); return node ? text(node) : null }

await button('Save and verify token').props.onClick(); await settle()
assert.equal(status(), 'Verified as @example_bot'); button('Verify again')
await button('Remove token').props.onClick(); await settle()
assert.equal(saves.at(-1).botToken, '', 'Remove token saves an empty token'); assert.equal(draft.botControl.telegram.secretRotations.botToken, null)
assert.equal(status(), 'Disconnected and the saved bot token was removed from TensorFold; revoke it in BotFather if needed.',
  'The removal message survives the token rotation that the removal itself caused')
assert.equal(status(), 'Disconnected and the saved bot token was removed from TensorFold; revoke it in BotFather if needed.', 'and stays on later renders')
button('Save and verify token')

draft = persisted = { botControl: { telegram: { ...saved, enabled: false, secretRotations: { botToken: ++stamp } } } }
await button('Save and verify token').props.onClick(); await settle()
assert.equal(status(), 'Verified as @example_bot'); button('Verify again')
draft = persisted = { botControl: { telegram: { ...draft.botControl.telegram, secretRotations: { botToken: ++stamp } } } }
assert.equal(status(), null, 'A token rotated elsewhere still drops a verified connection')
button('Save and verify token')
console.log('PASS removing the Telegram bot token keeps its confirmation and BotFather reminder')
