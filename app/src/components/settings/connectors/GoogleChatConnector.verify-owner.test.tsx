import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../../reading/reading-test-harness'

const source = (id: string, label: string) => ({ id, label, enabled: true, webhookUrl: `https://${id}.example.test/hook`, accessToken: `token-${id}`, allowedChannels: '', channelPrompt: '', lastError: null, updatedAt: 1 })

function mount(verify: (id: string) => Promise<unknown>) {
  const hooks = harness()
  let draft: any = { googlechat: { lastSyncAt: null, sources: [source('space-a', 'Space A'), source('space-b', 'Space B')] } }
  const ctx: any = { get draft() { return draft }, setDraft: (next: any) => { draft = typeof next === 'function' ? next(draft) : next }, commit() {}, connectorStatus: {} }
  const removeGoogleChatSource = async (id: string) => ({ ...draft.googlechat, sources: draft.googlechat.sources.filter((s: any) => s.id !== id) })
  const { GoogleChatConnector } = load('src/components/settings/connectors/GoogleChatConnector.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../../lib/ipc': { api: { verifyGoogleChat: verify, removeGoogleChatSource } }, '../../../lib/brand': { BrandIcon: 'brand-icon' }, '../../../lib/icons': { Icon: 'icon' },
    '../../ui': { Button: 'ui-button', Field: 'ui-field', Input: 'ui-input', Toggle: 'ui-toggle' }, '../shared': { Section: 'section' },
    './ConnectorStatusChip': { ConnectorStatusChip: 'status-chip' },
  })
  const render = () => { const tree = hooks.render(() => GoogleChatConnector({ ctx: { ...ctx, draft } })); hooks.flush(); return tree }
  const card = (id: string) => {
    const list = find(render(), (node) => node.type === 'div' && node.props.className === 'space-y-3')
    assert.ok(list, 'The Google Chat source list is rendered')
    const found = [list.props.children].flat(Infinity).find((node: any) => node?.key === id)
    assert.ok(found, `The ${id} card is rendered`)
    return found
  }
  const present = (id: string) => draft.googlechat.sources.some((s: any) => s.id === id)
  const verifyButton = (id: string) => {
    const button = find(card(id), (node) => node.type === 'ui-button' && node.props.icon === 'shield')
    assert.ok(button, `The ${id} Verify button is rendered`)
    return button
  }
  const field = (id: string, key: 'webhookUrl' | 'accessToken') => {
    const value = draft.googlechat.sources.find((s: any) => s.id === id)[key]
    const input = find(card(id), (node) => node.type === 'ui-input' && node.props.type === 'password' && node.props.value === value)
    assert.ok(input, `The ${id} ${key} field is rendered`)
    return input
  }
  const edit = (id: string, key: 'webhookUrl' | 'accessToken', value: string) => field(id, key).props.onChange({ target: { value } })
  const check = async (id: string) => { await verifyButton(id).props.onClick(); await settle(); render() }
  const start = (id: string) => verifyButton(id).props.onClick() as Promise<void>
  const remove = (id: string) => find(card(id), (node) => node.type === 'button').props.onClick()
  return { hooks, check, start, remove, edit, present, cardText: (id: string) => text(card(id)) }
}

const verified = mount(async (id) => ({ ok: true, mode: 'token', space: id === 'space-a' ? 'spaces/alpha' : 'spaces/beta' }))
await verified.check('space-a')
assert.match(verified.cardText('space-a'), /Verified \(token · spaces\/alpha\)/)
assert.doesNotMatch(verified.cardText('space-b'), /Verified/, 'Space A verification is not shown under space B')
verified.edit('space-b', 'accessToken', 'token-b-new')
assert.match(verified.cardText('space-a'), /Verified/, 'Editing space B keeps the space A result')
verified.edit('space-a', 'accessToken', 'token-a-new')
assert.doesNotMatch(verified.cardText('space-a'), /Verified/, 'Changing the verified access token clears its result')
await verified.check('space-a')
verified.edit('space-a', 'webhookUrl', 'https://moved.example.test/hook')
assert.doesNotMatch(verified.cardText('space-a'), /Verified/, 'Changing the verified webhook URL clears its result')
await verified.check('space-b')
assert.match(verified.cardText('space-b'), /Verified \(token · spaces\/beta\)/)
assert.doesNotMatch(verified.cardText('space-a'), /Verified/)
verified.hooks.cleanup()

const refused = mount(async () => { throw new Error('Synthetic space refusal') })
await refused.check('space-b')
assert.match(refused.cardText('space-b'), /Verification failed/, 'A failed verification is shown under its own space')
assert.doesNotMatch(refused.cardText('space-a'), /Verification failed/, 'A failed verification is not shown under another space')
refused.hooks.cleanup()

const replies: { settle: (ok: boolean) => void }[] = []
const waiting = mount((id) => new Promise((resolve, reject) => {
  replies.push({ settle: (ok) => ok ? resolve({ ok: true, mode: 'webhook', space: `spaces/${id}` }) : reject(new Error('Synthetic space refusal')) })
}))
const answer = async (ok: boolean, pending: Promise<void>) => { replies.shift()!.settle(ok); await pending; await settle() }
let pending = waiting.start('space-a')
assert.match(waiting.cardText('space-a'), /Verifying/)
waiting.edit('space-a', 'webhookUrl', 'https://edited.example.test/hook')
await answer(true, pending)
assert.doesNotMatch(waiting.cardText('space-a'), /Verified/, 'A success for the webhook URL replaced mid-check is not shown')
assert.doesNotMatch(waiting.cardText('space-b'), /Verified/, 'A stale success is not shown under another space')
assert.doesNotMatch(waiting.cardText('space-a'), /Verifying/, 'The busy state ends with the stale reply')
pending = waiting.start('space-a')
waiting.edit('space-a', 'accessToken', 'token-a-edited')
await answer(true, pending)
assert.doesNotMatch(waiting.cardText('space-a'), /Verified/, 'A success for the access token replaced mid-check is not shown')
pending = waiting.start('space-a')
waiting.edit('space-a', 'accessToken', 'token-a-again')
await answer(false, pending)
assert.doesNotMatch(waiting.cardText('space-a'), /Verification failed/, 'A failure for the token replaced mid-check is not shown')
pending = waiting.start('space-a')
waiting.edit('space-b', 'webhookUrl', 'https://other.example.test/hook')
await answer(true, pending)
assert.match(waiting.cardText('space-a'), /Verified \(webhook · spaces\/space-a\)/, 'Editing another space keeps a fresh check of this one')
assert.doesNotMatch(waiting.cardText('space-b'), /Verified/)
pending = waiting.start('space-b')
await waiting.remove('space-b')
assert.equal(waiting.present('space-b'), false, 'The space is removed while its check is pending')
await answer(true, pending)
assert.doesNotMatch(waiting.cardText('space-a'), /spaces\/space-b/, 'A reply for a removed space is never shown elsewhere')
pending = waiting.start('space-a')
await answer(false, pending)
assert.match(waiting.cardText('space-a'), /Verification failed/, 'A fresh failure is still shown under its own space')
waiting.hooks.cleanup()
console.log('Google Chat verification results stay with the space and credentials they checked')
