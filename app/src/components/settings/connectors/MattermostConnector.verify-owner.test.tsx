import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../../reading/reading-test-harness'

const source = (id: string, label: string) => ({ id, label, enabled: true, baseUrl: `https://${id}.example.test`, token: `token-${id}`, allowedChannels: '', channelPrompt: '', allowPrivateNetwork: false, lastError: null, updatedAt: 1 })

function mount(verify: (id: string) => Promise<unknown>) {
  const hooks = harness()
  let draft: any = { mattermost: { lastSyncAt: null, sources: [source('server-a', 'Server A'), source('server-b', 'Server B')] } }
  const ctx: any = { get draft() { return draft }, setDraft: (next: any) => { draft = typeof next === 'function' ? next(draft) : next }, commit() {}, connectorStatus: {} }
  const { MattermostConnector } = load('src/components/settings/connectors/MattermostConnector.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../../lib/ipc': { api: { verifyMattermost: verify, removeMattermostSource: async (id: string) => ({ ...draft.mattermost, sources: draft.mattermost.sources.filter((s: any) => s.id !== id) }) } }, '../../../lib/brand': { BrandIcon: 'brand-icon' }, '../../../lib/icons': { Icon: 'icon' },
    '../../ui': { Button: 'ui-button', Field: 'ui-field', Input: 'ui-input', Toggle: 'ui-toggle' }, '../shared': { Section: 'section' },
    './ConnectorStatusChip': { ConnectorStatusChip: 'status-chip' },
  })
  const render = () => { const tree = hooks.render(() => MattermostConnector({ ctx: { ...ctx, draft } })); hooks.flush(); return tree }
  const card = (id: string) => find(render(), (node) => node.type === 'div'
    && node.props.className?.includes('shadow-card')
    && find(node, (child) => child.type === 'ui-input'
      && child.props.value === draft.mattermost.sources.find((source: any) => source.id === id)?.label))
  const verifyButton = (id: string) => find(card(id), (node) => node.type === 'ui-button' && node.props.icon === 'shield')
  const field = (id: string, type: string) => find(card(id), (node) => node.type === 'ui-input' && (type === 'password' ? node.props.type === 'password' : node.props.value === draft.mattermost.sources.find((s: any) => s.id === id).baseUrl))
  const check = async (id: string) => { await verifyButton(id).props.onClick(); await settle(); render() }
  const start = (id: string) => verifyButton(id).props.onClick() as Promise<void>
  const remove = (id: string) => find(card(id), (node) => node.type === 'button').props.onClick()
  return { hooks, check, start, remove, field, cardText: (id: string) => text(card(id)) }
}

const verified = mount(async (id) => ({ ok: true, user: id === 'server-a' ? 'alpha-bot' : 'beta-bot' }))
await verified.check('server-a')
assert.match(verified.cardText('server-a'), /Connected as alpha-bot/)
assert.doesNotMatch(verified.cardText('server-b'), /Connected as/, 'Server A verification is not shown under server B')
verified.field('server-b', 'password').props.onChange({ target: { value: 'token-b-new' } })
assert.match(verified.cardText('server-a'), /Connected as alpha-bot/, 'Editing server B keeps the server A result')
verified.field('server-a', 'password').props.onChange({ target: { value: 'token-a-new' } })
assert.doesNotMatch(verified.cardText('server-a'), /Connected as/, 'Changing the verified token clears its result')
await verified.check('server-a')
verified.field('server-a', 'url').props.onChange({ target: { value: 'https://moved.example.test' } })
assert.doesNotMatch(verified.cardText('server-a'), /Connected as/, 'Changing the verified server URL clears its result')
await verified.check('server-b')
assert.match(verified.cardText('server-b'), /Connected as beta-bot/)
assert.doesNotMatch(verified.cardText('server-a'), /Connected as/)
verified.hooks.cleanup()

const refused = mount(async () => { throw new Error('Synthetic server refusal') })
await refused.check('server-b')
assert.match(refused.cardText('server-b'), /Verification failed/, 'A failed verification is shown under its own server')
assert.doesNotMatch(refused.cardText('server-a'), /Verification failed/, 'A failed verification is not shown under another server')
refused.hooks.cleanup()

const replies: { id: string; settle: (ok: boolean) => void }[] = []
const waiting = mount((id) => new Promise((resolve, reject) => {
  replies.push({ id, settle: (ok) => ok ? resolve({ ok: true, user: `${id}-bot` }) : reject(new Error('Synthetic server refusal')) })
}))
const answer = async (ok: boolean, pending: Promise<void>) => { replies.shift()!.settle(ok); await pending; await settle() }
let pending = waiting.start('server-a')
waiting.field('server-a', 'password').props.onChange({ target: { value: 'token-a-edited' } })
await answer(true, pending)
assert.doesNotMatch(waiting.cardText('server-a'), /Connected as/, 'A success for the token replaced mid-check is not shown')
assert.doesNotMatch(waiting.cardText('server-b'), /Connected as/, 'A stale success is not shown under another server')
pending = waiting.start('server-a')
waiting.field('server-a', 'url').props.onChange({ target: { value: 'https://edited.example.test' } })
await answer(false, pending)
assert.doesNotMatch(waiting.cardText('server-a'), /Verification failed/, 'A failure for the URL replaced mid-check is not shown')
assert.doesNotMatch(waiting.cardText('server-b'), /Verification failed/, 'A stale failure is not shown under another server')
pending = waiting.start('server-a')
waiting.field('server-b', 'password').props.onChange({ target: { value: 'token-b-edited' } })
await answer(true, pending)
assert.match(waiting.cardText('server-a'), /Connected as server-a-bot/, 'Editing another server keeps a fresh check of this one')
assert.doesNotMatch(waiting.cardText('server-b'), /Connected as/)
pending = waiting.start('server-b')
await waiting.remove('server-b')
await answer(true, pending)
assert.doesNotMatch(waiting.cardText('server-a'), /server-b-bot/, 'A reply for a removed server is never shown elsewhere')
pending = waiting.start('server-a')
await answer(false, pending)
assert.match(waiting.cardText('server-a'), /Verification failed/, 'A fresh failure is still shown under its own server')
waiting.hooks.cleanup()
console.log('Mattermost verification results stay with the server and credentials they checked')
