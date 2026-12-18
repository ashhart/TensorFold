import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../../reading/reading-test-harness'

const source = (id: string, label: string) => ({ id, label, enabled: true, baseUrl: `https://${id}.example.test`, token: `token-${id}`, allowedRooms: '', channelPrompt: '', allowPrivateNetwork: false, lastError: null, updatedAt: 1 })

function mount(verify: (id: string) => Promise<unknown>) {
  const hooks = harness()
  let draft: any = { matrix: { lastSyncAt: null, sources: [source('matrix-a', 'Account A'), source('matrix-b', 'Account B')] } }
  const ctx: any = { get draft() { return draft }, setDraft: (next: any) => { draft = typeof next === 'function' ? next(draft) : next }, commit() {}, connectorStatus: {} }
  const { MatrixConnector } = load('src/components/settings/connectors/MatrixConnector.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../../lib/ipc': { api: { verifyMatrix: verify } }, '../../../lib/brand': { BrandIcon: 'brand-icon' }, '../../../lib/icons': { Icon: 'icon' },
    '../../ui': { Button: 'ui-button', Field: 'ui-field', Input: 'ui-input', Toggle: 'ui-toggle' }, '../shared': { Section: 'section' },
    './ConnectorStatusChip': { ConnectorStatusChip: 'status-chip' },
  })
  const render = () => { const tree = hooks.render(() => MatrixConnector({ ctx: { ...ctx, draft } })); hooks.flush(); return tree }
  const hasKey = (node: any, key: string) => node.key === key || node.key === `.$${key}` || String(node.key ?? '').endsWith(`:$${key}`)
  const card = (id: string) => find(render(), (node) => hasKey(node, id))
  const verifyButton = (id: string) => find(card(id), (node) => node.type === 'ui-button' && node.props.icon === 'shield')
  const field = (id: string, type: string) => find(card(id), (node) => node.type === 'ui-input' && (type === 'password' ? node.props.type === 'password' : node.props.value === draft.matrix.sources.find((s: any) => s.id === id).baseUrl))
  const check = async (id: string) => { await verifyButton(id).props.onClick(); await settle(); render() }
  return { hooks, card, check, field, cardText: (id: string) => text(card(id)) }
}

const verified = mount(async (id) => ({ ok: true, userId: id === 'matrix-a' ? '@alpha:example.test' : '@beta:example.test' }))
await verified.check('matrix-a')
assert.match(verified.cardText('matrix-a'), /Connected as @alpha:example\.test/)
assert.doesNotMatch(verified.cardText('matrix-b'), /Connected as/, 'Account A verification is not shown under account B')
verified.field('matrix-b', 'password').props.onChange({ target: { value: 'token-b-new' } })
assert.match(verified.cardText('matrix-a'), /Connected as @alpha/, 'Editing account B keeps account A result')
verified.field('matrix-a', 'password').props.onChange({ target: { value: 'token-a-new' } })
assert.doesNotMatch(verified.cardText('matrix-a'), /Connected as/, 'Changing the verified token clears its result')
await verified.check('matrix-a')
verified.field('matrix-a', 'url').props.onChange({ target: { value: 'https://moved.example.test' } })
assert.doesNotMatch(verified.cardText('matrix-a'), /Connected as/, 'Changing the verified homeserver clears its result')
await verified.check('matrix-b')
assert.match(verified.cardText('matrix-b'), /Connected as @beta:example\.test/)
assert.doesNotMatch(verified.cardText('matrix-a'), /Connected as/)
verified.hooks.cleanup()

const refused = mount(async () => { throw new Error('Synthetic homeserver refusal') })
await refused.check('matrix-b')
assert.match(refused.cardText('matrix-b'), /Verification failed/, 'A failed verification is shown under its own account')
assert.doesNotMatch(refused.cardText('matrix-a'), /Verification failed/, 'A failed verification is not shown under another account')
refused.hooks.cleanup()

// Credentials edited while a verification is pending make its late answer stale; other accounts' edits do not.
for (const edit of ['password', 'url', 'other account'] as const) {
  const pending: { id: string; resolve(value: unknown): void }[] = []
  const late = mount((id) => new Promise((resolve) => pending.push({ id, resolve })))
  await late.check('matrix-a')
  assert.deepEqual(pending.map((entry) => entry.id), ['matrix-a'], `${edit}: account A verification is pending`)
  const target = edit === 'other account' ? late.field('matrix-b', 'password') : late.field('matrix-a', edit)
  target.props.onChange({ target: { value: edit === 'url' ? 'https://moved.example.test' : 'token-new' } })
  pending[0].resolve({ ok: true, userId: '@alpha:example.test' }); await settle()
  assert.doesNotMatch(late.cardText('matrix-b'), /Connected as/, `${edit}: account B never shows A's result`)
  if (edit === 'other account') {
    assert.match(late.cardText('matrix-a'), /Connected as @alpha:example\.test/, 'Editing account B keeps A\'s late result')
  } else {
    assert.doesNotMatch(late.cardText('matrix-a'), /Connected as/, `${edit}: an old success is not shown for edited credentials`)
    await late.check('matrix-a')
    pending[1].resolve({ ok: true, userId: '@alpha-new:example.test' }); await settle()
    assert.match(late.cardText('matrix-a'), /Connected as @alpha-new:example\.test/, `${edit}: a fresh verification still shows`)
  }
  late.hooks.cleanup()
}
console.log('Matrix verification results stay with the account and credentials they checked')
