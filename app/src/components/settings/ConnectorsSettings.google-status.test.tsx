import assert from 'node:assert/strict'
import * as catalog from '../../../shared/connector-catalog'
import { find, harness, jsx, load, settle } from '../reading/reading-test-harness'

Object.defineProperty(globalThis, 'window', { configurable: true, value: { addEventListener() {}, removeEventListener() {} } })
let accounts: Array<Record<string, unknown>> = []
const account = (status: string, lastError?: string) => ({ id: 'acct-1', email: 'person@example.com', revision: 2, capabilities: [], status, connectedAt: 1, ...(lastError ? { lastError } : {}) })
const api = { getAssistantSnapshot: async () => ({ connectors: [] }), googleWorkspaceStatus: async () => ({ clientConfigured: true, accounts }) }
const imports: Record<string, unknown> = {
  'react/jsx-runtime': jsx, '../../../shared/connector-catalog': catalog, '../../lib/ipc': { api }, '../OriginalDiagnostic': { OriginalDiagnostic: 'diagnostic' },
  '../../lib/store': { consumeConnectorSetup: () => null, SETTINGS_SECTION_REQUEST_EVENT: 'settings-section' },
  '../../lib/brand': { BrandIcon: 'brand-icon', connectorBrand: () => null }, '../ui': { Button: 'button' }, '../../lib/icons': { Icon: 'icon' }, './shared': { SettingsPane: 'pane' },
}
for (const name of ['GoogleWorkspace', 'Telegram', 'Email', 'Slack', 'Discord', 'Mattermost', 'Matrix', 'GoogleChat', 'Documents', 'Browser', 'BotControl', 'WhatsAppBridge']) {
  imports[`./connectors/${name}Connector`] = { [`${name}Connector`]: 'connector' }
}
const googleCard = async () => {
  const hooks = harness()
  const { ConnectorsSettings } = load('src/components/settings/ConnectorsSettings.tsx', { ...imports, react: hooks.hooks })
  hooks.render(() => ConnectorsSettings({ ctx: {} }))
  hooks.flush()
  await settle()
  const card = find(hooks.render(() => ConnectorsSettings({ ctx: {} })), (node) => node.type === 'button' && !!find(node, (inner) => inner.type === 'span' && inner.props.children === 'Google'))
  assert.ok(card, 'the Google card renders')
  return find(card, (node) => node.type === 'span' && node.props.className === 'text-[12px] text-ink-2')?.props.children
}
accounts = [account('disconnected')]
assert.equal(await googleCard(), 'Set up', 'A Google account disconnected on purpose does not leave the card on Needs attention')
accounts = [account('needs-reauthorization')]
assert.equal(await googleCard(), 'Needs attention', 'an account that must sign in again still needs attention')
accounts = [account('disconnected', 'Disconnected locally; Google revocation could not be confirmed.')]
assert.equal(await googleCard(), 'Needs attention', 'an unconfirmed revocation still needs attention')
accounts = [account('disconnected'), { ...account('connected'), id: 'acct-2' }]
assert.equal(await googleCard(), 'Connected')
console.log('PASS the Google connection card reads Set up after a deliberate disconnect and flags only accounts that need action')
