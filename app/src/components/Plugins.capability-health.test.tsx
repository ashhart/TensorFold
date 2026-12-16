import assert from 'node:assert/strict'
import * as catalog from '../../shared/connector-catalog'
import * as capabilities from '../lib/capabilities'
import * as pluginLibrary from '../lib/plugin-library'
import { find, harness, jsx, load, settle } from './reading/reading-test-harness'

const [first, second] = capabilities.BUILTIN_CAPABILITIES
const saved: any[] = []
const disabledCheck = { status: 'warning', checkedAt: 1, lastError: 'Capability is disabled in Settings.' }
const otherCheck = { status: 'ok', checkedAt: 2, lastError: null }
const state: any = {
  settings: { capabilities: { disabledCapabilityIds: [first.id], health: { [first.id]: disabledCheck, [second.id]: otherCheck }, packagedPlugins: [], localScripts: [] } },
  status: {}, threads: [],
  saveSettings: async (next: any) => { saved.push(next); state.settings = next },
}
const useStore = Object.assign((select: (input: any) => unknown) => select(state), { getState: () => state })
const hooks = harness()
const { Plugins } = load('src/components/Plugins.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
  '../lib/icons': { Icon: 'icon' }, '../lib/brand': { BrandIcon: 'brand-icon', connectorBrand: () => null }, './ui': { Button: 'button', Input: 'input', Toggle: 'toggle' },
  '../lib/ipc': { api: { getAssistantSnapshot: async () => null, getMcpSnapshot: async () => null, getWebhooks: async () => null } },
  '../lib/store': { useStore, requestConnectorSetup() {} }, '../../shared/connector-catalog': catalog, './WebhooksPanel': { WebhooksPanel: 'webhooks-panel' },
  './McpTransportFields': { Labeled: 'labeled', McpTransportFields: 'mcp-fields' }, '../lib/capabilities': capabilities, '../lib/plugin-library': pluginLibrary,
  './PluginLibraryCards': {
    CapabilityTile: 'capability-tile', ExecutableTrustCard: 'trust-card', LibraryEmpty: 'library-empty', SourceCapabilityCard: 'source-card',
    capabilityHealthCheck: () => otherCheck, pluginTrustItem: (item: unknown) => item, scriptTrustItem: (item: unknown) => item, sourceCards: () => [],
  },
})
const render = () => { const tree = hooks.render(() => Plugins()); hooks.flush(); return tree }
const tile = (tree: unknown, id: string) => find(tree, (node) => node.type === 'capability-tile' && node.props.capability.id === id)
render()
await settle()
let tree = render()
assert.equal(tile(tree, first.id)?.props.health?.lastError, 'Capability is disabled in Settings.', 'the earlier check found the capability disabled')
tile(tree, first.id).props.onToggle(true)
await settle()
tree = render()
assert.equal(saved.length, 1, 'enabling the capability saves settings once')
assert.ok(!saved[0].capabilities.disabledCapabilityIds.includes(first.id), 'the capability is enabled')
assert.equal(tile(tree, first.id).props.enabled, true)
assert.equal(tile(tree, first.id).props.health, undefined, 'An enabled capability no longer shows the check that found it disabled')
assert.deepEqual(saved[0].capabilities.health, { [second.id]: otherCheck }, 'checks of other capabilities are kept')
console.log('PASS toggling a built-in capability drops the setup check made for its previous state')
