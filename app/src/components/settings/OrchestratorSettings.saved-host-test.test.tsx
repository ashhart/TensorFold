import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const host = (id: string, name: string, enabled: boolean) => ({ id, name, serverUrl: `https://${id}.example.test`, authToken: `token-${id}`, enabled, lastConnectedAt: null, lastError: null, createdAt: 1, updatedAt: 1 })
const initial = () => ({
  remoteControl: { enabled: false, serverName: '', port: 8765, lastError: null },
  remoteClient: { enabled: false, serverUrl: '', authToken: '', lastConnectedAt: null, lastError: null },
  remoteOrchestrators: [host('host-a', 'Host A', true), host('host-b', 'Host B', false)],
  defaultExecutionTarget: 'local', defaultOrchestratorId: null,
})

function mount() {
  const hooks = harness()
  const replies: ((result: unknown) => void)[] = []
  const saves: any[] = []
  let draft: any = initial()
  const getRemoteSnapshot = () => new Promise((resolve) => replies.push(resolve))
  const { OrchestratorSettings } = load('src/components/settings/OrchestratorSettings.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../lib/icons': { Icon: 'icon' }, '../../lib/ipc': { api: { getRemoteSnapshot, writeClipboard: async () => ({ ok: true }) } },
    '../ui': { Button: 'ui-button', Field: 'ui-field', Input: 'ui-input', Toggle: 'ui-toggle' },
    './shared': { AdvancedSection: 'advanced', Section: 'section', SettingsPane: 'pane' }, './QrCode': { QrCode: 'qr' },
    './MobileConnectionPanel': { MobileConnectionPanel: 'mobile-panel' },
  })
  // Like Settings.tsx, every render hands out commit helpers that close over that render's draft.
  const ctx = () => {
    const snapshot = draft
    const commit = (next: any) => { draft = next; saves.push(next) }
    return {
      draft: snapshot, setDraft: (next: any) => { draft = typeof next === 'function' ? next(draft) : next }, commit,
      commitRemoteOrchestrators: (remoteOrchestrators: any[]) => commit({ ...snapshot, remoteOrchestrators }),
      commitRemoteControl() {}, commitRemoteClient() {}, revealRemotePairing() {}, regenerateRemoteToken() {}, refreshRemoteStatus() {}, testRemoteClient() {},
      remoteBusy: null, remotePairing: null, remoteTest: null, remoteNotice: null, studioStatus: { url: null, listening: false },
    }
  }
  const render = () => { const tree = hooks.render(() => OrchestratorSettings({ ctx: ctx() })); return tree }
  const hasKey = (node: any, key: string) => node.key === key || node.key === `.$${key}` || String(node.key ?? '').endsWith(`:$${key}`)
  const row = (id: string) => find(render(), (node) => hasKey(node, id))
  const button = (id: string, label: string) => find(row(id), (node) => node.type === 'ui-button' && (text(node) === label || node.props['aria-label'] === label))
  return { hooks, replies, saves, get draft() { return draft }, set draft(next: any) { draft = next }, render, row, button }
}

const ids = (draft: any) => draft.remoteOrchestrators.map((item: any) => item.id)

const removed = mount()
const pending = removed.button('host-a', 'Test').props.onClick()
removed.render()
removed.button('host-b', 'Remove Host B').props.onClick()
removed.render()
assert.deepEqual(ids(removed.draft), ['host-a'])
removed.replies[0]({ ok: true, name: 'Host A' })
await pending; await settle()
assert.deepEqual(ids(removed.draft), ['host-a'], 'A host removed during the test is not restored')
assert.equal(typeof removed.draft.remoteOrchestrators[0].lastConnectedAt, 'number', 'The tested host records the connection')
assert.equal(removed.draft.remoteOrchestrators[0].lastError, null)

const edited = mount()
const editing = edited.button('host-a', 'Test').props.onClick()
edited.render()
edited.button('host-b', 'Enable').props.onClick()
edited.render()
edited.button('host-b', 'Make default').props.onClick()
edited.draft = { ...edited.draft, defaultExecutionTarget: 'orchestrator' }
edited.render()
edited.replies[0]({ ok: false, error: 'Synthetic refusal' })
await editing; await settle()
assert.deepEqual(ids(edited.draft), ['host-b', 'host-a'], 'A default chosen during the test is kept')
assert.equal(edited.draft.remoteOrchestrators[0].enabled, true, 'A host enabled during the test stays enabled')
assert.equal(edited.draft.defaultExecutionTarget, 'orchestrator', 'Other settings changed during the test are kept')
assert.equal(edited.draft.remoteOrchestrators[1].lastError, 'Synthetic refusal', 'A failed test is still recorded on its host')

const gone = mount()
const leaving = gone.button('host-a', 'Test').props.onClick()
gone.render()
gone.button('host-a', 'Remove Host A').props.onClick()
gone.render()
const savesBefore = gone.saves.length
gone.replies[0]({ ok: true, name: 'Host A' })
await leaving; await settle()
assert.deepEqual(ids(gone.draft), ['host-b'], 'The tested host is not restored after its removal')
assert.equal(gone.saves.length, savesBefore, 'A result for a removed host saves nothing')

const moved = mount()
const moving = moved.button('host-a', 'Test').props.onClick()
moved.draft = { ...moved.draft, remoteOrchestrators: moved.draft.remoteOrchestrators.map((item: any) => item.id === 'host-a' ? { ...item, serverUrl: 'https://moved.example.test' } : item) }
moved.render()
moved.replies[0]({ ok: true, name: 'Host A' })
await moving; await settle()
assert.equal(moved.draft.remoteOrchestrators[0].lastConnectedAt, null, 'A result for an old endpoint is not stamped on the new one')
assert.equal(moved.draft.remoteOrchestrators[0].serverUrl, 'https://moved.example.test')

const plain = mount()
const checking = plain.button('host-b', 'Test').props.onClick()
plain.replies[0]({ ok: true, name: 'Renamed B' })
await checking; await settle()
assert.equal(plain.draft.remoteOrchestrators[1].name, 'Renamed B', 'An undisturbed test still records the host name')
assert.equal(typeof plain.draft.remoteOrchestrators[1].lastConnectedAt, 'number')
console.log('Saved Orchestrator tests keep edits made while they wait')
