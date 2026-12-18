import assert from 'node:assert/strict'
import type { Room, Thread } from '../../../../electron/agent/types'
import type { RemoteTelegramSettings } from '../../../../electron/agent/telegram-remote/policy'
import { createTelegramRemoteService } from '../../../../electron/agent/telegram-remote/service'
import type { TelegramRemoteConfigInput } from '../../../../shared/telegram-remote'
import { find, harness, jsx, load, settle, text } from '../../reading/reading-test-harness'

const thread = (id: string, title: string): Thread => ({ id, title, kind: 'chat', status: 'idle', apiMessages: [], timeline: [], createdAt: 1, updatedAt: 1, cwd: '/synthetic', model: 'local-test', providerId: 'local' })
const room = (id: string, name: string): Room => ({ id, name, state: 'running', projectId: 'synthetic', problem: 'Synthetic task', seats: [], events: [], finalText: '', createdAt: 1, updatedAt: 1 })
const session = { ownerKey: 'telegram:7:7', authorizationRevision: 'synthetic', target: { kind: 'chief' as const }, lastUpdateId: 4, updatedAt: 1, recentMessageTimes: [] }
const settings: RemoteTelegramSettings = { enabled: true, polling: false, botToken: 'synthetic-token', allowedChatIds: '7', allowedUserIds: '7', lastUpdateId: 4, lastPollAt: null, lastError: null,
  remote: { enabled: true, scope: 'selected', threadIds: ['chat-a', 'chat-b', 'chat-c'], roomIds: ['room-a', 'room-b'], revision: 1, sessions: [session] } }
const threads = [thread('chat-a', 'Alpha'), thread('chat-b', 'Beta'), thread('chat-c', 'Gamma'), thread('chat-d', 'Delta')]
const rooms = [room('room-a', 'Ops'), room('room-b', 'Docs')]
const service = createTelegramRemoteService({ settings: () => settings, threads: () => threads, rooms: () => rooms, persist: async () => {}, dispatchTurn: async () => ({ status: 'completed', text: '' }) })
const saves: TelegramRemoteConfigInput[] = []
const api = {
  listTelegramRemoteTargets: async () => service.getStatus(),
  configureTelegramRemote: (input: TelegramRemoteConfigInput) => { saves.push(structuredClone(input)); return service.configureRemote(input) },
}
const hooks = harness()
const { TelegramRemoteSettingsPanel } = load('src/components/settings/connectors/TelegramRemoteSettingsPanel.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../../lib/ipc': { api }, '../../ui': { Button: 'button', Toggle: 'toggle' },
})
const render = () => { const tree = hooks.render(() => TelegramRemoteSettingsPanel({ ctx: {}, connected: true })); hooks.flush(); return tree }
const button = (tree: unknown, label: string) => find(tree, (node) => node.type === 'button' && text(node) === label)
const checkbox = (tree: unknown, label: string) => find(find(tree, (node) => node.type === 'label' && text(node).startsWith(label)), (node) => node.type === 'input')
render(); await settle()
let tree = render()
checkbox(tree, 'Alpha').props.onChange({ target: { checked: false } })
checkbox(render(), 'Delta').props.onChange({ target: { checked: true } })
find(render(), (node) => node.type === 'toggle').props.onChange(false)
tree = render()
assert.match(text(tree), /Unsaved remote access changes/)
assert.equal(button(tree, 'Turn remote access off').props.disabled, false, 'Access the host still grants can be turned off while the draft toggle is off')
threads[0].archivedAt = 2
threads[1].archivedAt = 2
rooms[0].state = 'archived'
button(tree, 'Turn remote access off').props.onClick(); await settle(); await settle()
assert.deepEqual(saves, [{ enabled: false, scope: 'selected', threadIds: ['chat-c'], roomIds: ['room-b'] }], 'Turning access off sends no removed, unsaved or ineligible target')
assert.equal(settings.remote?.enabled, false, 'A saved chat archived elsewhere no longer stops the host from turning access off')
assert.deepEqual(settings.remote?.sessions, [], 'Turning access off revokes existing remote sessions')
tree = render()
assert.equal(find(tree, (node) => node.props?.role === 'alert'), undefined)
assert.match(text(tree), /Remote access is off; existing remote sessions were revoked/)
assert.doesNotMatch(text(tree), /Unsaved remote access changes/)
assert.equal(checkbox(tree, 'Delta').props.checked, false, 'the panel shows the scope the host kept')
assert.equal(button(tree, 'Turn remote access off').props.disabled, true, 'access that is already off cannot be turned off again')
find(tree, (node) => node.type === 'toggle').props.onChange(true)
checkbox(render(), 'Delta').props.onChange({ target: { checked: true } })
button(render(), 'Save remote access').props.onClick(); await settle()
assert.deepEqual(saves[1], { enabled: true, scope: 'selected', threadIds: ['chat-c', 'chat-d'], roomIds: ['room-b'] }, 'Save still sends the edited scope')
assert.deepEqual(settings.remote && [settings.remote.enabled, settings.remote.threadIds], [true, ['chat-c', 'chat-d']])
console.log('PASS turning Telegram remote access off drops removed, unsaved and ineligible targets and revokes access')
