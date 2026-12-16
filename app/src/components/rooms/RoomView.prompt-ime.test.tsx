import assert from 'node:assert/strict'
import * as attachmentHelpers from '../../lib/attachments'
import * as roomModes from '../../lib/room-modes'
import { find, harness, jsx, load, settle } from '../reading/reading-test-harness'

const hooks = harness()
hooks.hooks.useLayoutEffect = hooks.hooks.useEffect
const components = new Proxy({}, { get: (_target, name) => name === '__esModule' ? true : () => null })
const roomHelpers = load('src/components/rooms/helpers.tsx', {
  '../../lib/room-modes': roomModes, '../../lib/format': { relativeTime: () => '' }, '../../lib/policy': { allowedProviders: () => [], projectDefaultModel: () => null },
  '../../lib/provider-accounts': { providerAccountChoices: () => [] }, 'react/jsx-runtime': jsx,
})
const started: unknown[][] = [], steered: unknown[][] = []
const store: any = {
  rooms: [{ id: 'room-a', name: 'Room A', projectId: 'project', seats: [{ id: 'seat', name: 'Builder', providerId: 'provider', model: 'model' }], events: [], state: 'idle', problem: '', memory: [] }],
  projects: [{ id: 'project', name: 'Project', root: '/workspace' }], roomStatus: { 'room-a': 'idle' }, roomLive: {}, tickets: [], jobs: [], rightPanelHidden: true,
  settings: { providers: [], voice: { enabled: false, ttsEnabled: false, autoReadRoomUpdates: false } },
  startRoom: async (...args: unknown[]) => { started.push(args); store.roomStatus['room-a'] = 'running' },
  steerRoom: async (...args: unknown[]) => { steered.push(args) },
}
const useStore = Object.assign((select: any) => select(store), { getState: () => store, setState: (patch: any) => Object.assign(store, patch) })
const { RoomView } = load('src/components/rooms/RoomView.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/store': { useStore }, '../../lib/icons': components, '../ui': components,
  '../AttachmentChips': { AttachmentChips: () => null }, '../../lib/attachments': attachmentHelpers, '../../lib/policy': { allowedProviders: () => [] },
  '../../lib/voice': { speakText() {} }, './helpers': roomHelpers, './RoomPanels': components, './RoomGitBanner': components,
  './RoomTimeline': components, './RoomPlans': components, './RoomWorktree': { RoomWorktree: () => null },
})
const render = () => { const tree = hooks.render(() => RoomView({ id: 'room-a' })); hooks.flush(); return tree }
const prompt = () => find(render(), (node) => node.type === 'textarea' && node.props.rows === 1)
const key = (composing: { isComposing?: boolean; keyCode?: number } = {}) => {
  const event = { key: 'Enter', shiftKey: false, keyCode: composing.keyCode ?? 0, nativeEvent: { isComposing: composing.isComposing ?? false, keyCode: composing.keyCode ?? 0 }, defaultPrevented: false, preventDefault() {} }
  prompt().props.onKeyDown(event)
}

render()
prompt().props.onChange({ target: { value: '設計をレビュ' } })
key({ isComposing: true })
await settle()
assert.deepEqual(started, [], 'Enter that confirms an IME candidate does not start the room')
assert.equal(prompt().props.value, '設計をレビュ', 'The prompt keeps the text being composed')
key({ keyCode: 229 })
await settle()
assert.deepEqual(started, [], 'A 229 composition Enter does not start the room')

prompt().props.onChange({ target: { value: '設計をレビューして' } })
key()
await settle()
assert.equal(started.length, 1, 'Enter after composition starts the room')
assert.equal(started[0][0], 'room-a')
assert.equal(started[0][1], '設計をレビューして')

render()
prompt().props.onChange({ target: { value: '@reviewer 確認し' } })
key({ isComposing: true })
await settle()
assert.deepEqual(steered, [], 'Enter during composition does not steer a running room')
prompt().props.onChange({ target: { value: '@reviewer 確認して' } })
key()
await settle()
assert.deepEqual(steered, [['room-a', '@reviewer 確認して']], 'Enter after composition steers the running room')
hooks.cleanup()
console.log('Room prompts wait for IME composition before starting or steering')
