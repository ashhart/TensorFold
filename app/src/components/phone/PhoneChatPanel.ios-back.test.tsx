import assert from 'node:assert/strict'
import * as phoneFormat from './phone-format'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

Object.assign(globalThis, { window: { setInterval: () => 0, clearInterval() {} } })
const actions: unknown[] = []
const mount = async (platform: 'ios' | 'android') => {
  const hooks = harness()
  const session = {
    id: 'session-one', deviceId: `${platform}-device`, name: 'Test phone', platform, transport: platform === 'ios' ? 'mirroring' : 'usb',
    threadId: 'chat-one', actions: 0, startedAt: Date.now(), grantExpiresAt: Date.now() + 600_000,
  }
  const observation = { id: 'screen-one', sessionId: session.id, capturedAt: Date.now(), width: 100, height: 200, nodes: [], warnings: [], image: null, app: null }
  const snapshot = {
    supported: true, adb: { available: true, path: null, version: null }, devices: [], session, observation, busy: false, error: null,
    mirroring: { available: true, detail: null },
  }
  const { PhoneChatPanel } = load('src/components/phone/PhoneChatPanel.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx,
    '../../lib/ipc': { api: { platform: 'darwin', phoneAction: async (input: unknown) => { actions.push(input); return snapshot } } },
    '../../lib/phone': { usePhone: () => ({ snapshot, error: null, pending: false }), runPhoneOperation: (operation: () => unknown) => operation() },
    '../../lib/icons': { Icon: 'icon' }, '../ui': { Button: 'button', IconButton: 'icon-button', Input: 'input' },
    './PhoneGlyph': { PhoneGlyph: 'phone-glyph' }, './PhoneSetup': { PhoneSetup: 'phone-setup' }, './phone-format': phoneFormat,
  })
  const render = () => { const tree = hooks.render(() => PhoneChatPanel({ threadId: 'chat-one', localAllowed: true, onClose() {} })); hooks.flush(); return tree }
  render()
  await settle()
  const tree = render()
  const button = (label: string) => { const node = find(tree, (entry) => entry.type === 'button' && text(entry) === label); assert.ok(node, `${label} is shown`); return node }
  return { back: button('Back'), home: button('Home'), cleanup: () => hooks.cleanup() }
}

const iphone = await mount('ios')
assert.equal(iphone.home.props.disabled, false, 'an iPhone with a fresh screen can still use the controls it supports')
assert.equal(iphone.back.props.disabled, true, 'Back is disabled for an iPhone, whose connection always refuses Back and drops the screen')
iphone.cleanup()

const android = await mount('android')
assert.equal(android.back.props.disabled, false, 'an Android phone keeps Back')
android.back.props.onClick()
await settle()
assert.deepEqual(actions, [{ action: 'back', sessionId: 'session-one', observationId: 'screen-one' }])
android.cleanup()
console.log('Phone Back stays available for Android and is disabled for iPhone connections')
