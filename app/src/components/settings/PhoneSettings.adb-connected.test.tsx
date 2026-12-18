import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const picks: string[] = []
const mount = (session: Record<string, unknown> | null) => {
  const hooks = harness()
  const snapshot = {
    supported: true, adb: { available: true, path: '/opt/platform-tools/adb', version: null }, devices: [], session, observation: null, busy: false,
    error: null, mirroring: { available: true, detail: null },
  }
  const { PhoneSettings } = load('src/components/settings/PhoneSettings.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx,
    '../../lib/ipc': { api: { platform: 'darwin', phonePickAdb: async () => { picks.push('adb'); return snapshot }, openExternal: async () => {} } },
    '../../lib/phone': { usePhone: () => ({ snapshot, error: null, pending: false }), runPhoneOperation: (operation: () => unknown) => operation() },
    '../ui': { Button: 'button' }, '../phone/PhoneGlyph': { PhoneGlyph: 'phone-glyph' }, '../phone/PhoneSetup': { PhoneSetup: 'phone-setup' },
    './shared': { Section: 'section', SettingsPane: 'settings-pane' },
  })
  const tree = hooks.render(() => PhoneSettings())
  const adb = find(tree, (node) => node.type === 'button' && node.props.icon === 'folder')
  assert.ok(adb, 'the Android Platform Tools card shows its adb button')
  return adb
}

const connected = mount({ id: 'session-one', deviceId: 'pixel', name: 'Pixel', platform: 'android', transport: 'usb', threadId: null, actions: 0, startedAt: 1 })
assert.equal(connected.props.disabled, true, 'Choose ADB is disabled while a phone is connected, because the host refuses to change adb then')
assert.equal(text(connected), 'Disconnect first', 'the adb button says the phone must be disconnected first')

const idle = mount(null)
assert.equal(idle.props.disabled, false, 'with no phone connected adb can still be chosen')
assert.equal(text(idle), 'Choose ADB')
idle.props.onClick()
await settle()
assert.deepEqual(picks, ['adb'])
console.log('Choose ADB waits for the phone to be disconnected and still works with no phone connected')
