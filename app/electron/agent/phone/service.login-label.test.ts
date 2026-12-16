import assert from 'node:assert/strict'
import { PhoneService } from './service'
import type { PhoneBackend, PhoneRawObservation } from './service'
import type { PhoneAction, PhoneDevice, PhoneNode } from '../types'

const device: PhoneDevice = { id: 'android:synthetic-login-phone', name: 'Synthetic phone', platform: 'android', transport: 'emulator', state: 'ready', detail: null }
const button: Omit<PhoneNode, 'id'> = { text: 'Browse', description: '', role: 'android.widget.Button', bounds: { x: 10, y: 10, width: 30, height: 30 }, editable: false, secure: false, enabled: true, focused: false, interactive: true }

async function tapCount(text: string, description = ''): Promise<{ refused: boolean; taps: number }> {
  const raw: PhoneRawObservation = { width: 100, height: 100, image: null, nodes: [{ ...button, text, description }], app: 'dev.example.phone', warnings: [] }
  const actions: PhoneAction[] = []
  const backend: PhoneBackend = { observe: async () => structuredClone(raw), act: async (action) => { actions.push(action) }, disconnect: async () => {} }
  const service = new PhoneService({ discover: async () => ({ adb: { available: true, path: null, version: 'synthetic' }, devices: [device], mirroring: { available: false, detail: null } }), connect: async () => backend, connectDeveloper: async () => ({ device, backend }), authorizeThread: () => {}, cancelThread: () => {}, emit: () => {} })
  try {
    await service.refresh(); await service.connect({ deviceId: device.id }); service.grant('synthetic-chat'); await service.observe('synthetic-chat')
    const snapshot = service.snapshot()
    assert.ok(snapshot.session && snapshot.observation)
    const tap = { action: 'tap' as const, x: 20, y: 20, sessionId: snapshot.session.id, observationId: snapshot.observation.id }
    const refused = await service.action(tap, 'synthetic-chat').then(() => false, (error: Error) => /complete the final step manually/.test(error.message))
    return { refused, taps: actions.length }
  } finally { await service.shutdown() }
}

// One-word and hyphenated sign-in buttons are authentication steps, like "Sign in" and "Log in".
for (const [text, description] of [['Login', ''], ['LOGIN', ''], ['Sign-in', ''], ['Signin', ''], ['Log-in', ''], ['Continue', 'Login button']]) {
  assert.deepEqual(await tapCount(text, description), { refused: true, taps: 0 }, text)
}
assert.deepEqual(await tapCount('Sign in'), { refused: true, taps: 0 })
assert.deepEqual(await tapCount('Browse'), { refused: false, taps: 1 })
assert.deepEqual(await tapCount('Logbook'), { refused: false, taps: 1 })
console.log('phone: one-word and hyphenated sign-in controls need a manual tap')
