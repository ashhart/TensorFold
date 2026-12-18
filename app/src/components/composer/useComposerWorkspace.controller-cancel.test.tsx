import assert from 'node:assert/strict'
import { harness, load, settle } from '../reading/reading-test-harness'

Object.defineProperty(globalThis, 'window', { configurable: true, value: { addEventListener() {}, removeEventListener() {} } })
const deferred = <T,>() => { let resolve!: (value: T) => void, reject!: (error: Error) => void; const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no }); return { promise, resolve, reject } }
const snapshot = (title: string) => ({ capturedAt: 1, appName: 'Fixture App', windowTitle: title, source: 'accessibility', text: 'Synthetic window text', textCharCount: 21, truncated: false })

function mount() {
  const hooks = harness()
  const calls = { enable: [] as ReturnType<typeof deferred<any>>[], capture: [] as ReturnType<typeof deferred<any>>[], status: { canCapture: false } }
  const api = {
    getControllerStatus: async () => calls.status,
    enableController: () => { const next = deferred<any>(); calls.enable.push(next); return next.promise },
    captureController: () => { const next = deferred<any>(); calls.capture.push(next); return next.promise },
  }
  const { useComposerWorkspace } = load('src/components/composer/useComposerWorkspace.ts', {
    react: hooks.hooks, '../../lib/ipc': { api }, '../../lib/store': { useStore: Object.assign(() => null, { getState: () => ({}) }) },
    '../../lib/store/slices/uiSlice': { isPickerGuidance: () => false, PICKER_GUIDANCE_MESSAGE: '' }, '../../lib/browser-preview': { COMPOSER_INSERT_EVENT: 'fixture-insert' },
    '../../lib/terminal-context': { buildTerminalReference: () => '' }, '../../lib/textarea-editing': { insertTextareaText: () => '' },
    '../../lib/capabilities': { BUILTIN_CAPABILITIES: [], capabilityInstruction: () => '', capabilityToken: () => '' },
    '../../lib/voice': { dictationSupported: () => false, startDictation: () => () => {} }, './useComposerState': {},
  })
  const ui: any = { controllerModal: false, controllerPreview: null, controllerBusy: false, controllerError: '' }
  const setter = (key: string) => (next: any) => { ui[key] = typeof next === 'function' ? next(ui[key]) : next }
  const fixed: any = {
    settings: { defaultCwd: '' }, projects: [], text: '', taRef: { current: null },
    setControllerModal: setter('controllerModal'), setControllerPreview: setter('controllerPreview'), setControllerBusy: setter('controllerBusy'), setControllerError: setter('controllerError'),
  }
  const state = new Proxy({}, { get: (_target, key: string) => key in ui ? ui[key] : key in fixed ? fixed[key] : () => {} })
  let workspace: any
  const render = () => { workspace = hooks.render(() => useComposerWorkspace(state)); hooks.flush(); return workspace }
  render()
  // ComposerView closes the prompt this way for both the close button and Cancel.
  const cancel = () => { ui.controllerPreview = null; ui.controllerModal = false; render() }
  const open = async () => { await render().onController(); await settle(); render() }
  return { calls, ui, render, cancel, open }
}

const early = mount()
await early.open()
assert.equal(early.ui.controllerModal, true, 'Controller asks for permission first')
const enabling = early.render().enableControllerAndCapture()
early.render()
early.cancel()
early.calls.enable[0].resolve({ canCapture: true, message: '' })
await settle(); early.render()
assert.equal(early.calls.capture.length, 0, 'Cancel during Enable does not capture the foreground window')
await enabling; await settle(); early.render()
assert.equal(early.ui.controllerModal, false, 'Cancel during Enable keeps the prompt closed')

const late = mount()
await late.open()
const capturing = late.render().enableControllerAndCapture()
late.calls.enable[0].resolve({ canCapture: true, message: '' })
await settle(); late.render()
assert.equal(late.calls.capture.length, 1)
late.cancel()
late.calls.capture[0].resolve(snapshot('Private window'))
await capturing; await settle(); late.render()
assert.equal(late.ui.controllerModal, false, 'A capture finishing after Cancel does not reopen the prompt')
assert.equal(late.ui.controllerPreview, null, 'A capture finishing after Cancel is discarded')

const failed = mount()
await failed.open()
const failing = failed.render().enableControllerAndCapture()
failed.calls.enable[0].resolve({ canCapture: true, message: '' })
await settle(); failed.render()
failed.cancel()
failed.calls.capture[0].reject(new Error('Synthetic capture failure'))
await failing; await settle(); failed.render()
assert.equal(failed.ui.controllerModal, false, 'A capture error after Cancel does not reopen the prompt')

const kept = mount()
await kept.open()
const keeping = kept.render().enableControllerAndCapture()
kept.calls.enable[0].resolve({ canCapture: true, message: '' })
await settle(); kept.render()
kept.calls.capture[0].resolve(snapshot('Wanted window'))
await keeping; await settle(); kept.render()
assert.equal(kept.ui.controllerModal, true, 'An undisturbed Enable shows the capture')
assert.equal(kept.ui.controllerPreview.windowTitle, 'Wanted window')

const reopened = mount()
await reopened.open()
const stale = reopened.render().enableControllerAndCapture()
reopened.cancel()
await reopened.open()
const fresh = reopened.render().enableControllerAndCapture()
reopened.calls.enable[1].resolve({ canCapture: true, message: '' })
reopened.calls.enable[0].resolve({ canCapture: true, message: '' })
await settle(); reopened.render()
assert.equal(reopened.calls.capture.length, 1, 'Only the Enable from the open prompt captures')
reopened.calls.capture[0].resolve(snapshot('Reopened window'))
await Promise.all([stale, fresh]); await settle(); reopened.render()
assert.equal(reopened.ui.controllerPreview.windowTitle, 'Reopened window')

const direct = mount()
direct.calls.status.canCapture = true
const quick = direct.render().onController()
await settle(); direct.render()
direct.calls.capture[0].resolve(snapshot('Direct window'))
await quick; await settle(); direct.render()
assert.equal(direct.ui.controllerModal, true, 'An enabled Controller still opens its capture for review')
assert.equal(direct.ui.controllerPreview.windowTitle, 'Direct window')
console.log('Closing the Controller prompt cancels its pending enable and capture')
