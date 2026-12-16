import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'

const code = ts.transpileModule(readFileSync(new URL('./browser-automation.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const windows: FakeWindow[] = []
let nextId = 1
class FakeWindow {
  destroyed = false
  url = ''
  webContents = {
    id: nextId++, on() {}, setWindowOpenHandler() {}, getURL: () => this.url, getTitle: () => '',
    loadURL: async (url: string) => { this.url = url }, executeJavaScript: async () => '',
  }
  constructor() { windows.push(this) }
  on() {}
  close() { this.destroyed = true }
  isDestroyed() { return this.destroyed }
}
const ses = { setPermissionRequestHandler() {}, setPermissionCheckHandler() {}, webRequest: { onBeforeRequest() {}, onCompleted() {}, onErrorOccurred() {} } }
const modules: Record<string, unknown> = {
  electron: { BrowserWindow: FakeWindow, session: { fromPartition: () => ses } },
  '../../agent/browser-automation': { assertBrowserAutomationDestination: async () => {}, assertBrowserAutomationRequestDestination: async () => {} },
  '../../agent/security': { isLoopbackHost: () => false }, '../../store': { safeSegment: (value: string) => value, vontraPath: (value: string) => `/synthetic-root/${value}` },
}
const loaded = { exports: {} as any }
new Function('require', 'module', 'exports', code)((id: string) => modules[id] ?? (id.startsWith('node:') ? createRequire(import.meta.url)(id) : {}), loaded, loaded.exports)
const run = loaded.exports.runBrowserAutomation

const opened = await run({ action: 'tab_new', sessionId: 'fresh', url: 'https://one.example.invalid/' })
assert.equal(opened.ok, true)
assert.equal(windows.length, 1, 'the first tab_new of an empty session opens one window, not a blank one beside it')
assert.equal(opened.url, 'https://one.example.invalid/')
const second = await run({ action: 'tab_new', sessionId: 'fresh', tabId: 'tab-missing', url: 'https://two.example.invalid/' })
assert.equal(windows.length, 2, 'an unknown tabId on tab_new opens no extra window')
assert.notEqual(second.tabId, opened.tabId)
await assert.rejects(() => run({ action: 'tab_close', sessionId: 'fresh', tabId: 'tab-missing' }), /tab not found: tab-missing/, 'closing an unknown tab is refused')
assert.equal(windows.length, 2, 'closing an unknown tab opens no window')
assert.equal(windows.filter((window) => window.destroyed).length, 0)
const closed = await run({ action: 'tab_close', sessionId: 'fresh', tabId: second.tabId })
assert.equal(closed.tabId, second.tabId)
assert.equal(windows[1]!.destroyed, true)
const navigated = await run({ action: 'navigate', sessionId: 'fresh', url: 'https://three.example.invalid/' })
assert.equal(navigated.tabId, opened.tabId, 'navigate still reuses the active tab')
loaded.exports.closeBrowserAutomationSessions()
console.log('PASS browser automation: tab_new opens exactly one window and an unknown tab_close is refused')
