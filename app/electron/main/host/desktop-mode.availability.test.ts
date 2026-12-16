import assert from 'node:assert/strict'
import { createDesktopModeRuntime, type DesktopModeDeps } from './desktop-mode'
import type { EngineStatus, Settings } from '../../agent/types'

const flush = () => new Promise<void>((resolve) => setImmediate(resolve))
const window = { isDestroyed: () => false, isMinimized: () => false, restore() {}, show() {}, hide() {}, focus() {}, on() {}, webContents: { isLoadingMainFrame: () => false, on() {} } }
const tray = { menu: [] as any[], builds: 0, isDestroyed: () => false, destroy() {}, setToolTip() {}, on() {}, setContextMenu(menu: any[]) { this.menu = menu; this.builds++ } }
let engine: EngineStatus = { available: true, state: 'stopped', model: null } as EngineStatus
const settings = { desktopMode: 'minimal', desktopOnboardingComplete: true, activeProviderId: 'tensorfold', activeModel: 'example/small-model' } as Settings
const deps: DesktopModeDeps = {
  headless: false, getSettings: () => settings, getWindow: () => window as any, createWindow() {}, createTray: () => tray as any,
  buildMenu: (items) => items as any, showDock() {}, hideDock() {}, changeMode: async () => {}, engineStatus: async () => engine,
  startModel: async () => {}, stopModel: async () => {}, activeLocalRuns: () => 0, learningBusy: () => false, navigate() {}, quit() {}, reportError() {},
}
const startItem = () => {
  const item = tray.menu.find((entry) => entry.label === 'Start selected model')
  assert.ok(item, 'start action is listed')
  return item
}

const runtime = createDesktopModeRuntime(deps)
runtime.attachWindow(window as any)
runtime.applySettings({ startup: true })
await flush()
assert.equal(startItem().enabled, true, 'an available stopped engine can start the selected model')

// Same state label, model and selection: only the engine's availability changes between polls.
engine = { available: false, state: 'stopped', model: null } as EngineStatus
await runtime.refreshStatus()
assert.equal(startItem().enabled, false, 'a missing engine disables the start action')

engine = { available: true, state: 'stopped', model: null } as EngineStatus
await runtime.refreshStatus()
assert.equal(startItem().enabled, true, 'an installed engine enables the start action again')

// An unchanged status still reuses the built menu.
const builds = tray.builds
await runtime.refreshStatus()
assert.equal(tray.builds, builds)
runtime.dispose()

console.log('PASS Minimal tray: engine availability changes rebuild the start action; unchanged status reuses the menu')
