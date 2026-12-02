import assert from 'node:assert/strict'
import path from 'node:path'
import { bootAppState } from './boot-sequence'

async function exercise(failRecovery: boolean, headless = false) {
  const order: string[] = []
  const store: Record<string, any> = {}
  const noop = () => {}
  const asyncNoop = async () => {}
  const configured: Record<string, any> = {
    store, path, HEADLESS_MODE: headless,
    fs: {}, app: { on: noop }, BrowserWindow: { getAllWindows: () => [] },
    vontraHomeDir: () => '/synthetic-no-filesystem-access', vontraPath: () => '/synthetic-no-filesystem-access',
    createEventSpineHost: async () => ({}),
    loadSettings: async () => ({ defaultCwd: '', remoteControl: {} }),
    loadPairingSessions: async () => null,
    loadConnectorEvents: async () => { order.push('loaded'); return [] },
    recoverConnectorDeliveries: async () => { order.push('recovered'); if (failRecovery) throw new Error('Synthetic recovery storage failure') },
    checkpoints: { restorePersisted: asyncNoop }, providerStatusRuntime: { setStatus: noop },
    mcpHost: { setConfigs: noop, connectEnabled: asyncNoop }, webhookServer: { syncFromEndpoints: asyncNoop },
    remoteServer: { syncFromSettings: async () => { order.push('remote') }, status: () => ({ listening: true, url: 'http://127.0.0.1:8765' }) },
    prepareHeadlessRemoteControl: () => { order.push('prepare'); return { remoteControl: {}, changed: false, resetPairingSessions: false, revealCredentials: false } },
    headlessBootstrapMessages: () => { order.push('messages'); return [] },
    createWindow: () => { order.push('window') }, startScheduler: () => { order.push('scheduler') },
    writeTensorFoldStudioStateJson: asyncNoop, purgeLegacyUserDataState: asyncNoop, cleanupMediaCache: asyncNoop,
  }
  const deps = new Proxy(configured, { get: (target, key: string) => key in target ? target[key] : key.startsWith('load') ? async () => [] : noop })
  if (failRecovery) await assert.rejects(() => bootAppState(deps as any), /recovery storage failure/)
  else await bootAppState(deps as any)
  return order
}

const success = await exercise(false)
assert.ok(success.indexOf('recovered') > success.indexOf('loaded'))
for (const consumer of ['window', 'remote', 'scheduler']) assert.ok(success.indexOf(consumer) > success.indexOf('recovered'), `${consumer} must not precede durable interrupted-send recovery`)
assert.deepEqual(await exercise(true), ['loaded', 'recovered'], 'Recovery storage failure must prevent window, remote and scheduler admission')
const headlessSuccess = await exercise(false, true)
assert.ok(headlessSuccess.indexOf('recovered') > headlessSuccess.indexOf('loaded'))
assert.ok(headlessSuccess.indexOf('prepare') > headlessSuccess.indexOf('recovered'), 'headless bootstrap starts only after durable recovery')
assert.ok(headlessSuccess.indexOf('remote') > headlessSuccess.indexOf('prepare'))
assert.ok(headlessSuccess.indexOf('messages') > headlessSuccess.indexOf('remote'))
assert.ok(headlessSuccess.indexOf('scheduler') > headlessSuccess.indexOf('recovered'))
assert.equal(headlessSuccess.includes('window'), false, 'headless boot selects remote bootstrap instead of creating a GUI window')
assert.deepEqual(await exercise(true, true), ['loaded', 'recovered'], 'Recovery storage failure must also prevent headless bootstrap')
