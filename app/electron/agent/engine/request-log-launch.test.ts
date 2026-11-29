// Run: node node_modules/jiti/lib/jiti-cli.mjs electron/agent/engine/request-log-launch.test.ts
//
// The Activity view follows the running launch's path, not the saved preference map a later save changes.
import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { registerRequestLogView } from '../../main/host/request-log-ipc'
import { EngineService } from './service'
import { makeHarness, seedModel, waitFor } from './test-fixtures/harness'

const GIB = 1024 ** 3
const REPO = 'Org/RequestLog'

// The Activity channel accepts only POSIX paths; make the temp file POSIX-shaped on every host.
function viewPath(file: string): string {
  const root = path.parse(file).root
  return `/${file.slice(root.length).split(path.sep).join('/')}`
}

function logBody(text: string): string {
  const id = `chatcmpl-${text.replace(/\W/g, '')}`
  return [
    JSON.stringify({ type: 'request', id, body: { model: REPO, messages: [] } }),
    JSON.stringify({ type: 'reply', id, status: 200, text }),
  ].join('\n')
}

async function main() {
  const inherited = process.env.TENSORFOLD_REQUEST_LOG
  delete process.env.TENSORFOLD_REQUEST_LOG
  const h = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: '262144', FAKE_PULL_DELAY_MS: '10' })
  const A = viewPath(path.join(h.root, 'request-log-a.jsonl'))
  const B = viewPath(path.join(h.root, 'request-log-b.jsonl'))
  await fs.writeFile(path.resolve(A), logBody('from A'))
  await fs.writeFile(path.resolve(B), logBody('from B'))
  const service = new EngineService({
    binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome: path.join(h.root, 'launch'),
    childEnv: h.env, totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {},
  })
  // Run the real Activity channel without Electron: same handler, same default-path callback.
  const handlers = new Map<string, (...args: any[]) => any>()
  registerRequestLogView({
    defaultPath: () => service.requestLogPath(),
    handle: ((channel: string, handler: (...args: any[]) => any) => handlers.set(channel, handler)) as any,
    requireSecurityRole: (() => {}) as any,
  })
  const readActivity = async () => {
    const handler = handlers.get('requestLog:read')
    assert.ok(handler, 'the Activity channel was registered')
    return handler({}, {})
  }
  try {
    await seedModel(h.hub, REPO)
    await service.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: A })
    await service.load(REPO)
    await waitFor(() => service.supervisor.status().state === 'ready', 20_000, 'the fake engine to serve')
    assert.equal(service.requestLogPath(), A, 'a loaded engine answers with its launch-time path')
    const first = await readActivity()
    assert.equal(first.path, A, 'Activity reads the launch-time file')
    assert.equal(first.entries[0]?.text, 'from A', 'Activity shows the running launch\'s records')

    // The saved map moves at once; the running server and the view do not.
    await service.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: B })
    assert.equal(service.envOverrides().TENSORFOLD_REQUEST_LOG, B, 'the saved preference holds the new path')
    assert.equal(service.requestLogPath(), A, 'the running launch keeps the path it was given')
    const kept = await readActivity()
    assert.equal(kept.path, A, 'Activity keeps reading the running launch\'s file')
    assert.equal(kept.entries[0]?.text, 'from A', 'Activity does not switch to the newly saved file')

    // Clearing the override while loaded keeps the running launch's path, not nothing.
    await service.setEnvOverrides({})
    assert.deepEqual(service.envOverrides(), {}, 'the saved map is empty after clearing')
    assert.equal(service.requestLogPath(), A, 'a cleared override still leaves the running launch readable')
    assert.equal((await readActivity()).path, A, 'Activity still reads the running launch after a clear')

    // The next launch applies the saved map: the new path shows up, and no path shows when empty.
    await service.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: B })
    await service.unload()
    assert.equal(service.supervisor.status().state, 'stopped', 'the model unloaded')
    assert.equal(service.requestLogPath(), B, 'a stopped engine follows the saved preference')
    assert.equal((await readActivity()).path, B, 'Activity follows the saved preference once stopped')
    await service.load(REPO)
    await waitFor(() => service.supervisor.status().state === 'ready', 20_000, 'the second launch')
    assert.equal(service.requestLogPath(), B, 'the next launch takes the newly saved path')
    const next = await readActivity()
    assert.equal(next.path, B, 'Activity reads the newly saved file after the next launch')
    assert.equal(next.entries[0]?.text, 'from B', 'Activity shows the next launch\'s records')

    // The child itself saw the same values at each launch, so the view and the file agree.
    const serves = (await h.records()).filter((row) => row.kind === 'serve')
    assert.equal(serves.length, 2, 'both launches are recorded')
    assert.equal(serves[0].requestLog, A, 'the first child was given the old path')
    assert.equal(serves[1].requestLog, B, 'the second child was given the newly saved path')

    // No override at all: the view reports no path rather than a stale one.
    await service.unload()
    await service.setEnvOverrides({})
    assert.equal(service.requestLogPath(), null, 'without an override or a running launch there is no path')
    await service.load(REPO)
    await waitFor(() => service.supervisor.status().state === 'ready', 20_000, 'the third launch')
    assert.equal(service.requestLogPath(), null, 'a launch without the override leaves the view without a path')
    const none = await readActivity()
    assert.equal(none.path, null, 'Activity reports no file when the launch had no override')
    assert.equal(none.read, false, 'Activity does not read a stale file')
    await service.unload()

    // Stopped with an empty saved map, the app's own environment governs; whitespace counts as unset.
    const P = viewPath(path.join(h.root, 'request-log-parent.jsonl'))
    await fs.writeFile(path.resolve(P), logBody('from the parent environment'))
    process.env.TENSORFOLD_REQUEST_LOG = P
    assert.equal(service.requestLogPath(), P, 'a stopped engine with an empty saved map follows the parent environment')
    assert.equal((await readActivity()).path, P, 'Activity follows the parent environment once stopped')
    await service.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: ' ' })
    assert.equal(service.requestLogPath(), P, 'a whitespace-only saved value counts as unset')

    // (a) A running launch without the override ignores the parent environment entirely.
    await service.setEnvOverrides({})
    await service.load(REPO)
    await waitFor(() => service.supervisor.status().state === 'ready', 20_000, 'the launch with no override')
    const noLog = await readActivity()
    assert.equal(noLog.path, null, 'the running launch answers no log over the parent environment')
    assert.equal(noLog.read, false, 'the parent-env file stays unread while the launch has no log')
    await service.unload()
    assert.equal((await readActivity()).path, P, 'stopping again returns to the parent environment')

    // (b) A crashed child leaves no stale launch path behind in the next boot's pre-spawn window.
    const hc = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: '262144', FAKE_PULL_DELAY_MS: '10', FAKE_SERVE_EXIT_AFTER_MS: '300' })
    const crashed = new EngineService({
      binaryPath: '/fake/tensorfold-native', binary: hc.binary, appHome: path.join(hc.root, 'crash'),
      childEnv: hc.env, totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {},
    })
    const crashHandlers = new Map<string, (...args: any[]) => any>()
    registerRequestLogView({
      defaultPath: () => crashed.requestLogPath(),
      handle: ((channel: string, handler: (...args: any[]) => any) => { crashHandlers.set(channel, handler) }) as any,
      requireSecurityRole: (() => {}) as any,
    })
    const readCrash = async () => {
      const handler = crashHandlers.get('requestLog:read')
      assert.ok(handler, 'the crashed launch registered its Activity channel')
      return handler({}, {})
    }
    try {
      await seedModel(hc.hub, REPO)
      await crashed.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: A })
      await crashed.load(REPO)
      await waitFor(() => crashed.supervisor.status().state === 'ready', 20_000, 'the crash-prone launch')
      assert.equal((await readCrash()).path, A, 'the crash-prone launch reads its own file')
      await waitFor(() => crashed.supervisor.status().state === 'failed', 10_000, 'the crash-prone child to exit')
      await crashed.setEnvOverrides({})
      const relaunch = crashed.load(REPO)
      await waitFor(() => crashed.supervisor.status().state === 'starting', 10_000, 'the pre-spawn window')
      assert.equal((await readCrash()).path, null, 'the pre-spawn window carries no stale launch path')
      await relaunch
      assert.equal((await readCrash()).read, false, 'the relaunched child has no log either, as its saved map is empty')
      await crashed.unload()
    } finally {
      crashed.shutdown()
      await hc.cleanup()
    }

    // (1) A missing resolver or an 'no engine service yet' answer falls back to the parent env,
    // while a running launch's definitive null does not.
    const bare = new Map<string, (...args: any[]) => any>()
    registerRequestLogView({
      handle: ((channel: string, handler: (...args: any[]) => any) => { bare.set(channel, handler) }) as any,
      requireSecurityRole: (() => {}) as any,
    })
    const noService = new Map<string, (...args: any[]) => any>()
    registerRequestLogView({
      defaultPath: () => undefined,
      handle: ((channel: string, handler: (...args: any[]) => any) => { noService.set(channel, handler) }) as any,
      requireSecurityRole: (() => {}) as any,
    })
    assert.equal((await bare.get('requestLog:read')!({}, {})).path, P, 'no resolver at all: the parent environment names the file')
    assert.equal((await noService.get('requestLog:read')!({}, {})).path, P, 'an undefined answer (no engine service yet) keeps the parent environment')

    // (2) The child is spawned with the very value the view reads, even when the saved value was padded.
    await service.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: ` ${B} ` })
    await service.load(REPO)
    await waitFor(() => service.supervisor.status().state === 'ready', 20_000, 'the padded launch')
    assert.equal(service.requestLogPath(), B, 'the padded value reads as its trimmed path')
    const paddedServe = (await h.records()).filter((row) => row.kind === 'serve').at(-1)
    assert.equal(paddedServe.requestLog, B, 'the child was spawned with the same trimmed path the view reads')
    await service.unload()

    // (3) A child that dies during the context probe never leaves the supervisor 'ready' without one.
    const hd = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: '262144', FAKE_PULL_DELAY_MS: '10', FAKE_SERVE_EXIT_AFTER_MS: '1', FAKE_MODELS_NO_CONTEXT: '1' })
    const dying = new EngineService({
      binaryPath: '/fake/tensorfold-native', binary: hd.binary, appHome: path.join(hd.root, 'dying'),
      childEnv: hd.env, totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {},
    })
    try {
      await seedModel(hd.hub, REPO)
      await dying.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: A })
      // The dying child makes its own load refuse; that is the point of the guard below.
      await assert.rejects(() => dying.load(REPO), /exited|cancelled/i)
      await new Promise((resolve) => setTimeout(resolve, 80))
      const after = dying.supervisor.status()
      // The ready transition never fires for an exited child: the probe guard refuses it.
      assert.notEqual(after.state, 'ready', 'a child that died during the probe never leaves the supervisor ready')
      assert.equal(dying.supervisor.live(), null, 'no endpoint is offered for an exited child')
      assert.equal(dying.requestLogPath(), A, 'the saved preference governs once the supervisor no longer runs')
    } finally {
      dying.shutdown()
      await hd.cleanup()
    }

    // (1)+(2) A child that dies at the /tokenize step rejects the load and leaves no endpoint behind.
    const ht = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: '262144', FAKE_PULL_DELAY_MS: '10', FAKE_SERVE_EXIT_AFTER_MS: '1', FAKE_MODELS_NO_CONTEXT: '1' })
    const probing = new EngineService({
      binaryPath: '/fake/tensorfold-native', binary: ht.binary, appHome: path.join(ht.root, 'probe'),
      childEnv: ht.env, totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {},
    })
    try {
      await seedModel(ht.hub, REPO)
      await probing.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: A })
      await assert.rejects(() => probing.load(REPO), /exited|cancelled|context check/i, 'a dead child at /tokenize rejects the load')
      const probed = probing.supervisor.status()
      assert.notEqual(probed.state, 'ready', 'a child that died at /tokenize never reaches ready')
      assert.equal(probed.port, null, 'the dead endpoint is not retained')
      assert.equal(probed.model, null, 'no model is claimed for a dead child')
      assert.equal(probed.contextTokens, null, 'no context window is invented for a dead child')
      assert.equal(probing.supervisor.launchedRequestLogPath, null, 'the dead launch leaves no stale path behind')
      assert.equal(probing.requestLogPath(), A, 'with the supervisor stopped the saved preference governs again')
    } finally {
      probing.shutdown()
      await ht.cleanup()
    }

    // The production registration must use the launch-aware path, not the saved preference map.
    const here = path.dirname(fileURLToPath(import.meta.url))
    const mainApp = await fs.readFile(path.join(here, '../../main-app.ts'), 'utf8')
    assert.ok(mainApp.includes('.requestLogPath()'), 'the Activity default path reads the running launch')
    assert.ok(!mainApp.includes('envOverrides().TENSORFOLD_REQUEST_LOG'), 'the Activity default path never reads the saved map')
    assert.ok(mainApp.includes('engineService()?.requestLogPath() })'), 'an absent service answers undefined so the parent environment still governs')
    // (4) The panel's Refresh resends only a path the human typed, never the auto-filled default.
    const panel = await fs.readFile(path.join(here, '../../../src/components/settings/RequestLogPanel.tsx'), 'utf8')
    assert.ok(panel.includes('const edited = useRef(false)'), 'the panel tracks whether the human typed a path')
    assert.ok(panel.includes('edited.current = next.trim().length > 0; setPath(next)') || panel.includes('edited.current = next.trim().length > 0'), 'typing marks the path as a custom override')
    assert.ok(panel.includes('load(edited.current ? path.trim() || undefined : undefined)'), 'Refresh resends a typed path and otherwise takes the server default')
    assert.ok(panel.includes("edited.current ? current : next.path ?? ''"), 'the auto-filled display follows the server answer until the human types')
    assert.ok(panel.includes('edited.current = next.trim().length > 0'), 'clearing the input back to blank returns the field to the server default')

    console.log('request-log launch-time tests passed')
  } finally {
    if (inherited === undefined) delete process.env.TENSORFOLD_REQUEST_LOG
    else process.env.TENSORFOLD_REQUEST_LOG = inherited
    service.shutdown()
    await h.cleanup()
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1 })
