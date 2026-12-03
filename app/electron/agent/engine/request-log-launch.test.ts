// Run: node node_modules/jiti/lib/jiti-cli.mjs electron/agent/engine/request-log-launch.test.ts
//
// The Activity view follows the running launch's path, not the saved preference map a later save changes.
import assert from 'node:assert/strict'
import { createJiti } from 'jiti'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { registerRequestLogView } from '../../main/host/request-log-ipc'
import { EngineService } from './service'
import { makeHarness, processAlive, seedModel, waitFor } from './test-fixtures/harness'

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

// A pending regression must fail the run, not let Node exit 0 with no assertions reached.
async function withDeadline<T>(work: Promise<T>, ms: number, label: string): Promise<T> {
  let timer: NodeJS.Timeout | null = null
  try {
    return await Promise.race([
      work,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error(`${label} did not finish within ${ms} ms`)), ms)
      }),
    ])
  } finally {
    if (timer) clearTimeout(timer)
  }
}

async function main() {
  const inherited = process.env.TENSORFOLD_REQUEST_LOG
  delete process.env.TENSORFOLD_REQUEST_LOG
  const h = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: '262144', FAKE_PULL_DELAY_MS: '10' })
  const A = viewPath(path.join(h.root, 'request-log-a.jsonl'))
  const B = viewPath(path.join(h.root, 'request-log-b.jsonl'))
  const C = '/override/custom-path.jsonl'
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
    const paddedActivity = await readActivity()
    assert.equal(paddedActivity.path, B, 'Activity reads the padded launch as the same trimmed path')
    assert.equal(paddedActivity.entries[0]?.text, 'from B', 'Activity shows the padded launch file\'s record')
    await service.unload()

    // (2b) A whitespace-only saved value is no log for both the child and Activity, even with the parent env set.
    await service.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: ' ' })
    await service.load(REPO)
    await waitFor(() => service.supervisor.status().state === 'ready', 20_000, 'the whitespace-only launch')
    const whitespaceServe = (await h.records()).filter((row) => row.kind === 'serve').at(-1)
    assert.equal(whitespaceServe.requestLog, null, 'the child was not given a whitespace path')
    assert.equal(service.requestLogPath(), null, 'a whitespace-only launch reports no path')
    assert.equal(service.supervisor.launchedRequestLogPath, null, 'the launch captured no path')
    const whitespaceActivity = await readActivity()
    assert.equal(whitespaceActivity.path, null, 'Activity reports no log for the whitespace-only launch')
    assert.equal(whitespaceActivity.read, false, 'Activity does not read the parent file for a whitespace-only launch')
    assert.deepEqual(whitespaceActivity.entries, [], 'Activity shows no records for a whitespace-only launch')
    await service.unload()

    // (3a) /tokenize sends partial bytes and destroys the socket: the load rejects promptly,
    // the /tokenize route was hit, and no endpoint or stale path survives.
    const hp = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: '262144', FAKE_PULL_DELAY_MS: '10', FAKE_MODELS_NO_CONTEXT: '1', FAKE_TOKENIZE_PARTIAL: '1' })
    const partial = new EngineService({
      binaryPath: '/fake/tensorfold-native', binary: hp.binary, appHome: path.join(hp.root, 'partial'),
      childEnv: hp.env, totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {},
    })
    try {
      await seedModel(hp.hub, REPO)
      await partial.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: A })
      const startedAt = Date.now()
      const partialLoad = assert.rejects(() => partial.load(REPO), /context check|exited|cancelled/i, 'a partial /tokenize rejects the load')
      partialLoad.catch(() => {}) // the deadline owns the failure if the load never settles
      await withDeadline(partialLoad, 1900, 'the partial /tokenize load')
      assert.ok(Date.now() - startedAt < 1900, 'the partial response settles well before the 2s request timeout')
      assert.ok((await hp.records()).some((row) => row.kind === 'tokenize'), 'the /tokenize route was hit')
      assert.notEqual(partial.supervisor.status().state, 'ready', 'a child that died at /tokenize never reaches ready')
      assert.equal(partial.supervisor.status().port, null, 'the dead endpoint is not retained')
      assert.equal(partial.supervisor.launchedRequestLogPath, null, 'the dead launch leaves no stale path behind')
      assert.equal(partial.requestLogPath(), A, 'with the supervisor stopped the saved preference governs again')
    } finally {
      partial.shutdown()
      await hp.cleanup()
    }

    // (3b) /tokenize stalls past the request timeout: the load rejects and the child is taken down,
    // so its /v1/models port answers nothing any more.
    const hst = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: '262144', FAKE_PULL_DELAY_MS: '10', FAKE_MODELS_NO_CONTEXT: '1', FAKE_TOKENIZE_STALL: '1', FAKE_SERVE_IGNORE_TERM: '1' })
    const stalled2 = new EngineService({
      binaryPath: '/fake/tensorfold-native', binary: hst.binary, appHome: path.join(hst.root, 'stalled'),
      childEnv: hst.env, totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {},
    })
    try {
      await seedModel(hst.hub, REPO)
      await stalled2.setEnvOverrides({ TENSORFOLD_REQUEST_LOG: A })
      await assert.rejects(() => stalled2.load(REPO), /context check|exited|cancelled/i, 'a stalled /tokenize rejects the load')
      assert.ok((await hst.records()).some((row) => row.kind === 'tokenize'), 'the stalled /tokenize route was hit')
      assert.equal(stalled2.supervisor.status().port, null, 'the stalled endpoint is not retained')
      assert.equal(stalled2.supervisor.launchedRequestLogPath, null, 'the stalled launch leaves no stale path behind')
      // The failed probe must take the spawned child down with it: no orphan keeps running.
      const stallServe = (await hst.records()).filter((row) => row.kind === 'serve').at(-1)
      // The stalled child ignores SIGTERM, so this proves the bounded SIGKILL escalation fires.
      await waitFor(() => !processAlive(stallServe.pid), 15_000, 'the stalled child to be taken down')
    } finally {
      stalled2.shutdown()
      await hst.cleanup()
    }

    // The production registration must use the launch-aware path, not the saved preference map.
    const here = path.dirname(fileURLToPath(import.meta.url))
    const deviceServices = await fs.readFile(path.join(here, '../../main/composition/device-services.ts'), 'utf8')
    assert.ok(deviceServices.includes('.requestLogPath()'), 'the Activity default path reads the running launch')
    assert.ok(!deviceServices.includes('envOverrides().TENSORFOLD_REQUEST_LOG'), 'the Activity default path never reads the saved map')
    assert.ok(deviceServices.includes('engineService()?.requestLogPath() })'), 'an absent service answers undefined so the parent environment still governs')
    // (4) The panel needs a minimal window for its ipc import; drive its real handlers below.
    ;(globalThis as { window?: unknown }).window ??= {
      dispatchEvent() {},
      addEventListener() {},
      removeEventListener() {},
      location: { href: 'https://host.example/' },
      // A stub bridge so ipc.ts stops before the browser-demo bootstrap when the panel imports it.
      tensorfoldStudio: { requestLogViewRead: async () => ({ path: null, read: false, reason: null, truncated: false, entries: [] }) },
    }
    ;(globalThis as { localStorage?: unknown }).localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} }
    // Initial default A -> an untouched Refresh follows the new server default B -> typed override C
    // is what Refresh resends -> cleared to blank omits the override and follows the server again.
    let serverDefault = A
    const longError = 'x'.repeat(200)
    const calls: Array<{ path?: string }> = []
    ;(globalThis as { window?: { tensorfoldStudio?: unknown } }).window!.tensorfoldStudio = {
      requestLogViewRead: async (input?: { path?: string }) => {
        calls.push(input ?? {})
        const path = input?.path ?? serverDefault
        return { path, read: true, reason: null, truncated: false, entries: [{ id: 'chatcmpl-1', status: 200, error: longError }] }
      },
    }
    // An absolute alias keeps the stub resolvable from every importing directory (jiti resolves
    // relative aliases against each importer).
    const stubPath = path.join(path.dirname(fileURLToPath(import.meta.url)), 'test-fixtures', 'panel-react-stub.mjs')
    const jiti = createJiti(__filename, {
      jsx: { runtime: 'automatic' },
      moduleCache: false,
      tryNative: false,
      // Aliasing zustand as well keeps the store read inside the same stubbed hook graph.
      alias: {
        'react/jsx-runtime': path.join(path.dirname(fileURLToPath(import.meta.url)), '../../../node_modules/react/jsx-runtime.js'),
        react: stubPath,
        zustand: stubPath,
      },
    })
    const stub = await jiti.import<{ startRender(): void; resetPanel(): void }>('./test-fixtures/panel-react-stub.mjs')
    const { RequestLogPanel } = await jiti.import<typeof import('../../../src/components/settings/RequestLogPanel')>('../../../src/components/settings/RequestLogPanel.tsx')
    type Elm = { props?: { value?: string; onChange?: (e: { target: { value: string } }) => void; onClick?: () => void } }
    const walk = (node: unknown, name: string, out: { el: Elm | null }): void => {
      const items = Array.isArray(node) ? node : [node]
      for (const item of items) {
        if (!item || typeof item !== 'object') continue
        const el = item as { type?: { name?: string } | string; props?: { children?: unknown } }
        const type = el.type
        if (type && typeof type !== 'string' && type.name === name) { out.el = el as Elm; return }
        walk(el.props?.children, name, out)
        if (out.el) return
      }
    }
    const errorWrapped = (node: unknown): boolean => {
      const items = Array.isArray(node) ? node : [node]
      for (const item of items) {
        if (!item || typeof item !== 'object') continue
        const el = item as { props?: { className?: string; children?: unknown } }
        if (el.props?.children === longError && typeof el.props.className === 'string' && el.props.className.split(/\s+/).includes('break-words')) return true
        if (errorWrapped(el.props?.children)) return true
      }
      return false
    }
    const render = () => { stub.startRender(); return (RequestLogPanel as unknown as () => unknown)() }
    const control = (name: string) => {
      const found = { el: null as Elm | null }
      walk(render(), name, found)
      assert.ok(found.el, `${name} rendered`)
      return found.el!.props!
    }
    stub.resetPanel(); calls.length = 0
    render() // the mount effect fires during the first render
    await waitFor(() => calls.length >= 1, 2_000, 'the first read')
    assert.equal(calls[0].path, undefined, 'the first read uses the server default')
    assert.equal(control('Input').value, A, 'the field starts on the server default A')
    serverDefault = B
    control('Button')!.onClick!()
    await waitFor(() => calls.length >= 2, 2_000, 'the untouched Refresh read')
    assert.deepEqual(calls[1], {}, 'an untouched Refresh sends no path, so the launch-aware default answers')
    assert.equal(control('Input').value, B, 'the untouched field follows the new server default B')
    control('Input')!.onChange!({ target: { value: C } })
    control('Button')!.onClick!()
    await waitFor(() => calls.length >= 3, 2_000, 'the override read')
    assert.equal(calls[2].path, C, 'Refresh resends the typed override C')
    assert.equal(control('Input').value, C, 'the typed value is not overwritten by the server default')
    control('Input')!.onChange!({ target: { value: '' } })
    control('Button')!.onClick!()
    await waitFor(() => calls.length >= 4, 2_000, 'the cleared read')
    assert.deepEqual(calls[3], {}, 'clearing the input drops the override from the request')
    assert.equal(control('Input').value, B, 'the cleared field follows the new server default B')
    assert.equal(errorWrapped(render()), true, 'the long reply error gets the break-words treatment')

    console.log('request-log launch-time tests passed')
  } finally {
    if (inherited === undefined) delete process.env.TENSORFOLD_REQUEST_LOG
    else process.env.TENSORFOLD_REQUEST_LOG = inherited
    service.shutdown()
    await h.cleanup()
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1 })
