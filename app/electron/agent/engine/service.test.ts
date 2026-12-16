import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import type { EngineEvent } from '../types'
import { parseModelsOutput, runEngineCli } from './cli'
import { HF_ORIGIN } from './hub'
import { EngineService, engineChildEnv } from './service'
import { recordEnginePerformance, setEnginePerformanceRecorder } from './provider'
import { makeHarness, processAlive, seedModel, waitFor } from './test-fixtures/harness'
import { ModelRevisions } from './model-revisions'
import { repoCachedBytes } from './paths'

const GIB = 1024 ** 3
const SHA = 'd'.repeat(40)

function hubFetch(repo: string, bytes: number, modelType = 'qwen3_5') {
  const routes: Record<string, unknown> = {
    [`/api/models/${repo}/revision/main`]: { sha: SHA, gated: false },
    [`/api/models/${repo}/tree/${SHA}`]: [{ type: 'file', path: 'model.safetensors', size: bytes }],
  }
  return (async (input: Parameters<typeof fetch>[0]) => {
    const url = String(typeof input === 'string' ? input : input instanceof URL ? input.href : input.url)
    const pathOnly = url.slice(HF_ORIGIN.length).split('?')[0]
    if (pathOnly === `/${repo}/resolve/${SHA}/config.json`) return new Response(JSON.stringify({ model_type: modelType, quantization: { bits: 4, group_size: 64 } }), { status: 200 })
    if (!(pathOnly in routes)) return new Response('missing', { status: 404 })
    return new Response(JSON.stringify(routes[pathOnly]), { status: 200, headers: { 'content-type': 'application/json' } })
  }) as typeof fetch
}

// Review regression: eligibility answers, offline policy, and the cache root all follow a saved
// override immediately — no restart, no manual rescan, and nothing bound to a stale state.
async function liveEligibilityAndCacheScenarios() {
  const GLM = 'BigLabs/GLM-Test-4bit'
  const FRESH = 'FreshLabs/Fresh-4bit'
  const h = await makeHarness({ FAKE_ENGINE_FAMILIES: 'glm5_next:GLM-Test,other', FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: String(64 * 1024), FAKE_PULL_DELAY_MS: '80' })
  let fetches = 0
  const glmFetch = hubFetch(GLM, 26 * GIB, 'glm5_next')
  const freshFetch = hubFetch(FRESH, 64 * 1024)
  const spy = (async (input: Parameters<typeof fetch>[0], init?: RequestInit) => { fetches++; return (String(input).includes(FRESH) ? freshFetch : glmFetch)(input, init) }) as typeof fetch
  const appHome = path.join(h.root, 'live')   // its own preferences file: saved overrides here must not leak into other scenarios
  const service = new EngineService({ binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome, childEnv: h.env, fetch: spy, totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {} })
  service.install()
  await seedModel(h.hub, GLM, { modelType: 'glm5_next', bytes: 26 * GIB, checkpoint: true })
  const scanned = await service.scanLibrary({ includeHuggingFace: true })
  assert.equal(scanned.models.find((m) => m.repo === GLM)?.loadable, false, 'the seeded checkpoint starts over the 70% default')

  // A preflight caches its verdict, and the download path replays that cache.
  const beforeFetches = fetches
  const before = await service.preflight(GLM)
  assert.ok(fetches > beforeFetches, 'the first preflight talks to the Hub')
  assert.equal(before.fitsMemory, false)
  assert.match(before.reasons.join('; '), /of memory/)
  const cachedBeforeFetches = fetches
  await assert.rejects(() => service.pull(GLM), /of memory/, 'the download replays the cached not-fitting verdict')
  assert.equal(fetches, cachedBeforeFetches, 'the refused download truly came from the cache')

  // Raising the family limit makes the same model fit everywhere, with no restart or rescan.
  await service.setEnvOverrides({ GLM_LOAD_LIMIT_GB: '50', FLASHNEXT_LOAD_LIMIT_GB: '20' })
  const after = await service.preflight(GLM)
  assert.equal(after.fitsMemory, true, 'the previously oversized download is eligible after the raise')
  assert.equal(after.memoryLimitBytes, 32 * GIB, 'the GLM family policy reads decimal GB, capped at this machine\'s RAM ceiling')
  assert.ok(fetches > cachedBeforeFetches, 'the stale cached preflight was dropped, not replayed')
  const refreshed = (await service.librarySnapshot()).models.find((m) => m.repo === GLM)
  assert.equal(refreshed?.loadable, true, 'the saved library entry became selectable without a manual rescan')
  assert.equal((await service.installed()).find((m) => m.repo === GLM)?.fitsMemory, true, 'the installed list republishes the new verdict to the renderer')
  // The Flash Next variable must not have leaked into the GLM family, and removing the raise reverses it.
  await service.setEnvOverrides({ FLASHNEXT_LOAD_LIMIT_GB: '20' })
  assert.equal((await service.preflight(GLM)).fitsMemory, false, 'removing the raise makes the model ineligible again')
  assert.equal((await service.librarySnapshot()).models.find((m) => m.repo === GLM)?.loadable, false, 'the library entry reverts without a rescan')

  // Offline: the saved-then-live override governs every Hub path, and caches cannot bypass it.
  const preOfflineFetches = fetches
  await service.setEnvOverrides({ GLM_LOAD_LIMIT_GB: '50', FLASHNEXT_LOAD_LIMIT_GB: '20', HF_HUB_OFFLINE: '1' })
  await assert.rejects(async () => { await service.search('glm') }, /HF_HUB_OFFLINE|offline/)
  await assert.rejects(async () => { await service.preflight(GLM) }, /HF_HUB_OFFLINE|offline/, 'a cached preflight cannot bypass the offline policy')
  await assert.rejects(async () => { await service.pull(GLM) }, /offline/i, 'the download path refuses offline before touching its cache')
  assert.equal(fetches, preOfflineFetches, 'offline searches, preflights and pulls issue no network requests')
  const offlineRestart = new EngineService({ binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome, childEnv: h.env, fetch: spy, totalMemoryBytes: 32 * GIB, emit: () => {} })
  await assert.rejects(async () => { await offlineRestart.preflight(GLM) }, /HF_HUB_OFFLINE|offline/, 'a saved offline preference governs app-side Hub requests after restart')
  await assert.rejects(async () => { await offlineRestart.search('glm') }, /offline/)
  const backOnlineFetches = fetches
  await service.setEnvOverrides({ GLM_LOAD_LIMIT_GB: '50' })
  assert.equal((await service.preflight(GLM)).fitsMemory, true, 'clearing the saved offline flag returns Hub traffic to online')
  assert.ok(fetches > backOnlineFetches, 'going online actually fetches again')

  // Cache location: a move is refused while a download runs, and afterwards all paths follow the new root.
  const secondRoot = path.join(h.root, 'second-hub')
  await seedModel(secondRoot, 'FreshLabs/Fresh-4bit', { checkpoint: true })
  const pulling = await service.pull(GLM)
  assert.equal(pulling.state, 'queued')
  await assert.rejects(() => service.setEnvOverrides({ GLM_LOAD_LIMIT_GB: '50', FLASHNEXT_LOAD_LIMIT_GB: '20', HF_HUB_CACHE: path.join(h.root, 'third-hub') }), /cache location/i, 'the root cannot move under an in-flight download')
  assert.ok((await service.librarySnapshot()).models.every((m) => m.repo !== 'FreshLabs/Fresh-4bit'), 'discovery still answers from the current root while the pull holds it')
  await waitFor(async () => (await service.pullList()).every((job) => job.state === 'done' || job.state === 'failed' || job.state === 'cancelled'), 15_000, 'the pull to finish on its original root')
  assert.ok((await service.installed()).some((m) => m.repo === GLM), 'the completion callback verified against the root the download started on')
  await service.setEnvOverrides({ GLM_LOAD_LIMIT_GB: '50', FLASHNEXT_LOAD_LIMIT_GB: '20', HF_HUB_CACHE: secondRoot })
  assert.ok((await service.scanLibrary()).models.some((m) => m.repo === 'FreshLabs/Fresh-4bit'), 'discovery follows the saved root')
  assert.ok((await service.preflight('FreshLabs/Fresh-4bit')).verdict !== 'unsupported', 'preflight measures against the saved root')
  await service.pull('FreshLabs/Fresh-4bit')
  await waitFor(async () => (await service.pullList()).every((job) => job.state === 'done' || job.state === 'failed' || job.state === 'cancelled') && (await service.installed()).some((m) => m.repo === 'FreshLabs/Fresh-4bit'), 15_000, 'the download to register in the saved root')
  await service.load('FreshLabs/Fresh-4bit')
  const served = (await h.records()).filter((row) => row.kind === 'serve').at(-1)
  assert.equal(await fs.realpath(served.hubCache).catch(() => served.hubCache), await fs.realpath(secondRoot), 'launches use the same root discovery and downloads used')
  await service.unload()
  assert.ok(await fs.stat(path.join(h.hub, `models--${GLM.replace('/', '--')}`)), 'saving a new root never moves or deletes the old cache')
  await service.setEnvOverrides({})
  assert.deepEqual(service.envOverrides(), {}, 'clearing every override leaves a clean saved map')
  await h.cleanup()
}

async function qwen27FitsWithOneStream() {
  const model = 'TensorFold/Qwen3.8-27B-MLX-4bit'
  const h = await makeHarness({ FAKE_QWEN27_BUDGET: '1' })
  const drafter = 'z-lab/Qwen3.8-27B-DFlash2'
  const profile = { contextTokens: 8192, maxOutputTokens: 512, temperature: 0.2, topP: 1, topK: 0, minP: 0, speculativeDecoding: 'auto' as const }
  const options = { binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome: h.root, childEnv: h.env, totalMemoryBytes: 64 * GIB, modelSettings: () => profile, pollMs: 20, emit: () => {} }
  const service = new EngineService(options)
  try {
    await seedModel(h.hub, model, { checkpoint: true, bytes: 15 * GIB })
    await seedModel(h.hub, drafter, { checkpoint: true, dflash: true })
    const [row] = await service.installed()
    assert.equal(row.fitsMemory, true, JSON.stringify(row))
    assert.equal(row.memoryFloorBytes, 20 * GIB + await repoCachedBytes(h.hub, drafter), 'the single-stream quote includes the companion drafter')
    assert.equal((await service.readiness(model)).ready, true)
    await service.load(model)
    const records = await h.records()
    const quote = records.find((entry) => entry.kind === 'info' && entry.args?.includes('--parallel'))
    assert.deepEqual(quote.args, ['--parallel', '1', '--context', '8192'])
    const serve = records.find((entry) => entry.kind === 'serve')
    assert.equal(serve.args[serve.args.indexOf('--parallel') + 1], '1')
    assert.equal(serve.args[serve.args.indexOf('--context') + 1], '8192')
    const constrained = new EngineService({ ...options, memoryBudgetBytes: 24 * GIB })
    assert.equal((await constrained.installed())[0].fitsMemory, false, 'the lowered app budget still applies')
    const refused = new EngineService({ ...options, childEnv: { ...options.childEnv, FAKE_QWEN27_SINGLE_REFUSED: '1' } })
    assert.equal((await refused.installed())[0].fitsMemory, false, 'the native single-stream refusal still applies')
  } finally {
    await service.unload()
    await h.cleanup()
  }
}

// Issue #4407: engine 1.3.0's `startup budget` line must not drop a downloaded model from the
// installed list, and the drafter-only checkpoints 1.2.10 lists must not get a row of their own.
async function startupBudgetAndDrafterRows() {
  const MODEL = 'TensorFold/Qwen3.8-27B-MLX-4bit'
  const DRAFTER = 'z-lab/Qwen3.8-27B-DFlash2'
  const DRAFTER_BYTES = 8192 // The seeded drafter's single weight file, added to its model's floor.
  const h = await makeHarness({ FAKE_ENGINE_FAMILIES: 'qwen3:Qwen3.8-27B DFlash2 drafter', FAKE_INFO_BUDGET: '1' })
  const service = new EngineService({ binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome: h.root, childEnv: h.env, totalMemoryBytes: 32 * GIB, emit: () => {} })
  try {
    await seedModel(h.hub, MODEL, { checkpoint: true })
    await seedModel(h.hub, DRAFTER, { checkpoint: true, dflash: true, bytes: DRAFTER_BYTES })
    const listed = parseModelsOutput((await runEngineCli(h.binary, ['models'], h.env)).stdout).map((m) => m.repo)
    assert.deepEqual(listed, [MODEL, DRAFTER], 'the fake mirrors 1.2.10 by listing the drafter row too')
    // The `models` rows: the startup-budget model keeps its measured floor, the drafter has no row.
    const rows = await service.installed()
    assert.deepEqual(rows.map((m) => m.repo), [MODEL], 'the downloaded model survives and the drafter is left out')
    const model = rows[0]
    const infoText = (await runEngineCli(h.binary, ['info', MODEL], h.env)).stdout
    assert.match(infoText, /^startup budget: /m, 'the fake prints the 1.3.0 line in place of the memory floor')
    const printed = Number(/startup budget: ([\d.]+) GiB/.exec(infoText)![1])
    assert.equal(model.memoryFloorBytes, Math.round(printed * GIB) + await repoCachedBytes(h.hub, DRAFTER), 'the printed budget, its reserve included, plus the drafter it drafts for')
    assert.equal(model.source, 'cache')
    assert.equal(model.family, 'Qwen3.5-2B or Qwen3.8-27B')
    assert.equal(model.format, '4-bit, group 64')
    assert.equal(model.fitsMemory, true, 'the parsed budget sized the model against this Mac')
    // A pruned refs/main still resolves: the engine's own snapshot rule (hub.zig cachedSnapshot) names
    // the newest snapshot with a config.json, so the drafter stays a companion and not a row.
    const drafterRoot = path.join(h.hub, `models--${DRAFTER.replace('/', '--')}`)
    const drafterSnapshot = path.join(drafterRoot, 'snapshots', 'a'.repeat(40))
    await fs.rm(path.join(drafterRoot, 'refs', 'main'))
    assert.deepEqual(parseModelsOutput((await runEngineCli(h.binary, ['models'], h.env)).stdout).map((m) => m.repo), [MODEL, DRAFTER], 'the fake follows the engine rule and still lists the drafter without a ref')
    // The helpers answer with canonical paths, so the expectation is canonicalised too: under a macOS
    // temp prefix (/var -> /private/var) the raw string and the realpath differ.
    assert.equal(await (service as any).unpinnedSnapshot(drafterRoot), await fs.realpath(drafterSnapshot), 'the newest-snapshot rule resolves a pruned refs/main')
    assert.deepEqual((await service.installed(true)).map((m) => m.repo), [MODEL], 'the pruned ref still leaves the drafter out')
    // Same cache reached through a symlinked prefix, as macOS hands out /var/... : the helpers must
    // canonicalise each step and then check containment, never compare a realpath against the raw path.
    const linkedHub = path.join(h.root, 'hub-via-link')
    await fs.symlink(h.hub, linkedHub)
    const viaLink = new EngineService({ binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome: h.root, childEnv: { ...h.env, HF_HUB_CACHE: linkedHub }, totalMemoryBytes: 32 * GIB, emit: () => {} })
    try {
      assert.equal(await (viaLink as any).isDrafterOnly(DRAFTER), true, 'a hub behind a symlink still reads the drafter config')
      assert.equal(await (viaLink as any).unpinnedSnapshot(path.join(linkedHub, path.basename(drafterRoot))), await fs.realpath(drafterSnapshot), 'the newest-snapshot rule resolves through the symlinked prefix')
      assert.deepEqual((await viaLink.installed(true)).map((m) => m.repo), [MODEL], 'the symlinked prefix still leaves the drafter out')
    } finally { viaLink.shutdown() }
    // The same two repos arriving through the selected-revisions map: still one row.
    const revisions = new ModelRevisions(h.root, () => h.hub)
    await revisions.commit([{ repo: MODEL, revision: 'a'.repeat(40) }, { repo: DRAFTER, revision: 'a'.repeat(40) }])
    const pinned = await service.installed(true)
    assert.deepEqual(pinned.map((m) => m.repo), [MODEL], 'a drafter in the revisions map is left out too')
    assert.equal(pinned[0].source, 'download')
    // And through the library scanner, whose drafter entry is not loadable.
    await service.scanLibrary({ includeHuggingFace: true })
    const scanned = await service.installed(true)
    const library = (await service.librarySnapshot()).models
    const local = library.find((m) => m.repo === MODEL)
    const localDrafter = library.find((m) => m.repo === DRAFTER)
    assert.equal(localDrafter?.complete, true, 'the drafter fixture is a complete checkpoint, not an invalid header')
    assert.equal(localDrafter?.weightsBytes, DRAFTER_BYTES, 'its weights read through the snapshot link into blobs/')
    assert.equal(localDrafter?.drafterOnly, true, "config.json's dflash_config marks it a companion")
    assert.equal(localDrafter?.loadable, false, 'the scanner keeps the drafter out of the loadable rows')
    assert.match(localDrafter?.reason ?? '', /drafter/, 'the reason names it a drafter checkpoint')
    assert.ok(local?.loadable && scanned.some((m) => m.source === 'library' && m.repo === local.id), 'the scanned checkpoint still reaches the list')
    assert.equal(scanned.filter((m) => m.repo === DRAFTER).length, 0, 'no source contributes a drafter row')
    // Containment, negative: a snapshot's config.json that links out of this repo's blobs/ is never
    // followed, so that checkpoint reads as "not known to be a drafter" and keeps its row.
    const ESCAPING = 'Org/Escaping'
    await seedModel(h.hub, ESCAPING, { checkpoint: true })
    const escapingRoot = path.join(h.hub, `models--${ESCAPING.replace('/', '--')}`)
    const escapingSnapshot = path.join(escapingRoot, 'snapshots', 'a'.repeat(40))
    // Both files sit under the harness root, so h.cleanup() in the finally block takes them with it.
    const escape = path.join(h.root, 'escape.json')
    await fs.writeFile(escape, JSON.stringify({ model_type: 'qwen3', dflash_config: {} }))
    await fs.rm(path.join(escapingSnapshot, 'config.json'))
    await fs.symlink(escape, path.join(escapingSnapshot, 'config.json'))
    assert.equal(await (service as any).isDrafterOnly(ESCAPING), false, 'the escaping link is not followed, so it is not known to be a drafter')
    const kept = (await service.installed(true)).filter((m) => m.source !== 'library').map((m) => m.repo).sort()
    assert.deepEqual(kept, [ESCAPING, MODEL].sort(), 'the escaping link keeps its row; only the contained drafter is dropped')
    // A cache with no refs folder at all (another client's download) is still a cache: only snapshots is
    // required, so the newest validated snapshot resolves and the drafter stays a companion, not a row.
    const NO_REFS = 'Org/NoRefs'
    await seedModel(h.hub, NO_REFS, { checkpoint: true, dflash: true })
    const noRefsRoot = path.join(h.hub, `models--${NO_REFS.replace('/', '--')}`)
    const noRefsSnapshot = path.join(noRefsRoot, 'snapshots', 'a'.repeat(40))
    await fs.rm(path.join(noRefsRoot, 'refs'), { recursive: true, force: true })
    assert.equal(await (service as any).unpinnedSnapshot(noRefsRoot), await fs.realpath(noRefsSnapshot), 'a missing refs folder falls through to the newest snapshot')
    assert.equal(await (service as any).isDrafterOnly(NO_REFS), true, 'a cache with no refs folder still reads its drafter config')
    // A blobs folder that is itself a link outside the repo cache is not this repo's blobs: the config
    // link is refused before its target is read, so a valid drafter config there is never seen.
    const BLOBS_LINK = 'Org/BlobsLink'
    await seedModel(h.hub, BLOBS_LINK, { checkpoint: true, dflash: true })
    const blobsLinkRoot = path.join(h.hub, `models--${BLOBS_LINK.replace('/', '--')}`)
    const outsideBlobs = path.join(h.root, 'outside-blobs')
    await fs.rename(path.join(blobsLinkRoot, 'blobs'), outsideBlobs)
    await fs.symlink(outsideBlobs, path.join(blobsLinkRoot, 'blobs'))
    assert.equal(await (service as any).isDrafterOnly(BLOBS_LINK), false, 'a blobs folder linked outside the repo cache is refused, not followed')
  } finally {
    service.shutdown()
    await h.cleanup()
  }
}

async function main() {
  // Engine processes get OS values and the HF cache settings, never provider credentials.
  const childEnv = engineChildEnv({ HOME: '/u', PATH: '/bin', HF_HOME: '/hf', OPENAI_API_KEY: 'sk-x', ANTHROPIC_API_KEY: 'x', TENSORFOLD_API_KEY: 'stale', NODE_OPTIONS: '--inspect', HF_TOKEN: 'hf_x' })
  assert.deepEqual(childEnv, { HOME: '/u', PATH: '/bin', HF_HOME: '/hf' })

  const h = await makeHarness({ FAKE_PULL_FILES: '2', FAKE_PULL_SIZE: String(64 * 1024), FAKE_PULL_DELAY_MS: '2' })
  const events: EngineEvent[] = []
  let synced: string[] = []
  const service = new EngineService({
    binaryPath: '/fake/tensorfold-native',
    binary: h.binary,
    appHome: h.root,
    childEnv: h.env,
    fetch: hubFetch('mlx-community/Qwen3.5-2B-MLX-4bit', 2 * 64 * 1024),
    totalMemoryBytes: 32 * GIB,
    pollMs: 20,
    emit: (event) => events.push(event),
    onInstalled: (repos) => { synced = repos },
  })
  try {
    service.install()
    const empty = await service.snapshot()
    assert.equal(empty.status.version, '1.0.7')
    assert.equal(empty.status.available, true)
    assert.deepEqual(empty.status.hardware, { platform: os.platform(), architecture: os.arch(), chip: os.cpus()[0]?.model?.trim() || null }, 'hardware reports the actual host, independently of the test engine binary')
    assert.equal(empty.status.state, 'stopped')
    assert.equal(await service.connection(), null, 'a stopped engine has no client connection')
    assert.equal(empty.performance, null, 'no request has been measured')
    assert.equal(empty.status.memoryLimitBytes, Math.floor(32 * GIB * 0.7))
    assert.deepEqual(empty.installed, [])
    assert.equal(empty.hubCache, h.hub)
    assert.ok(empty.suggestions.some((s) => s.repo === 'TensorFold/Qwen3.8-27B-MLX-4bit'))
    assert.equal((await service.readiness(null)).reason, 'needs-model')

    // Preflight then download through the service; the installed list and provider models follow.
    const pre = await service.preflight('mlx-community/Qwen3.5-2B-MLX-4bit')
    assert.equal(pre.verdict, 'ok', pre.reasons.join('; '))
    const started = await service.pull('mlx-community/Qwen3.5-2B-MLX-4bit')
    assert.equal(started.state, 'queued', 'downloads enter the serial queue before starting their subprocess')
    await waitFor(() => events.some((e) => e.kind === 'pull' && e.pull.state === 'done'), 10_000, 'pull to finish')
    await waitFor(() => synced.length === 1, 5000, 'installed list to refresh')
    assert.deepEqual(synced, ['mlx-community/Qwen3.5-2B-MLX-4bit'])
    const installed = await service.installed()
    assert.equal(installed[0].source, 'download')
    assert.equal(installed[0].family, 'Qwen3.5-2B or Qwen3.8-27B')
    assert.equal(installed[0].format, '4-bit, group 64')
    assert.equal(installed[0].fitsMemory, true)
    assert.ok((installed[0].memoryFloorBytes ?? 0) > 2 * GIB)
    assert.equal(service.pullList()[0].state, 'done')
    assert.deepEqual(await service.readiness('mlx-community/Qwen3.5-2B-MLX-4bit'), { ready: true, reason: 'ok', message: '' })
    assert.match((await service.readiness('Org/Other')).message, /not downloaded/)

    // HF_HUB_OFFLINE: no capabilities call, no network.
    const offline = new EngineService({ binaryPath: '/fake/tensorfold-native', binary: { command: '/nonexistent', args: [] }, appHome: h.root, childEnv: { ...h.env, HF_HUB_OFFLINE: '1' }, fetch: (async () => { throw new Error('no network in offline mode') }) as typeof fetch, emit: () => {} })
    await assert.rejects(async () => { await offline.preflight('mlx-community/Qwen3.5-2B-MLX-4bit') }, /HF_HUB_OFFLINE/)
    await assert.rejects(async () => { await offline.search('qwen') }, /HF_HUB_OFFLINE/)

    // Unsupported repos are refused before any pull starts.
    const refusing = new EngineService({ binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome: h.root, childEnv: h.env, fetch: hubFetch('google/gemma-9', 1024, 'gemma4'), totalMemoryBytes: 32 * GIB, emit: () => {} })
    await assert.rejects(() => refusing.pull('google/gemma-9'), /serves no gemma4 family/)
    await assert.rejects(() => refusing.pull('../../etc'), /owner\/name/)

    // Load, then delete is refused until unloaded; delete removes only the cache folder.
    const loading = service.load('mlx-community/Qwen3.5-2B-MLX-4bit')
    await waitFor(() => service.supervisor.status().state === 'starting', 5000, 'engine to start loading')
    assert.equal(await service.connection(), null, 'a loading model is not a working client connection')
    const status = await loading
    assert.equal(status.state, 'ready')
    const connection = await service.connection()
    assert.ok(connection)
    assert.deepEqual(connection, service.supervisor.live(), 'connection comes from the live supervisor')
    assert.equal(connection.model, status.model)
    assert.equal(connection.baseUrl, `http://127.0.0.1:${status.port}/v1`)
    assert.match(connection.apiKey, /^[a-f0-9]{64}$/)
    const unauthorized = await fetch(`${connection.baseUrl}/models`)
    assert.equal(unauthorized.status, 401, 'the endpoint still requires authentication')
    const authorized = await fetch(`${connection.baseUrl}/models`, { headers: { Authorization: `Bearer ${connection.apiKey}` } })
    assert.equal(authorized.status, 200, 'copied connection credentials authenticate to the running engine')
    assert.equal((await authorized.json()).data[0].id, connection.model)
    assert.ok(events.some((e) => e.kind === 'status' && e.status.state === 'starting'))
    await assert.rejects(() => service.remove('mlx-community/Qwen3.5-2B-MLX-4bit'), /Unload/)
    const record = JSON.parse(await fs.readFile(path.join(h.root, 'engine', 'serve.json'), 'utf8'))
    assert.equal(record.owner, process.pid)
    assert.equal(JSON.stringify({ snapshot: await service.snapshot(), events, record }).includes(connection.apiKey), false, 'snapshots, events, logs and process bookkeeping never contain the launch key')

    const sample = {
      requestAt: Date.now(), firstTokenAt: null, lastTokenAt: null, completionTokens: 86, promptTokens: 1200, cachedTokens: 400,
      engine: { decodeTokensPerSecond: 212.5, decodeSeconds: 0.4, prefillSeconds: 0.25, firstTokenSeconds: 0.31 },
    }
    recordEnginePerformance(connection.model, sample)
    const performance = (await service.snapshot()).performance
    assert.ok(performance)
    assert.deepEqual({ ...performance, measuredAt: 0 }, { model: connection.model, measuredAt: 0, decodeTokensPerSecond: 212.5, prefillTokensPerSecond: 3200, firstTokenMs: 310, completionTokens: 86 })
    assert.ok(performance.measuredAt >= sample.requestAt)
    assert.deepEqual(events.at(-1), { kind: 'performance', performance }, 'each completed request updates the renderer')
    recordEnginePerformance('Other/Model', sample)
    recordEnginePerformance(connection.model, { ...sample, requestAt: status.readyAt! - 1 })
    assert.deepEqual((await service.snapshot()).performance, performance, 'wrong-model and previous-launch samples are ignored')
    recordEnginePerformance(connection.model, { ...sample, requestAt: Date.now(), engine: { ...sample.engine, decodeTokensPerSecond: 212.345, decodeSeconds: 0.001 } })
    assert.equal((await service.snapshot()).performance?.decodeTokensPerSecond, 212.345, 'the latest request preserves the engine-reported rate without reconstructing a token count')
    recordEnginePerformance(connection.model, { requestAt: Date.now(), firstTokenAt: null, lastTokenAt: null, completionTokens: null })
    const missing = (await service.snapshot()).performance
    assert.ok(missing)
    assert.deepEqual({ ...missing, measuredAt: 0 }, { model: connection.model, measuredAt: 0, decodeTokensPerSecond: null, prefillTokensPerSecond: null, firstTokenMs: null, completionTokens: null }, 'missing timings and usage remain unknown')
    recordEnginePerformance(connection.model, { requestAt: Date.now(), firstTokenAt: NaN, lastTokenAt: Infinity, completionTokens: -1, promptTokens: Infinity, cachedTokens: -1, engine: { decodeTokensPerSecond: NaN, decodeSeconds: -1, prefillSeconds: Infinity, firstTokenSeconds: -1 } })
    const invalid = (await service.snapshot()).performance
    assert.deepEqual({ ...invalid, measuredAt: 0 }, { ...missing, measuredAt: 0 }, 'invalid measurements cannot create a speed or token estimate')

    // Switching models clears the previous request and rotates the explicit connection key.
    await seedModel(h.hub, 'Other/Kept')
    await service.load('Other/Kept')
    assert.equal((await service.snapshot()).performance, null)
    assert.ok(events.some((e) => e.kind === 'performance' && e.performance === null))
    recordEnginePerformance(connection.model, { ...sample, requestAt: Date.now() })
    assert.equal((await service.snapshot()).performance, null, 'an old model cannot populate the new model performance')
    const switched = await service.connection()
    assert.equal(switched?.model, 'Other/Kept')
    assert.notEqual(switched?.apiKey, connection.apiKey, 'a model switch uses a fresh launch credential')
    recordEnginePerformance('Other/Kept', { ...sample, requestAt: Date.now() })
    assert.equal((await service.snapshot()).performance?.model, 'Other/Kept')
    assert.equal((await service.unload()).state, 'stopped')
    assert.equal(await service.connection(), null, 'unloading discards the working client connection')
    assert.equal((await service.snapshot()).performance, null, 'unloading clears the latest request')
    await waitFor(async () => !(await fs.stat(path.join(h.root, 'engine', 'serve.json')).catch(() => null)), 5000, 'pid record to clear')

    // Advanced overrides reach the engine process, persist across restarts, and raise the admission floor.
    const saved = await service.setEnvOverrides({ GLM_LOAD_LIMIT_GB: '30', FLASHNEXT_LOAD_LIMIT_GB: '20' })
    assert.deepEqual(saved, { FLASHNEXT_LOAD_LIMIT_GB: '20', GLM_LOAD_LIMIT_GB: '30' })
    assert.deepEqual(JSON.parse(await fs.readFile(path.join(h.root, 'engine', 'preferences.json'), 'utf8')).envOverrides, saved, 'overrides persist with the other engine preferences')
    assert.deepEqual(service.envOverrides(), saved, 'the saved map reads back without another save')
    assert.equal((await service.snapshot()).status.memoryLimitBytes, Math.floor(32 * GIB * 0.7), 'the reported default policy stays the 70% admission limit')
    assert.equal(service.supervisor.memoryLimitFor('glm5_next'), 30e9, 'GLM_LOAD_LIMIT_GB raises only the GLM family, in decimal GB')
    assert.equal(service.supervisor.memoryLimitFor('qwen3_5'), Math.floor(32 * GIB * 0.7), 'other families keep the default')
    await service.load('Other/Kept')
    const served = (await h.records()).filter((row) => row.kind === 'serve').at(-1)
    assert.deepEqual(served.advancedEnv, { FLASHNEXT_LOAD_LIMIT_GB: '20', GLM_LOAD_LIMIT_GB: '30' }, 'every launch-time override reaches the engine process environment')
    await service.unload()
    const restarted = new EngineService({ binaryPath: '/fake/tensorfold-native', binary: h.binary, appHome: h.root, childEnv: h.env, fetch: hubFetch('mlx-community/Qwen3.5-2B-MLX-4bit', 2 * 64 * 1024), totalMemoryBytes: 32 * GIB, pollMs: 20, emit: () => {} })
    assert.deepEqual(restarted.envOverrides(), saved, 'a fresh service loads the saved overrides')
    assert.equal((await restarted.snapshot()).status.memoryLimitBytes, Math.floor(32 * GIB * 0.7), 'the saved policy survives the restart')
    assert.equal(restarted.supervisor.memoryLimitFor('glm5_next'), 30e9, 'the raised family floor survives the restart')
    await assert.rejects(() => service.setEnvOverrides({ GLM_LOAD_LIMIT_GB: '' }), /needs a value/, 'an empty value cannot be saved')
    // A name this engine build does not declare is refused rather than stored and ignored.
    await assert.rejects(() => restarted.setEnvOverrides({ TENSORFOLD_CUDA_KERNELS: '1' }), /not an environment variable this engine build honours/)
    assert.deepEqual(restarted.envOverrides(), saved, 'the refused name is not persisted')
    assert.deepEqual(await restarted.setEnvOverrides({ ...saved, HF_HUB_OFFLINE: '1' }), { ...saved, HF_HUB_OFFLINE: '1' }, 'a declared name still saves')
    assert.deepEqual(await restarted.setEnvOverrides(saved), saved, 'and the declared one can be taken back')

    const after = await service.remove('mlx-community/Qwen3.5-2B-MLX-4bit')
    assert.deepEqual(after.map((m) => m.repo), ['Other/Kept'])
    await assert.rejects(() => fs.stat(path.join(h.hub, 'models--mlx-community--Qwen3.5-2B-MLX-4bit')), { code: 'ENOENT' })
    await fs.stat(path.join(h.hub, 'models--Other--Kept'))
    assert.equal(after[0].source, 'cache')
    await assert.rejects(() => service.remove('Other/Kept'), /shared cache/)
    assert.ok(await fs.stat(path.join(h.hub, 'models--Other--Kept')), 'a forged delete cannot remove another client’s download')

    // The 27B's drafter goes with it unless another installed model still uses it.
    await seedModel(h.hub, 'TensorFold/Qwen3.8-27B-MLX-4bit')
    await seedModel(h.hub, 'z-lab/Qwen3.8-27B-DFlash2', { dflash: true })
    const revisions = new ModelRevisions(h.root, () => h.hub)
    await revisions.commit([{ repo: 'TensorFold/Qwen3.8-27B-MLX-4bit', revision: 'a'.repeat(40) }, { repo: 'z-lab/Qwen3.8-27B-DFlash2', revision: 'a'.repeat(40) }])
    await service.installed(true)
    await service.remove('TensorFold/Qwen3.8-27B-MLX-4bit')
    await assert.rejects(() => fs.stat(path.join(h.hub, 'models--z-lab--Qwen3.8-27B-DFlash2')), { code: 'ENOENT' })

    // A managed repo can also hold another client's revisions. Those and their shared blobs stay.
    await seedModel(h.hub, 'Example/SharedRevisions')
    await revisions.commit([{ repo: 'Example/SharedRevisions', revision: 'a'.repeat(40) }])
    const sharedRepo = path.join(h.hub, 'models--Example--SharedRevisions')
    const externalSnapshot = path.join(sharedRepo, 'snapshots', 'b'.repeat(40))
    await fs.mkdir(externalSnapshot)
    await fs.writeFile(path.join(externalSnapshot, 'external-checkpoint'), 'another client')
    await service.remove('Example/SharedRevisions')
    assert.equal(await fs.readFile(path.join(externalSnapshot, 'external-checkpoint'), 'utf8'), 'another client')
    await fs.stat(path.join(sharedRepo, 'blobs', 'weights'))
    assert.equal((await fs.readFile(path.join(sharedRepo, 'refs', 'main'), 'utf8')).trim(), 'a'.repeat(40), 'shared refs are never rewritten by cache removal')
    await assert.rejects(() => fs.stat(path.join(sharedRepo, 'snapshots', 'a'.repeat(40))), { code: 'ENOENT' })

    // A symlinked repo folder is never followed by delete.
    const outside = path.join(h.root, 'outside')
    await fs.mkdir(outside)
    await seedModel(h.hub, 'Org/Linked')
    await revisions.commit([{ repo: 'Org/Linked', revision: 'a'.repeat(40) }])
    await fs.rm(path.join(h.hub, 'models--Org--Linked'), { recursive: true })
    await fs.symlink(outside, path.join(h.hub, 'models--Org--Linked'))
    await assert.rejects(() => service.remove('Org/Linked'), /not a cache folder/)
    await fs.stat(outside)
  } finally {
    service.shutdown()
    setEnginePerformanceRecorder(null)
  }

  // Stale engine from a crashed app: reaped only when its owner is gone and the pid still runs our binary.
  const stale = spawn(h.binary.command, [...h.binary.args, 'serve', 'Org/Stale', '--port', '0'], { env: h.env, detached: true, stdio: 'ignore' })
  await waitFor(() => stale.pid, 2000, 'stale engine')
  await fs.mkdir(path.join(h.root, 'reap', 'engine'), { recursive: true })
  await fs.writeFile(path.join(h.root, 'reap', 'engine', 'serve.json'), JSON.stringify({ pid: stale.pid, binary: process.execPath, owner: 999_999 }))
  const reaper = new EngineService({ binaryPath: process.execPath, binary: h.binary, appHome: path.join(h.root, 'reap'), childEnv: h.env, emit: () => {} })
  // ps shows `node .../fake-engine.mjs serve ...`, not `<binaryPath> serve`, so this pid is left alone.
  reaper.install()
  await new Promise((resolve) => setTimeout(resolve, 300))
  assert.equal(processAlive(stale.pid!), true, 'a pid running something else is never killed')
  try { process.kill(-stale.pid!, 'SIGKILL') } catch { /* gone */ }

  // The real case: the recorded pid runs `<binaryPath> serve ...` and its owning app is gone.
  const bin = path.join(h.root, 'bin')
  await fs.mkdir(bin)
  const fakeNative = path.join(bin, 'tensorfold-native')
  await fs.symlink(process.execPath, fakeNative)
  await fs.writeFile(path.join(bin, 'serve'), 'setInterval(() => {}, 1000)\n')
  const orphan = spawn(fakeNative, ['serve', 'Org/Orphan'], { cwd: bin, env: h.env, detached: true, stdio: 'ignore' })
  await waitFor(() => orphan.pid, 2000, 'orphan engine')
  await fs.mkdir(path.join(h.root, 'reap2', 'engine'), { recursive: true })
  await fs.writeFile(path.join(h.root, 'reap2', 'engine', 'serve.json'), JSON.stringify({ pid: orphan.pid, binary: fakeNative, owner: 999_999 }))
  new EngineService({ binaryPath: fakeNative, appHome: path.join(h.root, 'reap2'), childEnv: h.env, emit: () => {} }).install()
  await waitFor(() => !processAlive(orphan.pid!), 5000, 'orphaned engine to be reaped')
  await h.cleanup()
  await liveEligibilityAndCacheScenarios()
  await startupBudgetAndDrafterRows()
  await qwen27FitsWithOneStream()
  console.log('engine service tests passed')
}

main().catch((error) => { console.error(error); process.exit(1) })
