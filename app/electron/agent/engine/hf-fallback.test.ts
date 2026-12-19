import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { checkedHfFallbackEnabled, readHfFallbackEnabled } from '../../../shared/hf-fallback'
import { parseInfoOutput, runEngineCli } from './cli'
import { buildServeArgs } from './launch-options'
import { EnginePreferenceStore } from './preferences'
import { EngineService } from './service'
import { EngineSupervisor } from './supervisor'
import { makeHarness, seedModel, type Harness } from './test-fixtures/harness'

const GIB = 1024 ** 3
const MODEL = 'mlx-community/Qwen3.5-2B-MLX-4bit'
const makeService = (h: Harness) => new EngineService({
  binaryPath: '/fake/tensorfold-native',
  binary: h.binary,
  appHome: h.root,
  childEnv: h.env,
  totalMemoryBytes: 32 * GIB,
  pollMs: 20,
  emit: () => {},
})

async function main() {
  // Validation helpers default to false and reject non-boolean values.
  assert.equal(readHfFallbackEnabled(undefined), false)
  assert.equal(readHfFallbackEnabled(null), false)
  assert.equal(readHfFallbackEnabled('true'), false)
  assert.equal(readHfFallbackEnabled(1), false)
  assert.equal(readHfFallbackEnabled(false), false)
  assert.equal(readHfFallbackEnabled(true), true)
  assert.equal(checkedHfFallbackEnabled(false), false)
  assert.equal(checkedHfFallbackEnabled(true), true)
  for (const bad of ['yes', 'true', 1, 0, null, undefined, {}]) {
    assert.throws(() => checkedHfFallbackEnabled(bad), /on or off/)
  }

  // Launch-args builder: default-off preserves exact baseline serve argv.
  const baseInput = { argument: MODEL, port: 43210, model: MODEL }
  const expectedBase = ['serve', MODEL, '--host', '127.0.0.1', '--port', '43210', '--name', MODEL]
  assert.deepEqual(buildServeArgs(baseInput), expectedBase, 'omitted hfFallbackEnabled adds zero extra flags')
  assert.deepEqual(buildServeArgs({ ...baseInput, hfFallbackEnabled: false }), expectedBase, 'false adds zero extra flags')

  // Enabling appends --hf-fallback as one discrete argv element with zero shell interpolation.
  const withSpaces = 'fixture/models with spaces/$(not-expanded)'
  const enabledArgs = buildServeArgs({
    argument: withSpaces,
    port: 43210,
    model: MODEL,
    profileArgs: ['--context', '32768'],
    hfFallbackEnabled: true,
  })
  assert.deepEqual(enabledArgs, [
    'serve',
    withSpaces,
    '--host',
    '127.0.0.1',
    '--port',
    '43210',
    '--name',
    MODEL,
    '--context',
    '32768',
    '--hf-fallback',
  ])
  assert.equal(enabledArgs.filter((arg) => arg === '--hf-fallback').length, 1)

  const disabledArgs = buildServeArgs({
    argument: withSpaces,
    port: 43210,
    model: MODEL,
    profileArgs: ['--context', '32768'],
    hfFallbackEnabled: false,
  })
  assert.equal(disabledArgs.includes('--hf-fallback'), false, 'disabling removes --hf-fallback cleanly')

  // Direct supervisor test: default-off vs dynamic enable and disable across restarts.
  const supHarness = await makeHarness({ FAKE_ENGINE_HF_FALLBACK: '1' })
  let fallbackFlag = false
  const sup = new EngineSupervisor({
    binary: () => supHarness.binary,
    env: () => supHarness.env,
    info: async (repo) => {
      const res = await runEngineCli(supHarness.binary, ['info', repo], supHarness.env)
      if (res.code !== 0) throw new Error(res.stdout.trim())
      return parseInfoOutput(res.stdout)
    },
    drafterFor: () => null,
    drafterBytes: async () => null,
    totalMemoryBytes: 32 * GIB,
    pollMs: 20,
    hfFallback: () => fallbackFlag,
  })
  try {
    await seedModel(supHarness.hub, MODEL)
    await sup.serve(MODEL)
    const firstLaunch = (await supHarness.records()).filter((row) => row.kind === 'serve').at(-1)
    assert.equal(firstLaunch.args.includes('--hf-fallback'), false, 'default-off launch omits --hf-fallback')
    assert.equal(sup.status().hfFallbackActive, false)

    fallbackFlag = true
    await sup.restart()
    const enabledLaunch = (await supHarness.records()).filter((row) => row.kind === 'serve').at(-1)
    assert.equal(enabledLaunch.args.includes('--hf-fallback'), true, 'enabled restart passes --hf-fallback')
    assert.equal(sup.status().hfFallbackActive, true)

    fallbackFlag = false
    await sup.restart()
    const disabledLaunch = (await supHarness.records()).filter((row) => row.kind === 'serve').at(-1)
    assert.equal(disabledLaunch.args.includes('--hf-fallback'), false, 'disabled restart removes --hf-fallback')
    assert.equal(sup.status().hfFallbackActive, false)
  } finally {
    await sup.stop().catch(() => {})
    await supHarness.cleanup()
  }

  // Unsupported engine build: enabling is refused and disk state stays unchanged.
  const unsupported = await makeHarness()
  const unsupportedSvc = makeService(unsupported)
  try {
    await seedModel(unsupported.hub, MODEL)
    await unsupportedSvc.load(MODEL)
    const snap = await unsupportedSvc.hfFallbackSnapshot()
    assert.deepEqual(snap, { supported: false, hfFallbackEnabled: false, active: false })
    await assert.rejects(unsupportedSvc.setHfFallback(true), /does not offer Day-0 Hugging Face fallback/)
    assert.equal((await unsupported.records()).filter((row) => row.kind === 'serve').length, 1)
    assert.equal(new EnginePreferenceStore(unsupported.root).get().hfFallbackEnabled, false)
    assert.deepEqual(await unsupportedSvc.setHfFallback(false), { supported: false, hfFallbackEnabled: false, active: false })
  } finally {
    await unsupportedSvc.unload().catch(() => {})
    await unsupported.cleanup()
  }

  // Supported engine build: persistence, serve argv toggling, idempotency, and input validation.
  const supported = await makeHarness({ FAKE_ENGINE_HF_FALLBACK: '1' })
  const svc = makeService(supported)
  try {
    await seedModel(supported.hub, MODEL)
    assert.deepEqual(await svc.hfFallbackSnapshot(), { supported: true, hfFallbackEnabled: false, active: false })
    await svc.load(MODEL)
    const initialServe = (await supported.records()).filter((row) => row.kind === 'serve')
    assert.equal(initialServe.length, 1)
    assert.equal(initialServe[0].args.includes('--hf-fallback'), false, 'initial serve has zero extra flags')

    await assert.rejects(svc.setHfFallback('yes'), /on or off/)
    assert.equal((await supported.records()).filter((row) => row.kind === 'serve').length, 1)

    const on = await svc.setHfFallback(true)
    assert.deepEqual(on, { supported: true, hfFallbackEnabled: true, active: true })
    assert.equal(new EnginePreferenceStore(supported.root).get().hfFallbackEnabled, true, 'enabled state persists')
    const afterEnable = (await supported.records()).filter((row) => row.kind === 'serve')
    assert.equal(afterEnable.length, 2, 'enabling restarts the running model with --hf-fallback')
    assert.equal(afterEnable[1].args.includes('--hf-fallback'), true)
    assert.deepEqual((await svc.status()).hfFallback, { supported: true, hfFallbackEnabled: true, active: true })

    // Re-enabling an already-enabled setting is a no-op and does not restart again.
    await svc.setHfFallback(true)
    assert.equal((await supported.records()).filter((row) => row.kind === 'serve').length, 2)

    const off = await svc.setHfFallback(false)
    assert.deepEqual(off, { supported: true, hfFallbackEnabled: false, active: false })
    assert.equal(new EnginePreferenceStore(supported.root).get().hfFallbackEnabled, false, 'disabled state persists')
    const afterDisable = (await supported.records()).filter((row) => row.kind === 'serve')
    assert.equal(afterDisable.length, 3, 'disabling restarts the running model without --hf-fallback')
    assert.equal(afterDisable[2].args.includes('--hf-fallback'), false)
    assert.deepEqual((await svc.status()).hfFallback, { supported: true, hfFallbackEnabled: false, active: false })

    // Persisted preference applies automatically on a fresh service instance.
    await svc.unload()
    await svc.setHfFallback(true)
    const reloaded = makeService(supported)
    try {
      await reloaded.load(MODEL)
      const freshLaunch = (await supported.records()).filter((row) => row.kind === 'serve').at(-1)
      assert.equal(freshLaunch.args.includes('--hf-fallback'), true, 'restarted app honors persisted hfFallbackEnabled')
    } finally {
      await reloaded.unload().catch(() => {})
    }
  } finally {
    await svc.unload().catch(() => {})
    await supported.cleanup()
  }

  // Failed restart rolls back hfFallbackEnabled on disk and restores the running server.
  const failing = await makeHarness({ FAKE_ENGINE_HF_FALLBACK: '1', FAKE_HF_FALLBACK_FAIL: '1' })
  const failingSvc = makeService(failing)
  try {
    await seedModel(failing.hub, MODEL)
    await failingSvc.load(MODEL)
    await assert.rejects(failingSvc.setHfFallback(true), /requested mode failed to load/)
    assert.equal(new EnginePreferenceStore(failing.root).get().hfFallbackEnabled, false, 'failed start rolls back disk state')
    const raw = JSON.parse(await fs.readFile(path.join(failing.root, 'engine', 'preferences.json'), 'utf8'))
    assert.equal(raw.hfFallbackEnabled, false)
    assert.equal((await failingSvc.status()).state, 'ready', 'previous model is restored after rollback')
    assert.equal((await failingSvc.hfFallbackSnapshot()).active, false)
  } finally {
    await failingSvc.unload().catch(() => {})
    await failing.cleanup()
  }

  console.log('Day-0 HF fallback launch-args, supervisor, persistence, and rollback tests passed.')
}

main().then(() => process.exit(0), (error) => { console.error(error); process.exit(1) })
