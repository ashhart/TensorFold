import assert from 'node:assert/strict'
import * as hfFallback from '../../../shared/hf-fallback'
import type { EngineHfFallbackSnapshot } from '../../lib/types'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

function deferred<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej })
  return { promise, resolve, reject }
}

async function runSupportedToggleFlow() {
  const hooks = harness()
  const calls: boolean[] = []
  let current: EngineHfFallbackSnapshot = { supported: true, hfFallbackEnabled: false, active: false }
  let failNext: string | null = null
  const api = {
    engineHfFallback: async () => ({ ...current }),
    engineSetHfFallback: async (enabled: boolean) => {
      calls.push(enabled)
      if (failNext) {
        const message = failNext
        failNext = null
        throw new Error(message)
      }
      current = { ...current, hfFallbackEnabled: enabled, active: enabled }
      return { ...current }
    },
  }
  const { HfFallbackSection } = load('src/components/settings/HfFallbackSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../../shared/hf-fallback': hfFallback,
    '../../lib/ipc': { api },
    '../../lib/engine': { useEngine: () => ({ snapshot: null }) },
    '../ui': { Toggle: 'toggle' },
    './shared': { Section: 'section' },
  })
  const render = () => hooks.render(() => HfFallbackSection())
  const toggle = () => {
    const node = find(render(), (entry) => entry.type === 'toggle')
    assert.ok(node, 'Day-0 HF fallback toggle is rendered')
    return node
  }

  render()
  hooks.flush()
  await settle()
  assert.equal(toggle().props.checked, false, 'toggle starts off by default')
  assert.equal(toggle().props.disabled, false, 'toggle is interactive when supported')
  assert.match(text(render()), /Off by default/, 'default-off status text is displayed')
  assert.match(text(render()), /auto · cuda · mps · rocm · cpu/, 'read-only device mode summary is shown')

  // Enabling persists true and updates UI state to active (--hf-fallback).
  toggle().props.onChange(true)
  await settle()
  assert.deepEqual(calls, [true])
  assert.equal(toggle().props.checked, true)
  assert.match(text(render()), /--hf-fallback/, 'enabled state references --hf-fallback')

  // Disabling persists false and returns to default-off status.
  toggle().props.onChange(false)
  await settle()
  assert.deepEqual(calls, [true, false])
  assert.equal(toggle().props.checked, false)
  assert.match(text(render()), /Off by default/)

  // A refusal before mutation renders the error message and leaves the toggle unchecked.
  failNext = 'Synthetic engine refused --hf-fallback.'
  toggle().props.onChange(true)
  await settle()
  assert.equal(toggle().props.checked, false, 'failed enable keeps toggle off')
  assert.match(text(render()), /Synthetic engine refused --hf-fallback\./)
  hooks.cleanup()
}

async function runAuditFailureReconcilesViaGetAndAllowsDisable() {
  const hooks = harness()
  const calls: boolean[] = []
  let current: EngineHfFallbackSnapshot = { supported: true, hfFallbackEnabled: false, active: false }
  let failAuditOnce = true
  const api = {
    engineHfFallback: async () => ({ ...current }),
    engineSetHfFallback: async (enabled: boolean) => {
      calls.push(enabled)
      current = { ...current, hfFallbackEnabled: enabled, active: enabled }
      if (failAuditOnce) {
        failAuditOnce = false
        throw new Error('Day-0 Hugging Face fallback is now enabled, but recording the audit log failed: disk full')
      }
      return { ...current }
    },
  }
  const { HfFallbackSection } = load('src/components/settings/HfFallbackSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../../shared/hf-fallback': hfFallback,
    '../../lib/ipc': { api },
    '../../lib/engine': { useEngine: () => ({ snapshot: null }) },
    '../ui': { Toggle: 'toggle' },
    './shared': { Section: 'section' },
  })
  const render = () => hooks.render(() => HfFallbackSection())
  const toggle = () => {
    const node = find(render(), (entry) => entry.type === 'toggle')
    assert.ok(node)
    return node
  }

  render()
  hooks.flush()
  await settle()
  assert.equal(toggle().props.checked, false)

  // Mutation commits then strict-audit append rejects; catch rereads authoritative state.
  toggle().props.onChange(true)
  await settle()
  assert.deepEqual(calls, [true])
  assert.equal(toggle().props.checked, true, 'toggle reconciles to enabled after post-mutation audit rejection')
  assert.match(text(render()), /In force in the loaded engine \(--hf-fallback\)/)
  assert.match(text(render()), /recording the audit log failed: disk full/)

  // Subsequent toggle click sends false and cleanly disables fallback.
  toggle().props.onChange(false)
  await settle()
  assert.deepEqual(calls, [true, false])
  assert.equal(toggle().props.checked, false)
  assert.match(text(render()), /Off by default/)
  hooks.cleanup()
}

async function runAuditAndRereadFailureFallsBackToLiveEngineStatus() {
  const hooks = harness()
  const calls: boolean[] = []
  let liveHf: EngineHfFallbackSnapshot = { supported: true, hfFallbackEnabled: false, active: false }
  let rereadCalls = 0
  const api = {
    engineHfFallback: async () => {
      rereadCalls++
      if (rereadCalls === 1) return { ...liveHf }
      throw new Error('Synthetic reread unavailable')
    },
    engineSetHfFallback: async (enabled: boolean) => {
      calls.push(enabled)
      liveHf = { supported: true, hfFallbackEnabled: enabled, active: enabled }
      if (enabled) {
        throw new Error('Day-0 Hugging Face fallback is now enabled, but recording the audit log failed: disk full')
      }
      return { ...liveHf }
    },
  }
  const { HfFallbackSection } = load('src/components/settings/HfFallbackSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../../shared/hf-fallback': hfFallback,
    '../../lib/ipc': { api },
    '../../lib/engine': { useEngine: () => ({ snapshot: { status: { hfFallback: liveHf } } }) },
    '../ui': { Toggle: 'toggle' },
    './shared': { Section: 'section' },
  })
  const render = () => hooks.render(() => HfFallbackSection())
  const toggle = () => {
    const node = find(render(), (entry) => entry.type === 'toggle')
    assert.ok(node)
    return node
  }

  render()
  hooks.flush()
  await settle()
  assert.equal(toggle().props.checked, false)

  // Both audit append and catch reread fail; newer live engine status must still win.
  toggle().props.onChange(true)
  await settle()
  assert.equal(toggle().props.checked, true, 'newer live engine status is never masked by stale local snapshot')
  assert.match(text(render()), /In force in the loaded engine \(--hf-fallback\)/)
  assert.match(text(render()), /recording the audit log failed: disk full/)

  // Subsequent disable works cleanly and updates displayed state.
  toggle().props.onChange(false)
  await settle()
  assert.deepEqual(calls, [true, false])
  assert.equal(toggle().props.checked, false)
  assert.match(text(render()), /Off by default/)

  // External status push after mount also updates UI without being masked by local state.
  liveHf = { supported: true, hfFallbackEnabled: true, active: false }
  assert.equal(toggle().props.checked, true)
  assert.match(text(render()), /Passes --hf-fallback at the next engine launch/)
  hooks.cleanup()
}

async function runSlowInitialGetterDoesNotOverwriteNewerLivePushOrABACycle() {
  const hooks = harness()
  const slowInitial = deferred<EngineHfFallbackSnapshot>()
  let liveHf: EngineHfFallbackSnapshot | null = null
  const api = {
    engineHfFallback: () => slowInitial.promise,
    engineSetHfFallback: async (enabled: boolean) => ({ supported: true, hfFallbackEnabled: enabled, active: enabled }),
  }
  const { HfFallbackSection } = load('src/components/settings/HfFallbackSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../../shared/hf-fallback': hfFallback,
    '../../lib/ipc': { api },
    '../../lib/engine': { useEngine: () => ({ snapshot: liveHf ? { status: { hfFallback: liveHf } } : null }) },
    '../ui': { Toggle: 'toggle' },
    './shared': { Section: 'section' },
  })
  const render = () => hooks.render(() => HfFallbackSection())
  const toggle = () => {
    const node = find(render(), (entry) => entry.type === 'toggle')
    assert.ok(node)
    return node
  }

  // Mount starts slow initial getter while liveStatus is null (liveRev = 0).
  render()
  hooks.flush()
  assert.equal(toggle().props.checked, false)

  // Newer live push arrives (enabled/active) and renders before the slow initial getter resolves.
  liveHf = { supported: true, hfFallbackEnabled: true, active: true }
  render()
  hooks.flush()
  assert.equal(toggle().props.checked, true)
  assert.match(text(render()), /In force in the loaded engine \(--hf-fallback\)/)

  // Stale initial getter finally resolves with off; monotonic liveRev drops it.
  slowInitial.resolve({ supported: true, hfFallbackEnabled: false, active: false })
  await settle()
  assert.equal(toggle().props.checked, true, 'stale initial getter never overwrites newer live push')
  assert.match(text(render()), /In force in the loaded engine \(--hf-fallback\)/)

  // A -> B -> A cycle: cached true snapshot captured while liveStatus was A never reactivates at next A.
  liveHf = { supported: true, hfFallbackEnabled: false, active: false }
  render()
  hooks.flush()
  assert.equal(toggle().props.checked, false)
  toggle().props.onChange(true)
  await settle()
  assert.equal(toggle().props.checked, true, 'local fetched snapshot shows B before live push arrives')
  liveHf = { supported: true, hfFallbackEnabled: true, active: true }
  render()
  liveHf = { supported: true, hfFallbackEnabled: false, active: false }
  assert.equal(toggle().props.checked, false, 'A -> B -> A live cycle never reactivates stale cached true')
  hooks.flush()
  assert.equal(toggle().props.checked, false)
  assert.match(text(render()), /Off by default/)
  hooks.cleanup()
}

async function runSlowCatchReconcileDoesNotOverwriteNewerLivePush() {
  const hooks = harness()
  const calls: boolean[] = []
  const slowReconcile = deferred<EngineHfFallbackSnapshot>()
  let liveHf: EngineHfFallbackSnapshot = { supported: true, hfFallbackEnabled: false, active: false }
  let getCount = 0
  const api = {
    engineHfFallback: () => {
      getCount++
      if (getCount === 1) return Promise.resolve({ ...liveHf })
      return slowReconcile.promise
    },
    engineSetHfFallback: async (enabled: boolean) => {
      calls.push(enabled)
      if (enabled) {
        throw new Error('Day-0 Hugging Face fallback is now enabled, but recording the audit log failed: disk full')
      }
      liveHf = { supported: true, hfFallbackEnabled: false, active: false }
      return { ...liveHf }
    },
  }
  const { HfFallbackSection } = load('src/components/settings/HfFallbackSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../../shared/hf-fallback': hfFallback,
    '../../lib/ipc': { api },
    '../../lib/engine': { useEngine: () => ({ snapshot: { status: { hfFallback: liveHf } } }) },
    '../ui': { Toggle: 'toggle' },
    './shared': { Section: 'section' },
  })
  const render = () => hooks.render(() => HfFallbackSection())
  const toggle = () => {
    const node = find(render(), (entry) => entry.type === 'toggle')
    assert.ok(node)
    return node
  }

  render()
  hooks.flush()
  await settle()
  assert.equal(toggle().props.checked, false)

  // Trigger enable -> audit failure starts slow catch-path reconcile at liveRev = 1.
  toggle().props.onChange(true)
  await settle()
  assert.equal(getCount, 2, 'catch path started engineHfFallback reconcile')

  // Newer live status push arrives while slow catch-path reconcile is still in flight.
  liveHf = { supported: true, hfFallbackEnabled: true, active: true }
  render()
  hooks.flush()
  assert.equal(toggle().props.checked, true)

  // Slow catch-path reconcile resolves with stale off; monotonic liveRev drops it.
  slowReconcile.resolve({ supported: true, hfFallbackEnabled: false, active: false })
  await settle()
  assert.equal(toggle().props.checked, true, 'slow catch-path reconcile never overwrites newer live status')
  assert.match(text(render()), /In force in the loaded engine \(--hf-fallback\)/)
  assert.match(text(render()), /recording the audit log failed: disk full/)

  // Subsequent disable works cleanly.
  toggle().props.onChange(false)
  await settle()
  assert.deepEqual(calls, [true, false])
  assert.equal(toggle().props.checked, false)
  assert.match(text(render()), /Off by default/)
  hooks.cleanup()
}

async function runUnsupportedEngineState() {
  const hooks = harness()
  const api = {
    engineHfFallback: async () => ({ supported: false, hfFallbackEnabled: false, active: false }),
    engineSetHfFallback: async () => { throw new Error('must not be called') },
  }
  const { HfFallbackSection } = load('src/components/settings/HfFallbackSection.tsx', {
    react: hooks.hooks,
    'react/jsx-runtime': jsx,
    '../../../shared/hf-fallback': hfFallback,
    '../../lib/ipc': { api },
    '../../lib/engine': { useEngine: () => ({ snapshot: null }) },
    '../ui': { Toggle: 'toggle' },
    './shared': { Section: 'section' },
  })
  const render = () => hooks.render(() => HfFallbackSection())
  render()
  hooks.flush()
  await settle()
  const toggle = find(render(), (entry) => entry.type === 'toggle')
  assert.ok(toggle)
  assert.equal(toggle.props.checked, false)
  assert.equal(toggle.props.disabled, true, 'toggle is disabled when engine does not advertise --hf-fallback')
  assert.match(text(render()), /does not offer Day-0 Hugging Face fallback yet/)
  hooks.cleanup()
}

await runSupportedToggleFlow()
await runAuditFailureReconcilesViaGetAndAllowsDisable()
await runAuditAndRereadFailureFallsBackToLiveEngineStatus()
await runSlowInitialGetterDoesNotOverwriteNewerLivePushOrABACycle()
await runSlowCatchReconcileDoesNotOverwriteNewerLivePush()
await runUnsupportedEngineState()
console.log('HfFallbackSection toggle, persistence, audit-reconcile, live-rev race, and unsupported tests passed.')
