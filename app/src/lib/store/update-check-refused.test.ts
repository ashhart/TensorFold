import assert from 'node:assert/strict'
import { load } from '../../components/reading/reading-test-harness'

const current = { state: 'current', currentVersion: '1.0.0', latestVersion: '1.0.0', releaseName: null, releaseNotes: null, downloadUrl: null, checksum: null, signature: null, signatureVerified: false, integrity: 'not_checked', feedUrl: 'https://updates.example.test/feed.json', checkedAt: 1, error: null }
Object.defineProperty(globalThis, 'localStorage', { configurable: true, value: { getItem: () => null, setItem() {} } })

// Mounts the real slice on a minimal store; each check waits for the test to answer it.
function mount() {
  const checks: { resolve(value: unknown): void; reject(error: Error): void }[] = []
  const api = { checkForUpdates: () => new Promise((resolve, reject) => checks.push({ resolve, reject })) }
  const { updatesSlice } = load('src/lib/store/slices/updatesSlice.ts', { '../../ipc': { api } })
  let state: any
  const set = (patch: any) => { state = { ...state, ...(typeof patch === 'function' ? patch(state) : patch) } }
  state = { ...updatesSlice(set, () => state), updateStatus: { ...current } }
  return { checks, state: () => state, push: (status: unknown) => state.applyUpdateStatus(status) }
}

// The host refuses the check (no operator role): the button must not stay on "Checking…" forever.
{
  const store = mount()
  const checking = store.state().checkForUpdates()
  assert.equal(store.state().updateStatus.state, 'checking')
  store.checks[0].reject(new Error('Synthetic operator role required to check app updates'))
  await checking
  assert.equal(store.state().updateStatus.state, 'error', 'A refused check leaves the checking state')
  assert.equal(store.state().updateStatus.error, 'Synthetic operator role required to check app updates')
  assert.equal(store.state().updateStatus.currentVersion, '1.0.0', 'The rest of the status is kept')
  const retry = store.state().checkForUpdates()
  assert.equal(store.checks.length, 2, 'The check can be retried')
  store.checks[1].resolve({ ...current, checkedAt: 2 })
  await retry
  assert.deepEqual(store.state().updateStatus, { ...current, checkedAt: 2 }, 'A later answer replaces the error')
}

// A status the host pushed while the refused call was pending is newer and is kept.
{
  const store = mount()
  const checking = store.state().checkForUpdates()
  store.push({ ...current, state: 'available', latestVersion: '1.1.0' })
  store.checks[0].reject(new Error('Synthetic IPC failure'))
  await checking
  assert.equal(store.state().updateStatus.state, 'available')
  assert.equal(store.state().updateStatus.error, null)
}

// Control: a successful check still installs the host's answer.
{
  const store = mount()
  const checking = store.state().checkForUpdates()
  store.checks[0].resolve({ ...current, state: 'available', latestVersion: '1.1.0' })
  await checking
  assert.equal(store.state().updateStatus.state, 'available')
}

console.log('update check: a refused check reports its error instead of staying in checking')
