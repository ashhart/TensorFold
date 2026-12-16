import assert from 'node:assert/strict'
import { harness, load, settle } from '../reading/reading-test-harness'

type Deferred = { resolve: (value: unknown) => void; reject: (error: unknown) => void }
const sections = {
  email: { sync: 'syncEmail', result: { sources: [], syncedAt: 200, messages: 0 } },
  slack: { sync: 'syncSlack', result: { sources: [], syncedAt: 200, messages: 0 } },
  documents: { sync: 'syncDocuments', result: { sources: [], syncedAt: 200, documents: [] } },
  browser: { sync: 'syncBrowser', result: { sources: [], syncedAt: 200, items: [] } },
} as const
const timers = { setTimeout: Object.getOwnPropertyDescriptor(globalThis, 'setTimeout')!, clearTimeout: Object.getOwnPropertyDescriptor(globalThis, 'clearTimeout')! }
const scheduled: unknown[] = []

function mount() {
  const hooks = harness(), commits: any[] = [], deferred: Record<string, Deferred> = {}
  const api: Record<string, unknown> = {}
  for (const { sync } of Object.values(sections)) api[sync] = () => new Promise((resolve, reject) => { deferred[sync] = { resolve, reject } })
  const { useConnectorSources } = load('src/components/settings/useConnectorSources.ts', {
    react: hooks.hooks, '../../lib/ipc': { api },
    '../../lib/connector-status': { formatSyncSummary: (sources: number, count: number, noun: string) => `${sources} ${count} ${noun}` },
  })
  const section = { sources: [], lastSyncAt: null }
  let draft: any = { theme: 'light', marker: 'old', email: { ...section, maxMessages: 20 }, slack: { ...section }, documents: { ...section }, browser: { ...section } }
  const deps = () => ({ draft, commit: (next: any) => { commits.push(next); draft = next }, editDraft: () => {}, setDraft: () => {}, patch: () => {} })
  const render = () => hooks.render(() => useConnectorSources(deps()))
  const edit = (patch: Record<string, unknown>) => { draft = { ...draft, ...patch }; return render() }
  return { hooks, commits, deferred, render, edit }
}

Object.defineProperty(globalThis, 'setTimeout', { configurable: true, writable: true, value: (callback: unknown) => { scheduled.push(callback); return scheduled.length } })
Object.defineProperty(globalThis, 'clearTimeout', { configurable: true, writable: true, value: () => {} })
try {
  for (const [key, { sync, result }] of Object.entries(sections)) {
    const hook = mount()
    const started = hook.render()[sync]()
    hook.edit({ theme: 'dark', marker: 'typed while waiting' })
    hook.deferred[sync].resolve(result)
    await started; await settle()
    assert.equal(hook.commits.length, 1, `${sync} commits once`)
    assert.equal(hook.commits[0].theme, 'dark', `${sync} keeps the theme chosen while it was waiting`)
    assert.equal(hook.commits[0].marker, 'typed while waiting')
    assert.deepEqual(hook.commits[0][key].sources, [])
    assert.equal(hook.commits[0][key].lastSyncAt, 200)
    if (key === 'email') assert.equal(hook.commits[0].email.maxMessages, 20)
    hook.hooks.cleanup()
  }

  const nested = mount()
  const nestedSync = nested.render().syncEmail()
  nested.edit({ email: { sources: [], maxMessages: 50, lastSyncAt: null } })
  nested.deferred.syncEmail.resolve(sections.email.result)
  await nestedSync
  assert.equal(nested.commits[0].email.maxMessages, 50, 'A connector setting changed while waiting survives its own sync')
  assert.equal(nested.commits[0].email.lastSyncAt, 200)

  const quiet = mount()
  const quietSync = quiet.render().syncEmail()
  quiet.deferred.syncEmail.resolve(sections.email.result)
  await quietSync
  assert.equal(quiet.commits.length, 1)
  assert.equal(quiet.commits[0].theme, 'light')
  assert.equal(quiet.commits[0].marker, 'old')
  assert.equal(quiet.commits[0].email.lastSyncAt, 200)

  const both = mount()
  const handlers = both.render()
  const first = handlers.syncEmail(), second = handlers.syncSlack()
  both.deferred.syncEmail.resolve(sections.email.result)
  both.deferred.syncSlack.resolve({ ...sections.slack.result, syncedAt: 300 })
  await first; await second
  assert.equal(both.commits.length, 2)
  assert.equal(both.commits[1].email.lastSyncAt, 200, 'Two results landing before a re-render keep each other')
  assert.equal(both.commits[1].slack.lastSyncAt, 300)

  const refused = mount()
  const refusedSync = refused.render().syncEmail()
  refused.edit({ theme: 'dark', marker: 'typed while waiting' })
  refused.deferred.syncEmail.reject(new Error('Synthetic sync refusal'))
  await assert.rejects(refusedSync, /Synthetic sync refusal/)
  assert.equal(refused.commits.length, 0)
} finally {
  Object.defineProperty(globalThis, 'setTimeout', timers.setTimeout)
  Object.defineProperty(globalThis, 'clearTimeout', timers.clearTimeout)
}
console.log('Connector results merge into the newest settings draft instead of the render that started them')
