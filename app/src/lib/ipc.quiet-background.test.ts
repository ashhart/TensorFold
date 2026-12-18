// Run: jiti src/lib/ipc.quiet-background.test.ts
import assert from 'node:assert/strict'

// A paired session rejects calls it cannot serve; spine catch-up and terminal warm-up already catch quietly.
const notices: string[] = []
const refuse = (what: string) => () => Promise.reject(new Error(`${what} isn't available from a paired session — do this on the host.`))
const target = globalThis as unknown as Record<string, unknown>
target.window = target
target.dispatchEvent = (event: Event) => { notices.push(String((event as CustomEvent).detail)); return true }
target.tensorfoldStudio = {
  platform: 'web-remote',
  spineReadSince: refuse('spineReadSince'),
  spineAdvanceCursor: refuse('spineAdvanceCursor'),
  restorableTerminals: refuse('restorableTerminals'),
  saveSettings: refuse('saveSettings'),
}

const { api } = await import('./ipc')
await api.spineReadSince({ since: 0, limit: 500 }).catch(() => {})
await api.spineAdvanceCursor({ projector: 'ui', sequence: 12 }).catch(() => {})
await api.restorableTerminals('p1').catch(() => {})
assert.deepEqual(notices, [], 'boot-time background reads raise no error toast')

// A user action still reports its failure.
await api.saveSettings({} as never).catch(() => {})
assert.deepEqual(notices, ["saveSettings isn't available from a paired session — do this on the host."])

console.log('ipc: spine catch-up and terminal restore failures stay quiet; user actions still report')
