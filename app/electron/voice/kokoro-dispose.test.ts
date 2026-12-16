import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { mkdtemp, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import type { Worker } from 'node:worker_threads'
import { KokoroService } from './kokoro-service'

const root = await mkdtemp(path.join(os.tmpdir(), 'tensorfold-kokoro-dispose-'))
const payload = Buffer.from('fixture model')
const assets = [{ path: 'config.json', bytes: payload.length,
  sha256: createHash('sha256').update(payload).digest('hex'), url: 'https://model.example.test/config.json' }]
class FakeWorker extends EventEmitter {
  terminated = false
  constructor(private readonly respond: boolean) { super() }
  postMessage(input: { requestId: string }) {
    if (this.respond) queueMicrotask(() => this.emit('message', { requestId: input.requestId, ok: true }))
  }
  terminate() { this.terminated = true; return Promise.resolve(0) }
}
let spawned = 0
const services: KokoroService[] = []
function service(respond = true, onWorker: (worker: FakeWorker) => void = () => {}) {
  const instance = new KokoroService({ root, workerFile: 'fixture.js', assets,
    fetchImpl: async () => new Response(payload), makeWorker: () => {
      spawned++
      const worker = new FakeWorker(respond)
      onWorker(worker)
      return worker as unknown as Worker
    },
  })
  services.push(instance)
  return instance
}
try {
  const installer = service()
  assert.equal((await installer.install()).state, 'ready')
  assert.equal((await installer.synthesize({ requestId: 'normal-read', text: 'Normal playback.' })).ok, true)

  for (const streaming of [false, true]) {
    const instance = service()
    const before = spawned
    const input = { requestId: streaming ? 'stream-before-dispose' : 'read-before-dispose', text: 'Pending file check.' }
    const pending = streaming
      ? instance.stream(input, async () => {}, new AbortController().signal)
      : instance.synthesize(input)
    instance.dispose()
    const result = await pending
    assert.equal(result.ok, false, 'disposal must cancel synthesis still waiting for its model file check')
    assert.match(result.error || '', /cancelled/)
    assert.equal(spawned, before, 'a disposed service cannot start a worker after an asynchronous check')
    assert.equal((await instance.synthesize({ requestId: 'read-after-dispose', text: 'Late playback.' })).ok, false)
    assert.equal((await instance.stream({ requestId: 'stream-after-dispose', text: 'Late stream.' },
      async () => {}, new AbortController().signal)).ok, false)
    assert.equal(spawned, before, 'later requests cannot revive a disposed service')
    instance.dispose()
  }

  let ready!: (worker: FakeWorker) => void
  const workerReady = new Promise<FakeWorker>(resolve => { ready = resolve })
  const active = service(false, ready)
  const pending = active.synthesize({ requestId: 'active-dispose', text: 'Active playback.' })
  const worker = await workerReady
  active.dispose()
  assert.equal((await pending).ok, false, 'disposal still cancels an active worker')
  assert.equal(worker.terminated, true)
} finally {
  for (const instance of services) instance.dispose()
  await rm(root, { recursive: true, force: true })
}
console.log('PASS Kokoro disposal cancels pending checks and active playback and prevents late workers')
