import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { EventEmitter } from 'node:events'
import { mkdtemp, rm } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import type { Worker } from 'node:worker_threads'
import { KokoroService } from './kokoro-service'

const root = await mkdtemp(path.join(os.tmpdir(), 'tensorfold-kokoro-timeout-'))
const payload = Buffer.from('fixture model')
class FakeWorker extends EventEmitter {
  messages: any[] = []; terminated = false
  postMessage(input: any) { this.messages.push(input) }
  terminate() { this.terminated = true; return Promise.resolve(0) }
}
let worker: FakeWorker | undefined
const timeoutMs = 250
const service = new KokoroService({ root, workerFile: 'fixture.js', synthesisTimeoutMs: timeoutMs,
  assets: [{ path: 'config.json', bytes: payload.length, sha256: createHash('sha256').update(payload).digest('hex'), url: 'https://model.example.test/config.json' }],
  fetchImpl: async () => new Response(payload), makeWorker: () => { worker = new FakeWorker(); return worker as unknown as Worker } })
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))
const started = async () => { while (!worker) await wait(1); return worker }
const until = async (condition: () => boolean) => { for (let i = 0; i < 400 && !condition(); i++) await wait(5) }
const wav = Buffer.alloc(48); wav.write('RIFF')
const chunk = (requestId: string, index: number) => ({ requestId, chunk: true, index, ok: true, audioBase64: wav.toString('base64') })

try {
  await service.install()

  // The consumer plays each chunk for three timeout periods; the worker answers every ack at once.
  worker = undefined
  const played: number[] = []
  let pacedResult: unknown
  const paced = service.stream({ requestId: 'paced-read', text: 'Two sentences to read. The second one follows.' }, async (_wav, index) => {
    played.push(index); await wait(timeoutMs * 3)
  }, new AbortController().signal).then((result) => (pacedResult = result))
  const pacedWorker = await started()
  pacedWorker.emit('message', chunk('paced-read', 0))
  await until(() => pacedWorker.messages.length >= 2 || pacedResult !== undefined)
  assert.equal(pacedResult, undefined, 'playback backpressure is not a synthesis timeout')
  assert.deepEqual(pacedWorker.messages[1], { requestId: 'paced-read', ack: 0 })
  pacedWorker.emit('message', chunk('paced-read', 1))
  await until(() => pacedWorker.messages.length >= 3 || pacedResult !== undefined)
  pacedWorker.emit('message', { requestId: 'paced-read', ok: true, mimeType: 'audio/wav' })
  assert.deepEqual(await paced, { requestId: 'paced-read', ok: true, mimeType: 'audio/wav' })
  assert.deepEqual(played, [0, 1])

  // A worker that never answers is still stopped after one timeout period.
  worker = undefined
  const silent = service.stream({ requestId: 'silent-read', text: 'Nothing comes back.' }, async () => undefined, new AbortController().signal)
  const silentWorker = await started()
  assert.deepEqual(await silent, { ok: false, error: 'Kokoro took too long. Try a shorter passage.' })
  assert.equal(silentWorker.terminated, true)

  // After an acknowledged chunk the worker gets a fresh period, and silence after that still times out.
  worker = undefined
  const stalled = service.stream({ requestId: 'stalled-read', text: 'One chunk, then nothing.' }, async () => undefined, new AbortController().signal)
  const stalledWorker = await started()
  stalledWorker.emit('message', chunk('stalled-read', 0))
  assert.deepEqual(await stalled, { ok: false, error: 'Kokoro took too long. Try a shorter passage.' })
  assert.deepEqual(stalledWorker.messages[1], { requestId: 'stalled-read', ack: 0 })

  // A desktop read without streaming keeps a single synthesis deadline.
  worker = undefined
  const desktop = service.synthesize({ requestId: 'desktop-read', text: 'Read this on the Mac.' })
  await started()
  assert.deepEqual(await desktop, { ok: false, error: 'Kokoro took too long. Try a shorter passage.' })
} finally { service.dispose(); await rm(root, { recursive: true, force: true }) }

console.log('Kokoro streaming pauses its synthesis timeout while the consumer plays a chunk and still stops silent workers')
