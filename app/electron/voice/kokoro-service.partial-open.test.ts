import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { KokoroService } from './kokoro-service'
import { KOKORO_REVISION, type KokoroAsset } from './kokoro-catalog'

const temp = await mkdtemp(path.join(os.tmpdir(), 'tensorfold-kokoro-partial-'))
try {
  const payload = Buffer.from('{"model_type":"style_text_to_speech_2"}')
  const assets: KokoroAsset[] = [{ path: 'config.json', bytes: payload.length, sha256: createHash('sha256').update(payload).digest('hex'), url: 'https://speech.example.test/0' }]
  const root = path.join(temp, 'managed')
  const partial = path.join(root, KOKORO_REVISION, 'config.json.part')
  let cancelled = 0
  const body = () => new ReadableStream<Uint8Array>({ pull() {}, cancel() { cancelled++ } })
  const service = new KokoroService({
    root, workerFile: 'unused-worker.js', assets,
    fetchImpl: (async () => {
      await writeFile(partial, 'another writer')
      return new Response(body(), { headers: { 'content-length': String(payload.length) } })
    }) as typeof fetch,
  })
  const status = await service.install()
  assert.equal(status.state, 'error')
  assert.equal(status.installed, false)
  assert.equal(cancelled, 1, 'a download whose partial file cannot be created releases its response body')
  await assert.rejects(readFile(partial), /ENOENT/)

  const working = new KokoroService({
    root, workerFile: 'unused-worker.js', assets,
    fetchImpl: (async () => new Response(new Uint8Array(payload), { headers: { 'content-length': String(payload.length) } })) as typeof fetch,
  })
  assert.equal((await working.install()).installed, true, 'the next install still downloads normally')
  console.log('PASS kokoro download: a refused partial file cancels the response body')
} finally {
  await rm(temp, { recursive: true, force: true })
}
