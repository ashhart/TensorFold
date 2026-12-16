import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { ModelRevisions } from '../model-revisions'
import { checkBenchmarkModel } from './model-check'
import { BENCHMARK_ENGINE_VERSION } from './version'

const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'benchmark-pinned-')))
const hub = path.join(root, 'hub')
const repo = path.join(hub, 'models--tfq--tiny')
const pinned = 'a'.repeat(40)
const moved = 'b'.repeat(40)
for (const sha of [pinned, moved]) {
  await fs.mkdir(path.join(repo, 'snapshots', sha), { recursive: true })
  await fs.writeFile(path.join(repo, 'snapshots', sha, 'config.json'), `{"revision":"${sha}"}`)
  await fs.writeFile(path.join(repo, 'snapshots', sha, 'model.safetensors'), 'weights')
}
await fs.mkdir(path.join(repo, 'refs'))
await fs.writeFile(path.join(repo, 'refs', 'main'), `${moved}\n`)
await fs.mkdir(path.join(root, 'app', 'engine'), { recursive: true })
await fs.writeFile(path.join(root, 'app', 'engine', 'model-revisions.json'), JSON.stringify({ version: 1, revisions: { 'tfq/tiny': pinned } }))
const revisions = new ModelRevisions(path.join(root, 'app'), () => hub)
const installed = {
  list: async () => [{ repo: 'tfq/tiny', fitsMemory: true, source: 'download' }],
  argument: async (model: string) => await revisions.selected(model) ?? model,
  info: async () => ({}),
}

try {
  const checked = await checkBenchmarkModel({ installed: installed as any, revisions, hub: () => hub, status: async () => ({ version: BENCHMARK_ENGINE_VERSION }) }, 'tfq/tiny')
  assert.equal(checked.revision, pinned, 'the benchmark checks the revision the app launches, not the moved refs/main')
  assert.equal(checked.configSha256, createHash('sha256').update(`{"revision":"${pinned}"}`).digest('hex'))
  await fs.rm(path.join(root, 'app', 'engine', 'model-revisions.json'))
  const unpinned = await checkBenchmarkModel({ installed: installed as any, revisions, hub: () => hub, status: async () => ({ version: BENCHMARK_ENGINE_VERSION }) }, 'tfq/tiny')
  assert.equal(unpinned.revision, moved, 'without a pinned revision the cached refs/main is used')
} finally {
  await fs.rm(root, { recursive: true, force: true })
}
