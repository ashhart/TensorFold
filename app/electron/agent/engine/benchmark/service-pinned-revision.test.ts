import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { promises as fs } from 'node:fs'
import path from 'node:path'
import { makeHarness, seedModel } from '../test-fixtures/harness'

const h = await makeHarness()
process.env.VONTRA_HOME = h.root
process.env.VONTRA_SECRET_KEY_BASE64 = Buffer.alloc(32, 29).toString('base64')
const { EngineService } = await import('../service')
const model = 'mlx-community/Qwen3.5-2B-MLX-4bit'
await seedModel(h.hub, model)
const repo = path.join(h.hub, 'models--mlx-community--Qwen3.5-2B-MLX-4bit')
const pinned = 'a'.repeat(40)
const moved = 'b'.repeat(40)
await fs.cp(path.join(repo, 'snapshots', pinned), path.join(repo, 'snapshots', moved), { recursive: true, verbatimSymlinks: true })
await fs.writeFile(path.join(repo, 'snapshots', moved, 'config.json'), JSON.stringify({ model_type: 'qwen3_5', quantization: { bits: 4, group_size: 32 }, max_position_embeddings: 65536 }))
await fs.writeFile(path.join(repo, 'refs', 'main'), moved)
const registry = path.join(h.root, 'engine', 'model-revisions.json')
await fs.mkdir(path.dirname(registry), { recursive: true })
await fs.writeFile(registry, JSON.stringify({ version: 1, revisions: { [model]: pinned } }))
const configSha = async (sha: string) => createHash('sha256').update(await fs.readFile(path.join(repo, 'snapshots', sha, 'config.json'))).digest('hex')
const binary = { command: process.execPath, args: [path.join(__dirname, 'fake-benchmark.mjs'), 'scenario:complete'] }
const service = new EngineService({ binaryPath: '/synthetic/configured-binary', binary, appHome: h.root, childEnv: h.env, totalMemoryBytes: 32 * 1024 ** 3, pollMs: 10, emit() {} })
const bench = async (id: string) => { await service.startBenchmark({ id, model }); await service.settleBenchmarks(id); return service.benchmarkStatus(id) }
try {
  await service.status()
  await service.load(model)
  const result = await bench('benchmark_pinned_revision_a')
  assert.equal(result?.error, null, 'the pinned checkpoint the app runs is benchmarked and its receipt accepted')
  assert.equal(result?.state, 'complete')
  assert.equal(result?.receiptAvailable, true)
  assert.equal(result?.metadata?.model.revision, pinned, 'the launched process resolves the pinned snapshot, not the moved refs/main')
  assert.equal(result?.metadata?.model.config_sha256, await configSha(pinned))
  const receipt = await service.benchmarkReceiptForExport('benchmark_pinned_revision_a')
  assert.deepEqual([receipt.model.repo_id, receipt.model.local, receipt.model.revision], [model, false, pinned])
  assert.equal((await fs.readFile(path.join(repo, 'refs', 'main'), 'utf8')).trim(), moved, 'the shared cache refs are not edited')
  assert.deepEqual((await fs.readdir(path.join(h.root, 'benchmarks'))).filter(name => name.startsWith('.run-')), [])
  assert.equal(service.supervisor.status().model, model)
  await fs.rm(registry)
  const unpinned = await bench('benchmark_pinned_revision_b')
  assert.equal(unpinned?.state, 'complete')
  assert.equal(unpinned?.metadata?.model.revision, moved, 'without a pinned revision the cached refs/main is benchmarked')
  assert.equal(unpinned?.metadata?.model.config_sha256, await configSha(moved))
  await service.prepareToQuit()
} finally { service.shutdown(); await h.cleanup() }
console.log('Pinned benchmark revision: launched checkpoint and accepted receipt both use the app-pinned snapshot')
