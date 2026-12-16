import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { NodeEngineAdapter } from './native-adapter'
import type { NodeAdmissionInput } from './types'
import { model } from './testing/fixture'

const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-native-token-cleanup-'))), cacheDir = path.join(root, 'cache')
const config = { schema: 1 as const, dataDir: root, host: '127.0.0.1', port: 0, enginePath: '/synthetic/approved/tensorfold-native', cacheDir }
const flags = ['--host', '--port', '--name', '--api-key-file', '--context', '--max-tokens', '--temperature', '--parallel', '--prompt-cache-gib', '--no-thinking', '--no-update-check', '--dashboard']
const capabilities = { schema: 1, engine: 'zig', version: '1.0.12', backends: [process.platform === 'darwin' ? 'metal' : 'cuda'], families: { qwen3_5: ['mlx-q4g64'] }, serve: { flags: Object.fromEntries(flags.map(flag => [flag, {}])) } }
const info = 'context: 8192\nweights: 0.00 GiB (128 bytes)\nmemory floor: 2.00 GiB (weights plus a 2.00 GiB runtime margin)\n'
let factoryFailure: Error | null = null, launches = 0
const adapter = new NodeEngineAdapter({ config, passiveSysfsRoot: false, platform: process.platform as 'darwin' | 'linux', arch: process.arch as 'arm64' | 'x64', memory: () => ({ total: 16 * 1024 ** 3, free: 12 * 1024 ** 3 }),
  runCli: async args => ({ code: 0, stdout: args[0] === 'capabilities' ? JSON.stringify(capabilities) : info, stderr: '' }),
  sessionFactory: (_binary, _args, _env, alias, _key, keyFile) => {
    launches++
    if (factoryFailure) throw factoryFailure
    return { model: alias, alive: () => true, ready: async () => {}, request: async () => { throw new Error('No inference in this test') }, stop: async () => { await fs.unlink(keyFile).catch(() => {}) } }
  },
})
const input = { expectedNodeId: 'synthetic-node', role: 'headless', model, profileId: 'single-native', generation: { contextTokens: 4096, maxOutputTokens: 64, temperature: 0 }, transport: 'tcp', rank: 0, worldSize: 1, links: [] } as NodeAdmissionInput
const start = (deploymentId: string) => adapter.start({ ...input, deploymentId, commandId: `${deploymentId}-command` }, new AbortController().signal, async () => {})
const tokens = async () => (await fs.readdir(root)).filter(name => name.startsWith('.engine-'))
const originalOpen = fs.open
try {
  const directory = path.join(cacheDir, 'models--Example--Small', 'snapshots', model.revision)
  await fs.mkdir(directory, { recursive: true })
  await fs.writeFile(path.join(directory, 'config.json'), JSON.stringify({ model_type: 'qwen3_5', quantization: { bits: 4, group_size: 64 }, max_position_embeddings: 8192 }))
  await fs.writeFile(path.join(directory, 'tokenizer.json'), '{}'); await fs.writeFile(path.join(directory, 'model.safetensors'), Buffer.alloc(128))
  fs.open = (async (...args: Parameters<typeof originalOpen>) => {
    const handle = await originalOpen(...args)
    if (!String(args[0]).includes('.engine-')) return handle
    return Object.assign(Object.create(handle), { writeFile: async () => { throw new Error('Synthetic token write failure') }, close: () => handle.close() })
  }) as typeof fs.open
  await assert.rejects(start('write-failure'), /token write failure/)
  fs.open = originalOpen
  assert.deepEqual(await tokens(), [], 'A failed credential write removes the partial token file')
  factoryFailure = new Error('Synthetic spawn failure')
  await assert.rejects(start('factory-failure'), /spawn failure/)
  assert.equal(launches, 1)
  assert.deepEqual(await tokens(), [], 'A session that never existed cannot keep the credential')
  factoryFailure = null
  const session = await start('healthy')
  assert.equal((await tokens()).length, 1, 'A started session keeps its credential until it stops')
  await session.stop()
  assert.deepEqual(await tokens(), [])
  console.log('PASS native start removes its engine token when the write or session creation fails')
} finally { fs.open = originalOpen; await fs.rm(root, { recursive: true, force: true }) }
