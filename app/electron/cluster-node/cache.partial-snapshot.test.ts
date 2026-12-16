import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { readCachedConfig } from './cache'
import { NodeEngineAdapter } from './native-adapter'
import type { NodeAdmissionInput } from './types'
import { model } from './testing/fixture'

const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-partial-snapshot-'))), cacheDir = path.join(root, 'cache')
const snapshot = path.join(cacheDir, 'models--Example--Small', 'snapshots', model.revision)
try {
  await fs.mkdir(snapshot, { recursive: true })
  await fs.writeFile(path.join(snapshot, 'tokenizer.json'), '{}')
  assert.equal(await readCachedConfig(cacheDir, model), null, 'a revision without config.json is not staged')
  await fs.symlink(path.join(cacheDir, 'models--Example--Small', 'blobs', 'missing'), path.join(snapshot, 'config.json'))
  assert.equal(await readCachedConfig(cacheDir, model), null, 'a config.json link to a blob not yet downloaded is not staged')

  const config = { schema: 1 as const, dataDir: root, host: '127.0.0.1', port: 0, enginePath: '/synthetic-root/tensorfold-native', cacheDir }
  const adapter = new NodeEngineAdapter({ config, passiveSysfsRoot: false, platform: process.platform as 'darwin' | 'linux', arch: process.arch as 'arm64' | 'x64',
    memory: () => ({ total: 16 * 1024 ** 3, free: 12 * 1024 ** 3 }),
    runCli: async (args) => {
      if (args[0] !== 'capabilities') throw new Error('Only the capabilities inspection is expected')
      return { code: 0, stderr: '', stdout: JSON.stringify({ schema: 1, engine: 'zig', version: '1.0.12', backends: [process.platform === 'darwin' ? 'metal' : 'cuda'],
        families: { qwen3_5: ['mlx-q4g64'] }, serve: { flags: Object.fromEntries(['--speed-up', '--host', '--port', '--name', '--api-key-file', '--context', '--max-tokens',
          '--temperature', '--parallel', '--prompt-cache-gib', '--no-thinking', '--no-update-check', '--dashboard'].map((flag) => [flag, {}])) } }) }
    },
    sessionFactory: () => { throw new Error('No engine session is started by this test') },
  })
  const input: NodeAdmissionInput = { expectedNodeId: 'synthetic-node', role: 'headless', model, profileId: 'single-native',
    generation: { contextTokens: 4096, maxOutputTokens: 64, temperature: 0 }, transport: 'tcp', rank: 0, worldSize: 1, links: [] }
  const admitted = await adapter.admission(input, new AbortController().signal)
  assert.equal(admitted.allowed, false)
  assert.equal(admitted.cached, false, 'a partial revision is reported as not staged, so a plan can stage it again')
  assert.match(admitted.reason, /Stage this exact immutable model revision/)
} finally {
  await fs.rm(root, { recursive: true, force: true })
}
console.log('PASS cluster-node cache: a revision with no config.json yet is reported as not staged')
