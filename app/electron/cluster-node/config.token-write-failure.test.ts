import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createOrReadTokens } from './config'

const root = await fs.realpath(await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-node-token-')))
const open = fs.open
try {
  const management = path.join(root, 'management.token')
  let failing = true
  fs.open = (async (...args: Parameters<typeof fs.open>) => {
    const handle = await open(...args)
    if (failing && args[0] === management) {
      failing = false
      handle.writeFile = async () => { throw Object.assign(new Error('synthetic disk full'), { code: 'ENOSPC' }) }
    }
    return handle
  }) as typeof fs.open
  await assert.rejects(() => createOrReadTokens(root), /synthetic disk full/)
  await assert.rejects(() => fs.lstat(management), { code: 'ENOENT' }, 'a credential whose write failed is not left behind')
  const tokens = await createOrReadTokens(root)
  assert.match(tokens.management, /^[a-f0-9]{64}$/, 'the next start creates the credential instead of refusing an empty file')
  assert.match(tokens.inference, /^[a-f0-9]{64}$/)
  assert.deepEqual(await createOrReadTokens(root), tokens, 'later starts read the same credentials')
} finally {
  fs.open = open
  await fs.rm(root, { recursive: true, force: true })
}
console.log('PASS cluster node: a credential file whose write failed is removed, so the next start can create it')
