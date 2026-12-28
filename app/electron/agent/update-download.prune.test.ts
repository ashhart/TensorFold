// Run: jiti electron/agent/update-download.prune.test.ts
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { downloadVerifiedUpdate } from './update-download'

const bytes = Buffer.from('verified update artifact')
const checksum = { algorithm: 'sha256' as const, value: createHash('sha256').update(bytes).digest('hex') }
const lookup = async () => [{ address: '198.18.0.1', family: 4 }]
const download = (root: string, body: Buffer = bytes) => downloadVerifiedUpdate({
  downloadUrl: 'https://download.example/TensorFold-Studio.dmg', checksum, manifestSignatureVerified: true, downloadRoot: root,
}, { lookup, fetchImpl: (async () => new Response(new Uint8Array(body), { status: 200 })) as typeof fetch })

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'vontra-update-prune-test-'))
const outside = await fs.mkdtemp(path.join(os.tmpdir(), 'vontra-update-prune-outside-'))
try {
  const first = await download(root)
  const stalePartial = path.join(root, 'vontra-update-stale')
  await fs.mkdir(stalePartial)
  await fs.writeFile(path.join(stalePartial, '.TensorFold-Studio.dmg.old.part'), 'partial')
  await fs.writeFile(path.join(root, 'ready.json'), '{}')
  await fs.writeFile(path.join(outside, 'keep.txt'), 'outside')
  await fs.symlink(outside, path.join(root, 'vontra-update-link'))

  // A failed download leaves earlier verified artifacts alone.
  await assert.rejects(() => download(root, Buffer.from('tampered')), /SHA-256 mismatch/)
  assert.ok(await fs.stat(first.path), 'a failed download does not prune the earlier verified artifact')

  const second = await download(root)
  assert.notEqual(path.dirname(second.path), path.dirname(first.path))
  const left = (await fs.readdir(root)).sort()
  assert.deepEqual(left, [path.basename(path.dirname(second.path)), 'ready.json', 'vontra-update-link'].sort(), 'superseded downloads and partial files are pruned')
  assert.equal(await fs.readFile(path.join(outside, 'keep.txt'), 'utf8'), 'outside', 'a symlinked entry is never followed')
  assert.equal(await fs.readFile(second.path, 'utf8'), bytes.toString())
} finally {
  await fs.rm(root, { recursive: true, force: true })
  await fs.rm(outside, { recursive: true, force: true })
}
console.log('stale update downloads are pruned after a newer artifact verifies')
