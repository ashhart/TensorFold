import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const run = promisify(execFile)
const root = fileURLToPath(new URL('..', import.meta.url))

async function manifest(tmp, artifact, host) {
  return run(process.execPath, [
    path.join(root, 'scripts/make-update-manifest.mjs'),
    '--version', '0.2.0',
    '--artifact', artifact,
    '--download-url', `https://${host}/TensorFold-Studio-0.2.0-arm64.dmg`,
    '--out', path.join(tmp, 'update.json'),
    '--unsigned-dev',
  ], { cwd: root })
}

async function main() {
  const tmp = await mkdtemp(path.join(os.tmpdir(), 'vontra-update-manifest-mapped-'))
  try {
    const artifact = path.join(tmp, 'TensorFold-Studio-0.2.0-arm64.dmg')
    await writeFile(artifact, 'vontra artifact fixture')
    for (const host of ['[::ffff:127.0.0.1]', '[::ffff:7f00:1]', '[::ffff:c0a8:105]', '[::ffff:a00:1]', '[::ffff:a9fe:a9fe]']) {
      await assert.rejects(() => manifest(tmp, artifact, host), /download URL must use a public host/, host)
    }
    await manifest(tmp, artifact, '[::ffff:808:808]')
  } finally {
    await rm(tmp, { recursive: true, force: true })
  }
  console.log('update manifest refuses IPv4-mapped IPv6 loopback and private hosts')
}

void main()
