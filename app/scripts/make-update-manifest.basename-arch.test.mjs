import assert from 'node:assert/strict'
import { execFile } from 'node:child_process'
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const run = promisify(execFile)
const script = fileURLToPath(new URL('./make-update-manifest.mjs', import.meta.url))
const tmp = await mkdtemp(path.join(os.tmpdir(), 'manifest-architecture-'))
try {
  for (const [directory, suffix, expected] of [
    ['arm64-staging', 'x64', 'x64'],
    ['x64-staging', 'arm64', 'arm64'],
    ['arm64-staging', 'x86_64', 'x64'],
    ['x64-staging', 'aarch64', 'arm64'],
    ['arm64-staging', 'universal', 'universal'],
  ]) {
    const folder = path.join(tmp, directory)
    await mkdir(folder, { recursive: true })
    const artifact = path.join(folder, `Studio-1.0.0-${suffix}.dmg`)
    const zip = path.join(folder, `Studio-1.0.0-${suffix}.zip`)
    const out = path.join(tmp, 'update.json')
    await writeFile(artifact, 'installer fixture')
    await writeFile(zip, 'update fixture')
    await run(process.execPath, [script, '--version', '1.0.0', '--artifact', artifact,
      '--download-url', 'https://example.com/studio.dmg', '--update-zip', zip,
      '--update-zip-url', 'https://example.com/studio.zip', '--out', out, '--unsigned-dev'])
    const manifest = JSON.parse(await readFile(out, 'utf8'))
    assert.equal(manifest.latest.assets[0].arch, expected, `${directory}/${path.basename(artifact)}`)
    assert.equal(manifest.latest.assets[1].arch, expected)
    assert.equal(manifest.latest.automaticUpdate.arch, expected)
  }
} finally {
  await rm(tmp, { recursive: true, force: true })
}
console.log('PASS update architecture follows artifact basenames for installers and ZIPs')
