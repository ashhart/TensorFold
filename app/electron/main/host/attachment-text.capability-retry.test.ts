import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import os from 'node:os'
import path from 'node:path'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { ATTACHMENT_TEXT_MAX_BYTES, createAttachmentTextService } from './attachment-text'

const root = await mkdtemp(path.join(os.tmpdir(), 'tensorfold-attachment-capability-'))
try {
  // The first capability probe hangs (a slow cold start); every later probe answers normally.
  const fixture = path.join(root, 'helper.cjs')
  await writeFile(fixture, `
const args = process.argv.slice(2);
if (args.includes('hang')) { setInterval(() => {}, 1000); }
else if (args.includes('--attachment-text-capability')) { console.log(JSON.stringify({available:true,method:'apple-vision',maxBytes:${ATTACHMENT_TEXT_MAX_BYTES},maxPages:8})); }
`)
  let probes = 0
  const service = createAttachmentTextService({ helperPath: () => process.execPath, platform: 'darwin', darwinRelease: '25.0.0', timeoutMs: 200, spawn: (_file, args, options) => {
    probes++
    return spawn(process.execPath, [fixture, ...args, ...(probes === 1 ? ['hang'] : [])], options)
  } })

  const first = await service.getCapability()
  assert.equal(first.available, false)
  const second = await service.getCapability()
  assert.equal(second.available, true, 'a timed-out first probe does not disable extraction until restart')
  assert.equal(probes, 2)

  // A successful answer is still cached.
  assert.equal((await service.getCapability()).available, true)
  assert.equal(probes, 2)
  service.shutdown()
} finally { await rm(root, { recursive: true, force: true }) }

console.log('PASS attachment text: a failed capability probe is retried, a successful one is cached')
