// Run: jiti electron/main/host/loop-host.verify-sandbox.test.ts
import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, rmSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { loopVerifyRunner, sandboxedVerifyCommand, type LoopCommandRunner } from './loop-host'

assert.equal(loopVerifyRunner(), sandboxedVerifyCommand, 'loop verify commands default to the sandboxed runner')
const fake: LoopCommandRunner = async () => ({ code: 0, stdout: '', stderr: '' })
assert.equal(loopVerifyRunner(fake), fake, 'tests can still inject a runner')

const savedOptIn = process.env.VONTRA_ALLOW_UNSANDBOXED_COMMANDS
delete process.env.VONTRA_ALLOW_UNSANDBOXED_COMMANDS
const root = mkdtempSync(path.join(os.tmpdir(), 'loop-verify-sandbox-'))
try {
  const work = path.join(root, 'work')
  mkdirSync(work)
  const marker = path.join(root, 'outside-marker')
  const result = await loopVerifyRunner()(`touch ${JSON.stringify(marker)}`, work)
  assert.equal(existsSync(marker), false, 'a verify command cannot write outside the workspace')
  // Hosts without a usable sandbox refuse instead of running the command unsandboxed.
  if (result.code === 126) assert.match(result.stderr, /sandbox/i)
} finally {
  rmSync(root, { recursive: true, force: true })
  if (savedOptIn === undefined) delete process.env.VONTRA_ALLOW_UNSANDBOXED_COMMANDS
  else process.env.VONTRA_ALLOW_UNSANDBOXED_COMMANDS = savedOptIn
}
console.log('loop verify commands run sandboxed or are refused')
