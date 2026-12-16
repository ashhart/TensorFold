import assert from 'node:assert/strict'
import { createLoopRuntime } from './loop-runtime'
import type { RunContract } from './loop-types'

const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const contract: RunContract = {
  source: 'solo', goal: 'reverse stdin CLI', deliverables: ['cli.ts'], acceptanceCriteria: ['reverses'],
  verificationCommands: ['npm test', 'npm run lint'], forbiddenShortcuts: [], requiredEvidence: [], interruptPolicy: [],
  autonomy: 'medium', maxCycles: 2,
}
const outputs: Record<string, { code: number; stdout: string; stderr: string }> = {}
let criticUser = ''
const runtime = createLoopRuntime(contract, {
  cwd: '/srv/project', workerModel: { providerId: 'local', model: 'worker' }, criticModel: { providerId: 'local', model: 'critic' },
  createRoleThread: async () => ({ id: 'role-1' }), runRoleThread: async () => [], cleanupThread: async () => {},
  runShell: async (_cwd, command) => outputs[command],
  runCritic: async (_system, user) => { criticUser = user; return '{"passed":true,"confidence":0.9,"summary":"ok","issues":[]}' },
  checkpoint: async () => 'cp', rollback: async () => {}, emit: () => {},
})

// A plain 3,000-unit tail starts on the emoji's low half: 1,999 stdout units and 1,000 stderr units follow it.
outputs['npm test'] = { code: 0, stdout: `header 🎉${'a'.repeat(1_999)}`, stderr: 'b'.repeat(1_000) }
outputs['npm run lint'] = { code: 1, stdout: 'lint ', stderr: 'failed 🎉' }
const verified = await runtime.runVerification(contract)
assert.doesNotMatch(verified, loneSurrogate, 'the verification tail does not start with half an emoji')
assert.equal(verified, `$ npm test\n[exit 0]\n${'a'.repeat(1_999)}${'b'.repeat(1_000)}\n\n$ npm run lint\n[exit 1]\nlint failed 🎉`)
await runtime.critique(contract, `[dev] done\n\nVERIFY:\n${verified}`)
assert.ok(criticUser.includes(`[exit 0]\n${'a'.repeat(1_999)}`))
assert.doesNotMatch(criticUser, loneSurrogate, 'the critic prompt carries no lone surrogate')

outputs['npm test'] = { code: 0, stdout: `header 🎉${'a'.repeat(1_998)}`, stderr: 'b'.repeat(1_000) }
assert.ok((await runtime.runVerification(contract)).startsWith(`$ npm test\n[exit 0]\n🎉${'a'.repeat(1_998)}`), 'an emoji that fits whole is kept')
console.log('PASS loop-runtime: verification tails are cut off a surrogate pair')
