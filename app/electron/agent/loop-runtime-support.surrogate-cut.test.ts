import assert from 'node:assert/strict'
import { phaseResultFromTimeline } from './loop-runtime-support'
import { createLoopRuntime } from './loop-runtime'
import type { RunContract } from './loop-types'

const contract: RunContract = {
  source: 'solo', goal: 'reverse stdin CLI', deliverables: ['cli.ts'], acceptanceCriteria: ['reverses'],
  verificationCommands: [], forbiddenShortcuts: [], requiredEvidence: [], interruptPolicy: [], autonomy: 'medium', maxCycles: 2,
}
const loneSurrogate = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/
const summaryOf = (text: string) => phaseResultFromTimeline('dev', [{ kind: 'tool', tool: 'edit_file', state: 'ok' }, { kind: 'assistant', text }]).summary

// The emoji starts at unit 499, so a plain 500-unit cut keeps only its high surrogate.
const split = summaryOf(`  ${'a'.repeat(499)}🙂 tests pass`)
assert.doesNotMatch(split, loneSurrogate, 'the summary does not end in half an emoji')
assert.equal(split, 'a'.repeat(499))

assert.equal(summaryOf(`${'a'.repeat(498)}🙂 tests pass`), `${'a'.repeat(498)}🙂`, 'an emoji that fits whole is kept')
assert.equal(summaryOf('done 🙂'), 'done 🙂')
assert.equal(phaseResultFromTimeline('qa', []).summary, 'qa produced no summary')

let criticUser = ''
const runtime = createLoopRuntime(contract, {
  cwd: '/srv/project', workerModel: { providerId: 'local', model: 'worker' }, criticModel: { providerId: 'local', model: 'critic' },
  createRoleThread: async () => ({ id: 'role-1' }),
  runRoleThread: async () => [{ kind: 'tool', tool: 'run_command', state: 'ok' }, { kind: 'assistant', text: `${'b'.repeat(499)}🙂 done` }],
  cleanupThread: async () => {},
  runShell: async () => ({ code: 0, stdout: '', stderr: '' }),
  runCritic: async (_system, user) => { criticUser = user; return '{"passed":true,"confidence":0.9,"summary":"ok","issues":[]}' },
  checkpoint: async () => 'cp', rollback: async () => {}, emit: () => {},
})
const result = await runtime.runPhase('dev', contract, 1)
assert.equal(result.summary, 'b'.repeat(499))
await runtime.critique(contract, `[dev] ${result.summary}`)
assert.ok(criticUser.includes(`[dev] ${'b'.repeat(499)}`))
assert.doesNotMatch(criticUser, loneSurrogate, 'the critic prompt carries no lone surrogate')
console.log('PASS loop-runtime-support: phase summaries are cut off a surrogate pair')
