import assert from 'node:assert/strict'
import { fileURLToPath } from 'node:url'
import { load } from '../../../src/components/reading/reading-test-harness'
import * as scheduler from '../../agent/automation-scheduler'
import type { Automation, AutomationRun, Provider } from '../../agent/types'

type Evaluate = (a: Automation, run: AutomationRun, provider: Provider | null, model: string | null, signal: AbortSignal) => Promise<{ verdict: string; reason: string } | undefined>

// Each stream double yields the scripted content chunks then a finish chunk, or throws when given an Error.
let script: string[] | Error = []
let calls = 0
async function* streamChat() {
  calls++
  if (script instanceof Error) throw script
  for (const text of script) yield { type: 'content', text }
  yield { type: 'finish', reason: 'stop' }
}

const { evaluateRunCompletion } = load(fileURLToPath(new URL('./automation-completion.ts', import.meta.url)), {
  '../../agent/automation-scheduler': scheduler,
  '../../agent/openai': { streamChat },
  '../../agent/prompt-style': { ensureTensorFoldStudioStylePrompt: (prompt: string) => prompt },
}) as { evaluateRunCompletion: Evaluate }

const policy = { type: 'ai_evaluated', version: 4, prompt: 'Assess fixture work' } as const
const automation = { id: 'fixture-automation', completionPolicy: policy } as unknown as Automation
const run = (version = 4) => ({ id: 'fixture-run', output: 'Fixture work output', permissions: { completionPolicyVersion: version } }) as unknown as AutomationRun
const provider = { id: 'fixture-provider', name: 'Fixture', apiKey: '', models: ['fixture-model'] } as unknown as Provider

async function verdictFor(chunks: string[] | Error, version = 4, target = automation): Promise<string | undefined> {
  script = chunks
  const result = await evaluateRunCompletion(target, run(version), provider, 'fixture-model', new AbortController().signal)
  return result?.verdict
}

// completion_prose_cannot_accidentally_assert_complete: a negated explanation is not a complete verdict.
assert.equal(await verdictFor(['The objective is not complete.']), 'needs_review')
for (const malformed of ['Not complete', 'complete or continue', '```\ncomplete\n```', '', 'complete.', 'continue, then complete']) {
  assert.equal(await verdictFor([malformed]), 'needs_review', JSON.stringify(malformed))
}

// Exact controls: whitespace and case are tolerated, the review alias is kept, and split chunks still accumulate.
const exact: Array<[string[], string]> = [
  [['complete'], 'complete'],
  [['continue'], 'continue'],
  [['needs_review'], 'needs_review'],
  [['  Complete\n'], 'complete'],
  [['\tCONTINUE '], 'continue'],
  [[' Needs_Review'], 'needs_review'],
  [['needs review'], 'needs_review'],
  [['Needs  Review\n'], 'needs_review'],
  [['com', 'ple', 'te'], 'complete'],
  [['con', 'tinue\n'], 'continue'],
]
for (const [chunks, expected] of exact) assert.equal(await verdictFor(chunks), expected, JSON.stringify(chunks))

// A failed evaluator call and a changed policy epoch both still require review through the real kernel.
assert.equal(await verdictFor(new Error('Synthetic evaluator failure')), 'needs_review')
assert.equal(await verdictFor(['complete'], 3), 'needs_review')
assert.match((await evaluateRunCompletion(automation, run(3), provider, 'fixture-model', new AbortController().signal))!.reason, /changed mid-run/)

// A none policy decides nothing and never calls the evaluator.
const before = calls
assert.equal(await verdictFor(['complete'], 0, { ...automation, completionPolicy: { type: 'none', version: 0 } } as Automation), undefined)
assert.equal(await verdictFor(['complete'], 0, { ...automation, completionPolicy: undefined } as Automation), undefined)
assert.equal(calls, before, 'a none policy never invokes the stream')

console.log('automation completion: only an exact evaluator verdict can mark a run complete')
