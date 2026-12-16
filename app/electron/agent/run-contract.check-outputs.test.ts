import assert from 'node:assert/strict'
import { buildAgentRunContract, buildAgentRunReceipt } from './run-contract'
import type { Thread, TimelineItem } from './types'

const now = 1_700_000_000_000
const edit: TimelineItem = { id: 'edit', kind: 'tool', tool: 'edit_file', path: 'src/a.ts', state: 'ok', createdAt: now + 1 }
const run = (id: string, command: string, changedPaths: string[], state: TimelineItem['state'] = 'ok'): TimelineItem =>
  ({ id, kind: 'tool', tool: 'run_command', command, state, changedPaths, createdAt: now + 2 })
const verdict = (...timeline: TimelineItem[]) => {
  const thread: Thread = {
    id: 'thread-1', title: 'Fix parser', kind: 'task', projectId: 'project-1', cwd: '/srv/repo',
    providerId: null, model: 'gpt-5', createdAt: now, updatedAt: now, status: 'idle', apiMessages: [], timeline,
  }
  const contract = buildAgentRunContract({ thread, runId: 'run-1', objective: 'fix', provider: null, model: 'gpt-5', approvalMode: 'suggest', createdAt: now })
  return buildAgentRunReceipt({ thread, contract, timelineStart: 0, finishedAt: now + 10 }).verdict
}

assert.equal(verdict(edit, run('build', 'npm run build', ['dist/a.js', 'dist/a.js.map'])), 'verified', 'a build that writes dist/ verifies the edit')
assert.equal(verdict(edit, run('cov', 'npx vitest run --coverage', ['coverage/lcov.info'])), 'verified')
assert.equal(verdict(edit, run('e2e', 'npx playwright test && npm test', ['test-results/a/trace.zip', 'playwright-report/index.html'])), 'verified')
assert.equal(verdict(edit, run('tsc', 'tsc -b', ['packages/core/dist/index.js', 'tsconfig.tsbuildinfo'])), 'verified')
assert.equal(verdict(edit, run('fmt', 'npm run lint -- --fix', ['src/a.ts'])), 'unverified', 'a check that rewrites source is not fresh evidence')
assert.equal(verdict(edit, run('add', 'npm install -D vitest', ['package.json', 'package-lock.json'])), 'unverified')
assert.equal(verdict(edit, run('gen', 'node scripts/gen.mjs', ['dist/a.js'])), 'unverified', 'a non-check writing outputs is not verification')
assert.equal(verdict(edit, run('build', 'npm run build', ['dist/a.js']), edit), 'unverified', 'an edit after the build still needs a new check')

for (const source of ['scripts/build/config.ts', 'build/config.ts', 'out/config.ts', 'target/lib.rs',
  'dist/config.ts', 'coverage/config.ts', 'scripts/build/config.js', 'dist/../src/a.js']) {
  assert.equal(verdict(edit, run('fix-source', 'npm run lint -- --fix', [source])), 'unverified', source)
  assert.equal(verdict(edit, run('mixed-source', 'npm run build', ['dist/a.js', source])), 'unverified', source)
}
assert.equal(verdict(edit, run('fix', 'npm run lint -- --fix', ['dist/a.js'])), 'unverified')
assert.equal(verdict(edit, run('fix', 'npx eslint dist/a.js --fix', ['dist/a.js'])), 'unverified')
assert.equal(verdict(edit, run('write', 'npm run build -- --write', ['dist/a.js'])), 'unverified')
assert.equal(verdict(edit, run('build', 'npm run build', ['packages/core/dist/config.ts'])), 'unverified')
assert.equal(verdict(edit, run('build', 'npm run build', ['scripts/dist/config.js'])), 'unverified')
assert.equal(verdict(edit, run('build', 'npm run build', ['out/a.js'])), 'unverified')
assert.equal(verdict(edit, run('win-build', 'npm run build', ['packages\\core\\dist\\index.js'])), 'verified')
assert.equal(verdict(edit, run('fix', 'npm run lint -- --fix', ['scripts/build/config.ts']),
  run('verify', 'npm run typecheck', [])), 'verified', 'a later clean check can verify rewritten source')
assert.equal(verdict(edit, { ...run('diff', 'npm run build', ['dist/a.js']),
  diff: [{ type: 'add', text: 'export const changed = true' }] }), 'unverified', 'explicit diffs still invalidate')
assert.equal(verdict(edit, run('fail', 'npm run build', ['dist/a.js'], 'error')), 'failed')
console.log('Run receipts accept narrow generated outputs and require a fresh check after source rewrites.')
