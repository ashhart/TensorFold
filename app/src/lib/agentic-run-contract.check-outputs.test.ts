// Run: jiti src/lib/agentic-run-contract.check-outputs.test.ts
import assert from 'node:assert/strict'
import { buildAgenticRunContract } from './agentic-run-contract'
import type { Thread, TimelineItem } from './types'

const now = 1_700_000_000_000
const edit: TimelineItem = { id: 'edit', kind: 'tool', tool: 'edit_file', path: 'src/a.ts', state: 'ok', createdAt: now + 1 }
const run = (id: string, command: string, changedPaths: string[], state: TimelineItem['state'] = 'ok'): TimelineItem =>
  ({ id, kind: 'tool', tool: 'run_command', command, state, changedPaths, createdAt: now + 2 })

// The Details panel derives the receipt itself once the run has settled to "idle".
const verdict = (...items: TimelineItem[]) => {
  const thread: Thread = {
    id: 'thread-1', title: 'Fix parser', kind: 'task', projectId: 'project-1', cwd: '/srv/repo', providerId: null, model: null,
    createdAt: now, updatedAt: now + 10, status: 'idle', apiMessages: [], timeline: [{ id: 'u1', kind: 'user', text: 'Fix it.', createdAt: now }, ...items],
  }
  return buildAgenticRunContract({ thread, git: { isRepo: true, branch: 'main', files: [] } as never, status: 'idle' }).receipt.verdict
}

// A check whose only writes are its generated outputs verifies the edit before it, as the host receipt says.
assert.equal(verdict(edit, run('build', 'npm run build', ['dist/a.js', 'dist/a.js.map'])), 'verified', 'a build that writes dist/ verifies the edit')
assert.equal(verdict(edit, run('cov', 'npx vitest run --coverage', ['coverage/lcov.info'])), 'verified')
assert.equal(verdict(edit, run('e2e', 'npx playwright test && npm test', ['test-results/a/trace.zip', 'playwright-report/index.html'])), 'verified')
assert.equal(verdict(edit, run('tsc', 'tsc -b', ['packages/core/dist/index.js', 'tsconfig.tsbuildinfo'])), 'verified')
assert.equal(verdict(edit, run('win-build', 'npm run build', ['packages\\core\\dist\\index.js'])), 'verified')

// Source writes, rewriting checks, non-checks, failures and later edits still need a fresh check.
assert.equal(verdict(edit, run('fmt', 'npm run lint -- --fix', ['src/a.ts'])), 'unverified', 'a check that rewrites source is not fresh evidence')
assert.equal(verdict(edit, run('fix', 'npx eslint dist/a.js --fix', ['dist/a.js'])), 'unverified')
assert.equal(verdict(edit, run('write', 'npm run build -- --write', ['dist/a.js'])), 'unverified')
assert.equal(verdict(edit, run('add', 'npm install -D vitest', ['package.json', 'package-lock.json'])), 'unverified')
assert.equal(verdict(edit, run('gen', 'node scripts/gen.mjs', ['dist/a.js'])), 'unverified', 'a non-check writing outputs is not verification')
assert.equal(verdict(edit, run('mixed', 'npm run build', ['dist/a.js', 'src/config.ts'])), 'unverified')
assert.equal(verdict(edit, run('up', 'npm run build', ['dist/../src/a.js'])), 'unverified')
assert.equal(verdict(edit, run('out', 'npm run build', ['out/a.js'])), 'unverified')
assert.equal(verdict(edit, run('build', 'npm run build', ['dist/a.js']), { ...edit, id: 'edit-2', createdAt: now + 3 }), 'unverified', 'an edit after the build')
assert.equal(verdict(edit, run('fail', 'npm run build', ['dist/a.js'], 'error')), 'failed')
assert.equal(verdict(edit, run('fix', 'npm run lint -- --fix', ['src/a.ts']), run('verify', 'npm run typecheck', [])), 'verified')

console.log('agentic-run-contract: a check that writes only its generated outputs still verifies the run')
