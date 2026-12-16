// Run: node electron/main/host/checkpoint-runtime.missing-ref.test.ts
import assert from 'node:assert/strict'
import { createCheckpointService } from './checkpoint-runtime.ts'
import type { GitRunner } from '../../agent/workspace-checkpoints.ts'

const timeline: any[] = [{ id: 'u1', kind: 'user' }, { id: 't1', kind: 'tool', state: 'ok', changedPaths: ['src/a.ts'] }]

function service(refExists: boolean, restoreFails = false) {
  const commands: string[] = []
  const runner: GitRunner = {
    async exec(command) {
      commands.push(command)
      if (command.includes('--is-inside-work-tree')) return { code: 0, stdout: 'true', stderr: '' }
      if (command.includes('^{commit}')) return refExists ? { code: 0, stdout: 'commit111', stderr: '' } : { code: 1, stdout: '', stderr: '' }
      if (command.includes('--show-prefix')) return { code: 0, stdout: '', stderr: '' }
      if (command.includes('--show-toplevel')) return { code: 0, stdout: '/synthetic-root/repo', stderr: '' }
      if (command.includes('git cat-file -t')) return { code: 0, stdout: 'blob\n', stderr: '' }
      if (restoreFails && command.includes(' restore ')) return { code: 1, stdout: '', stderr: 'fatal: unable to write file' }
      return { code: 0, stdout: '', stderr: '' }
    },
  }
  const svc = createCheckpointService({ resolveBackend: () => undefined, resolveCwd: async () => '/synthetic-root/repo', localRunner: runner })
  svc.recordTurn('T', 1, { apiMessages: [{ role: 'user', content: 'first' }, { role: 'assistant', content: 'A' }], timeline: [] }, 'sha1')
  return { svc, commands }
}

const target = { cwd: '/synthetic-root/repo', kind: 'task' as const, timeline }

// After Undo last deleted the turn's ref, its recorded checkpoint still reverts the conversation
const missing = service(false)
const reverted = await missing.svc.revertTurn('T', 1, target)
assert.equal(reverted.ok, true, `a deleted checkpoint ref reverts the conversation only: ${reverted.error}`)
assert.equal(reverted.conversation?.apiMessages.length, 2)
assert.match(reverted.warning ?? '', /file checkpoint is unavailable, so only the conversation was reverted/)
assert.ok(!missing.commands.some(command => command.includes(' restore ')), 'no file restore runs without its ref')

const failing = service(true, true)
const refused = await failing.svc.revertTurn('T', 1, target)
assert.equal(refused.ok, false, 'a restore that git refuses still fails the revert')
assert.equal(refused.conversation, undefined)

const present = service(true)
const restored = await present.svc.revertTurn('T', 1, target)
assert.equal(restored.ok, true)
assert.equal(restored.warning, undefined)
assert.ok(present.commands.some(command => command.includes(' restore ')))
console.log('PASS checkpoint runtime: a turn whose file ref is gone reverts the conversation with a warning')
