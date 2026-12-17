import assert from 'node:assert/strict'
import { effectiveThreadCwd, effectiveThreadWorkspace, threadOrchestratorHostId, threadUsesLocalWorkspaceTools } from './thread-workspace'

const project = { id: 'project', cwd: '/local/lookalike', workspace: { kind: 'ssh' as const, hostId: 'pgx', path: '/srv/repo' } }
const inherited = { id: 'thread', projectId: 'project', cwd: '/local/lookalike', workspace: null }
assert.deepEqual(effectiveThreadWorkspace(inherited as any, project), project.workspace)
assert.equal(effectiveThreadCwd(inherited as any, project), '/srv/repo', 'inherited SSH path outranks a same-named/local legacy cwd')

const override = { ...inherited, workspace: { kind: 'local' as const, path: '/worktree' }, cwd: '/worktree' }
assert.deepEqual(effectiveThreadWorkspace(override as any, project), override.workspace)
assert.equal(effectiveThreadCwd(override as any, project), '/worktree')

assert.equal(effectiveThreadWorkspace({ ...inherited, projectId: 'other' } as any, project), null, 'a mismatched project cannot lend its workspace')

assert.equal(threadUsesLocalWorkspaceTools({ projectId: 'project', orchestratorHostId: null }, project), true, 'SSH and local threads keep workspace tools enabled')
assert.equal(threadUsesLocalWorkspaceTools({ projectId: 'project', orchestratorHostId: 'orch-1' }, project), false, 'threads owned by a remote orchestrator disable local workspace tools')
assert.equal(threadOrchestratorHostId({ projectId: 'project', orchestratorHostId: 'orch-1' }, project), 'orch-1')

const pinnedProject = { id: 'p-remote', executionTarget: 'orchestrator' as const, orchestratorId: 'orch-2' }
assert.equal(threadUsesLocalWorkspaceTools({ projectId: 'p-remote', orchestratorHostId: undefined }, pinnedProject), false, 'threads in an orchestrator-pinned project disable local workspace tools')
assert.equal(threadUsesLocalWorkspaceTools({ projectId: 'other', orchestratorHostId: undefined }, pinnedProject), true, 'unrelated local threads stay unaffected by another project pin')

console.log('thread workspace UI helpers mirror host project fallback without local SSH lookalikes')
