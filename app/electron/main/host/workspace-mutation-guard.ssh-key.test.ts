import assert from 'node:assert/strict'
import { WorkspaceMutationGuard, sshWorkspaceKey } from './workspace-mutation-guard'

// Spellings of one remote folder share one key; distinct folders and hosts stay distinct.
for (const spelling of ['/srv/app', '/srv/app/', '/srv/app//', '/srv/app/.', '/srv//app/', ' /srv/app/ ']) {
  assert.equal(sshWorkspaceKey('host-a', spelling), 'ssh:host-a:/srv/app', spelling)
}
assert.equal(sshWorkspaceKey('host-a', '/'), 'ssh:host-a:/')
assert.equal(sshWorkspaceKey('host-a', '//'), 'ssh:host-a:/')
assert.equal(sshWorkspaceKey('host-a', '~/project/'), 'ssh:host-a:~/project')
assert.equal(sshWorkspaceKey('host-a', 'project/'), 'ssh:host-a:project')
assert.notEqual(sshWorkspaceKey('host-a', '/srv/app/'), sshWorkspaceKey('host-a', '/srv/app2'))
assert.notEqual(sshWorkspaceKey('host-a', '/srv/app/'), sshWorkspaceKey('host-b', '/srv/app'))
assert.equal(sshWorkspaceKey('host-a', ' '), null)
assert.equal(sshWorkspaceKey('', '/srv/app'), null)

// A restore through one spelling blocks a run started through the other, and the reverse.
const guard = new WorkspaceMutationGuard()
const restore = guard.acquire({ workspaceKey: sshWorkspaceKey('host-a', '/srv/app/') })
assert.throws(() => guard.assertThreadStartAllowed('thread-1', sshWorkspaceKey('host-a', '/srv/app')), /restoration is in progress/)
assert.throws(() => guard.reserveStart({ threadId: 'thread-1', workspaceKeys: [sshWorkspaceKey('host-a', '/srv/app')] }))
restore.release()

const run = guard.reserveStart({ threadId: 'thread-2', workspaceKeys: [sshWorkspaceKey('host-a', '/srv/app')] })
assert.throws(() => guard.acquire({ workspaceKey: sshWorkspaceKey('host-a', '/srv/app/') }), /already in progress/)
run.release()
guard.acquire({ workspaceKey: sshWorkspaceKey('host-a', '/srv/app/') }).release()

console.log('PASS SSH workspace keys: trailing-slash spellings share one lease key for restores and run starts')
