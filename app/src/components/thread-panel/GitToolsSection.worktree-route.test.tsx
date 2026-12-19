import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle } from '../reading/reading-test-harness'

const sshWorkspace = { kind: 'ssh', hostId: 'host-a', path: '/workspace/main' }
const worktrees = {
  branches: ['main', 'feature'], current: 'main',
  worktrees: [
    { path: '/workspace/main', head: 'fixture-head-main', branch: 'main', detached: false, bare: false },
    { path: '/workspace/alternate', head: 'fixture-head-alternate', branch: 'feature', detached: false, bare: false },
  ],
}

function mount(workspace: unknown, remote: boolean) {
  const hooks = harness(), log: unknown[][] = []
  let changed = 0
  const state = { setThreadWorkspace: async (...args: unknown[]) => { log.push(['setThreadWorkspace', ...args]) } }
  const api = {
    getWorktrees: async (input: unknown) => { log.push(['getWorktrees', input]); return worktrees },
    checkoutBranch: async (input: unknown) => { log.push(['checkoutBranch', input]); return { ok: true } },
  }
  const { GitToolsSection } = load('src/components/thread-panel/GitToolsSection.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../lib/store': { useStore: (select: (input: typeof state) => unknown) => select(state) },
    '../../lib/icons': { Icon: 'icon' }, '../../lib/format': { basename: (value: string) => value.split('/').at(-1) },
    '../../lib/ipc': { api }, './primitives': { PanelSection: 'panel-section' }, './GitHygieneModal': { GitHygieneModal: 'hygiene-modal' },
  })
  const thread = { id: 'thread-a', title: 'Fixture thread', goal: '' }
  const git = { branch: 'main', files: [], additions: 0, deletions: 0 }
  const render = () => { const tree = hooks.render(() => GitToolsSection({ thread, cwd: '/workspace/main', workspace, remote, git, onChanged: () => { changed++ } })); hooks.flush(); return tree }
  const toggle = () => find(render(), (node) => node.type === 'button' && !!find(node, (icon) => icon.type === 'icon' && icon.props.name === 'chevronDown'))
  const hasKey = (node: any, key: string) => node.key === key || node.key === `.$${key}` || String(node.key ?? '').endsWith(`:$${key}`)
  const row = (key: string) => find(render(), (node) => node.type === 'button' && hasKey(node, key))
  const openList = async () => { toggle().props.onClick(); render(); await settle(); render() }
  return { hooks, log, render, row, openList, changed: () => changed }
}

const remote = mount(sshWorkspace, true)
await remote.openList()
assert.deepEqual(remote.log, [['getWorktrees', { cwd: '/workspace/main', workspace: sshWorkspace }]], 'Remote worktrees are listed through the SSH workspace')
const remoteRow = remote.row('/workspace/alternate')
assert.ok(remoteRow, 'The remote alternate worktree is listed')
assert.equal(remoteRow.props.disabled, true, 'A remote worktree row cannot be selected')
assert.equal(remote.row('/workspace/main').props.disabled, true)
await remoteRow.props.onClick(); await settle()
assert.deepEqual(remote.log.filter(([name]) => name === 'setThreadWorkspace'), [], 'The local workspace setter is never called for an SSH workspace')
assert.equal(remote.changed(), 0)
assert.ok(remote.row('/workspace/alternate'), 'The list stays open after the rejected selection')

const before = remote.log.length
await remote.row('feature').props.onClick(); await settle()
assert.deepEqual(remote.log[before], ['checkoutBranch', { cwd: '/workspace/main', workspace: sshWorkspace, branch: 'feature' }], 'Remote branch switching keeps its SSH workspace')
assert.deepEqual(remote.log.filter(([name]) => name === 'setThreadWorkspace'), [])
assert.equal(remote.changed(), 1)
remote.hooks.cleanup()

const local = mount(null, false)
await local.openList()
const localRow = local.row('/workspace/alternate')
assert.equal(localRow.props.disabled, false, 'A local alternate worktree stays selectable')
assert.equal(localRow.props.title, '/workspace/alternate')
assert.equal(local.row('/workspace/main').props.disabled, true)
await localRow.props.onClick(); await settle()
assert.deepEqual(local.log.filter(([name]) => name === 'setThreadWorkspace'), [['setThreadWorkspace', 'thread-a', null, '/workspace/alternate']])
assert.equal(local.changed(), 1)
assert.equal(local.row('/workspace/alternate'), undefined, 'Selecting a local worktree closes the list')
local.hooks.cleanup()
console.log('SSH worktree rows cannot reach the local workspace setter; local worktrees and remote branches still switch')
