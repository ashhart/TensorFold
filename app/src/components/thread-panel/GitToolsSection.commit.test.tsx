import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const promptDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'prompt')
let promptCalls = 0
Object.defineProperty(globalThis, 'prompt', { configurable: true, writable: true, value: () => { promptCalls++; throw new Error('prompt() is not supported') } })
try {
  const mount = (scan: () => Promise<any> = async () => ({ findings: [] })) => {
    const hooks = harness(), log: unknown[][] = []
    let changed = 0, thread = { id: 'commit-thread', title: 'Default commit title', goal: '' } as any, remote = false
    const state = { setThreadWorkspace: async () => {} }
    const api = {
      scanGitHygiene: (...args: unknown[]) => { log.push(['scan', ...args]); return scan() },
      commit: async (...args: unknown[]) => { log.push(['commit', ...args]) },
    }
    const { GitToolsSection } = load('src/components/thread-panel/GitToolsSection.tsx', {
      react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
      '../../lib/store': { useStore: (select: (input: typeof state) => unknown) => select(state) },
      '../../lib/icons': { Icon: 'icon' }, '../../lib/format': { basename: (value: string) => value.split('/').at(-1) },
      '../../lib/ipc': { api }, './primitives': { PanelSection: 'panel-section' }, './GitHygieneModal': { GitHygieneModal: 'hygiene-modal' },
    })
    const git = { branch: 'main', files: [{ path: 'changed.txt' }], additions: 1, deletions: 0 } as any
    const render = () => { const tree = hooks.render(() => GitToolsSection({ thread, cwd: '/workspace', workspace: null, remote, git, onChanged: () => { changed++ } })); hooks.flush(); return tree }
    const commitButton = () => find(render(), (node) => node.type === 'button' && node.props.type !== 'submit' && text(node) === 'Commit')
    const form = () => find(render(), (node) => node.type === 'form' && node.props['aria-label'] === 'Commit message')
    const input = () => find(form(), (node) => node.type === 'input' && node.props['aria-label'] === 'Commit message')
    const type = (value: string) => { input().props.onChange({ target: { value } }); render() }
    const submit = async () => { form().props.onSubmit({ preventDefault() {} }); await settle(); render() }
    const modal = () => find(render(), (node) => node.type === 'hygiene-modal')
    return {
      hooks, log, render, commitButton, form, input, type, submit, modal,
      changed: () => changed, setThread: (next: any) => { thread = next; render() }, setRemote: (next: boolean) => { remote = next; render() },
    }
  }

  const desktop = mount()
  await assert.doesNotReject(async () => { await desktop.commitButton().props.onClick() })
  assert.equal(promptCalls, 0, 'Commit never calls the unsupported Electron prompt')
  assert.equal(desktop.input().props.value, 'Default commit title')
  assert.deepEqual(desktop.log, [])
  desktop.type('Fixture commit message')
  await desktop.submit()
  assert.deepEqual(desktop.log, [['scan', '/workspace', 'Fixture commit message', null], ['commit', '/workspace', 'Fixture commit message', null]])
  assert.equal(desktop.changed(), 1)
  assert.equal(desktop.form(), undefined)
  desktop.hooks.cleanup()

  const cancel = mount()
  cancel.commitButton().props.onClick()
  find(cancel.form(), (node) => node.type === 'button' && text(node) === 'Cancel').props.onClick()
  assert.equal(cancel.form(), undefined)
  cancel.commitButton().props.onClick()
  cancel.type('   ')
  await cancel.submit()
  assert.deepEqual(cancel.log, [], 'Cancel and blank messages never scan or commit')
  cancel.hooks.cleanup()

  const findings = mount(async () => ({ findings: [{ id: 'fixture-finding' }] }))
  findings.commitButton().props.onClick()
  findings.type('Reviewed message')
  await findings.submit()
  assert.deepEqual(findings.log, [['scan', '/workspace', 'Reviewed message', null]], 'Findings still stop the commit for review')
  assert.equal(findings.modal().props.pendingMessage, 'Reviewed message')
  await findings.modal().props.onCommitAnyway(); await settle()
  assert.deepEqual(findings.log.slice(1), [['commit', '/workspace', 'Reviewed message', null]])
  findings.hooks.cleanup()

  const failed = mount(async () => { throw new Error('Synthetic scan failure') })
  failed.commitButton().props.onClick()
  await failed.submit()
  assert.deepEqual(failed.log, [['scan', '/workspace', 'Default commit title', null]], 'A failed scan never commits')
  failed.hooks.cleanup()

  const owner = mount()
  owner.commitButton().props.onClick()
  owner.setThread({ id: 'other-thread', title: 'Other title', goal: '' })
  assert.equal(owner.form(), undefined, 'Changing thread discards the message form')
  owner.setThread({ id: 'commit-thread', title: 'Default commit title', goal: '' })
  assert.equal(owner.form(), undefined)
  owner.commitButton().props.onClick()
  owner.setRemote(true)
  await owner.submit()
  owner.commitButton().props.onClick()
  assert.deepEqual(owner.log, [], 'Remote workspaces never scan or commit locally')
  owner.hooks.cleanup()
  assert.equal(promptCalls, 0)
  console.log('Desktop Git tools Commit uses an inline message form with the existing hygiene review')
} finally {
  if (promptDescriptor) Object.defineProperty(globalThis, 'prompt', promptDescriptor)
  else delete (globalThis as any).prompt
}
