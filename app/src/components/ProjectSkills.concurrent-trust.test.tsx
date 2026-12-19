import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from './reading/reading-test-harness'

type Deferred = { promise: Promise<any>; resolve(value: unknown): void; reject(error: unknown): void }
function deferred(): Deferred {
  let resolve!: (value: unknown) => void, reject!: (error: unknown) => void
  const promise = new Promise<any>((yes, no) => { resolve = yes; reject = no })
  return { promise, resolve, reject }
}
const view = (skill: string, trust: 'trusted' | 'untrusted') => ({ skill: { id: `ps_project-a_${skill}`, name: `Fixture ${skill}`, description: '', body: '' }, trust })
const confirmDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'confirm')
let confirmAnswer = false
Object.defineProperty(globalThis, 'confirm', { configurable: true, writable: true, value: () => confirmAnswer })

function mount() {
  const hooks = harness(), mutations: unknown[] = [], pendingMutations: Deferred[] = [], pendingReads: Deferred[] = []
  const api = {
    getProjectSkills: (projectId: string) => { assert.equal(projectId, 'project-a'); const read = deferred(); pendingReads.push(read); return read.promise },
    trustProjectSkill: (input: unknown) => { mutations.push(input); const mutation = deferred(); pendingMutations.push(mutation); return mutation.promise },
  }
  const { ProjectSkills } = load('src/components/ProjectSkills.tsx', { react: hooks.hooks, 'react/jsx-runtime': jsx, '../lib/ipc': { api }, '../lib/icons': { Icon: 'icon' } })
  const render = () => { const tree = hooks.render(() => ProjectSkills({ projectId: 'project-a' })); hooks.flush(); return tree }
  const buttons = () => nodes(render()).filter((node) => node.type === 'button')
  const hasKey = (node: any, key: string) => node.key === key || node.key === `.$${key}` || String(node.key ?? '').endsWith(`:$${key}`)
  const row = (skill: string) => find(render(), (node) => node.type === 'div' && hasKey(node, `ps_project-a_${skill}`))
  const action = (skill: string, label: string) => find(row(skill), (node) => node.type === 'button' && text(node) === label)
  return { hooks, mutations, pendingMutations, pendingReads, render, buttons, action }
}
const revoke = (skill: string) => ({ projectId: 'project-a', skillId: skill, trusted: false })

try {
  const fixture = mount()
  fixture.render()
  fixture.pendingReads[0].resolve([view('skill-a', 'trusted'), view('skill-b', 'trusted')]); await settle()
  const revokeA = fixture.action('skill-a', 'Revoke').props.onClick, revokeB = fixture.action('skill-b', 'Revoke').props.onClick
  revokeA()
  assert.deepEqual(fixture.buttons().map((button) => button.props.disabled), [true, true], 'Every trust control is disabled while one change is pending')
  revokeB()
  assert.deepEqual(fixture.mutations, [revoke('skill-a')], 'A saved callback for another row cannot start a second mutation')
  fixture.pendingMutations[0].resolve([view('skill-a', 'untrusted'), view('skill-b', 'trusted')]); await settle()
  assert.deepEqual(fixture.buttons().map((button) => button.props.disabled), [false, false])
  assert.equal(fixture.action('skill-a', 'Revoke'), undefined)
  fixture.action('skill-b', 'Revoke').props.onClick()
  assert.deepEqual(fixture.mutations, [revoke('skill-a'), revoke('skill-b')], 'A later change can start once the first settles')
  fixture.pendingMutations[1].resolve([view('skill-a', 'untrusted'), view('skill-b', 'untrusted')]); await settle()
  for (const skill of ['skill-a', 'skill-b']) {
    assert.ok(fixture.action(skill, 'Trust'))
    assert.equal(fixture.action(skill, 'Revoke'), undefined)
  }
  confirmAnswer = false
  fixture.action('skill-a', 'Trust').props.onClick()
  assert.equal(fixture.mutations.length, 2, 'Declining the trust prompt sends nothing')
  assert.deepEqual(fixture.buttons().map((button) => button.props.disabled), [false, false], 'Declining the trust prompt does not hold the lock')
  confirmAnswer = true
  fixture.action('skill-a', 'Trust').props.onClick()
  assert.deepEqual(fixture.mutations.at(-1), { projectId: 'project-a', skillId: 'skill-a', trusted: true })
  fixture.pendingMutations[2].resolve([view('skill-a', 'trusted'), view('skill-b', 'untrusted')]); await settle()
  fixture.hooks.cleanup()

  const failed = mount()
  failed.render()
  failed.pendingReads[0].resolve([view('skill-a', 'trusted'), view('skill-b', 'trusted')]); await settle()
  const savedB = failed.action('skill-b', 'Revoke').props.onClick
  failed.action('skill-a', 'Revoke').props.onClick()
  failed.pendingMutations[0].reject(new Error('Synthetic trust failure')); await settle()
  assert.equal(failed.pendingReads.length, 2, 'A failed mutation starts its recovery read')
  assert.deepEqual(failed.buttons().map((button) => button.props.disabled), [true, true], 'The lock is held through the recovery read')
  savedB()
  assert.deepEqual(failed.mutations, [revoke('skill-a')], 'No change can start before the recovery read settles')
  failed.pendingReads[1].resolve([view('skill-a', 'trusted'), view('skill-b', 'trusted')]); await settle()
  assert.deepEqual(failed.buttons().map((button) => button.props.disabled), [false, false])
  failed.action('skill-b', 'Revoke').props.onClick()
  assert.deepEqual(failed.mutations, [revoke('skill-a'), revoke('skill-b')], 'After recovery a later change starts normally')
  failed.pendingMutations[1].resolve([view('skill-a', 'trusted'), view('skill-b', 'untrusted')]); await settle()
  assert.ok(failed.action('skill-b', 'Trust'))
  failed.hooks.cleanup()
  console.log('Project skill trust changes and their recovery reads run one at a time')
} finally {
  if (confirmDescriptor) Object.defineProperty(globalThis, 'confirm', confirmDescriptor)
  else delete (globalThis as any).confirm
}
