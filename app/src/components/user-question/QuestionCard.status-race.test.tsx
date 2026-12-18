import assert from 'node:assert/strict'
import { find, harness, jsx, load, settle, text } from '../reading/reading-test-harness'

const pending = { id: 'question-one', threadId: 'thread-one', runId: 'run-one', itemId: 'item-one', question: 'Choose a fixture', choices: ['One', 'Two'], state: 'pending', answer: null, createdAt: 100, resolvedAt: null }
const settled: Record<string, any> = {
  answered: { ...pending, state: 'answered', answer: 'One', resolvedAt: 200 },
  skipped: { ...pending, state: 'skipped', answer: null, resolvedAt: 200 },
  interrupted: { ...pending, state: 'interrupted', answer: null, resolvedAt: 200 },
}
const labels: Record<string, string> = { answered: 'Answered', skipped: 'Skipped', interrupted: 'Interrupted' }

function mount() {
  const hooks = harness(), checks: any[] = [], answers: any[] = []
  let check!: { resolve: (value: unknown) => void; reject: (error: unknown) => void }
  const api = {
    platform: 'linux',
    userQuestionState: (input: unknown) => { checks.push(input); return new Promise((resolve, reject) => { check = { resolve, reject } }) },
    userQuestionAnswer: (input: unknown) => { answers.push(input); return Promise.reject(new Error('No answer is expected')) },
  }
  const { QuestionCard } = load('src/components/user-question/QuestionCard.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, '../../lib/ipc': { api }, '../ui': { Button: 'button-fixture' },
  })
  let item: any = { id: 'item-one', kind: 'tool', tool: 'ask_user', state: 'running', question: { ...pending } }
  const render = () => { hooks.render(() => QuestionCard({ item })); hooks.flush(); return hooks.render(() => QuestionCard({ item })) }
  const record = (question: unknown) => { item = { ...item, state: 'ok', question }; return render() }
  return { hooks, checks, answers, render, record, check: () => check }
}
const form = (tree: unknown) => find(tree, (node) => node.type === 'form')

for (const state of ['answered', 'skipped', 'interrupted']) {
  const card = mount()
  assert.ok(form(card.render()))
  assert.equal(card.checks.length, 1)
  let tree = card.record(settled[state])
  assert.equal(form(tree), undefined)
  assert.ok(text(tree).includes(labels[state]))
  card.check().resolve({ ...pending })
  await settle(); tree = card.render()
  assert.equal(form(tree), undefined, `A late pending check must not reopen the ${state} question`)
  assert.ok(text(tree).includes(labels[state]))
  if (state === 'answered') assert.ok(text(tree).includes('One'))
  assert.equal(card.answers.length, 0)
  card.hooks.cleanup()
}

const refused = mount()
refused.render()
refused.record(settled.answered)
refused.check().reject(new Error('Synthetic older status failure'))
await settle()
const refusedTree = refused.render()
assert.ok(!text(refusedTree).includes('Synthetic older status failure'))
assert.ok(text(refusedTree).includes('Answered'))
refused.hooks.cleanup()

const current = mount()
assert.ok(text(current.render()).includes('Checking the active run'))
current.check().resolve({ ...pending })
await settle()
const usable = current.render()
assert.equal(find(usable, (node) => node.type === 'fieldset').props.disabled, false)
assert.ok(!text(usable).includes('Checking the active run'))
current.hooks.cleanup()

const failing = mount()
failing.render()
failing.check().reject(new Error('Synthetic current status failure'))
await settle()
const failed = failing.render()
assert.ok(text(failed).includes('Synthetic current status failure'))
const again = find(failed, (node) => node.type === 'button-fixture' && text(node) === 'Check question again')
assert.ok(again)
again.props.onClick()
failing.render()
assert.equal(failing.checks.length, 2)
failing.hooks.cleanup()
console.log('A settled question ignores its older pending check; current checks and retries still work')
