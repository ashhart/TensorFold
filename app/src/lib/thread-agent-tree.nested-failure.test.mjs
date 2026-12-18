import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { stripTypeScriptTypes } from 'node:module'

// Load the real production module: strip its types and import it as JavaScript; its only import is type-only.
const source = stripTypeScriptTypes(readFileSync(new URL('./thread-agent-tree.ts', import.meta.url), 'utf8'), { mode: 'strip' })
const { buildThreadAgentTree, countThreadAgentNodes } = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`)

const thread = (timeline, status = 'idle') => ({ id: 'thread-fixture', title: 'Fixture thread', status, timeline })
const launch = (id, state, args) => ({ id, kind: 'tool', tool: 'launch_subagent', state, args })
const parent = launch('launch-parent', 'ok', { agentId: 'parent', status: 'succeeded', name: 'Parent mapper' })
const child = launch('launch-child', 'error', { agentId: 'child', parentAgentId: 'parent', status: 'failed', name: 'Child check' })

function build(input) {
  const before = structuredClone(input)
  const root = buildThreadAgentTree(input)
  assert.deepEqual(input, before, 'building the tree never changes its input')
  return root
}

// root_reports_a_failed_descendant_at_any_depth: the settled parent keeps its result and the root reports the failure.
for (const timeline of [[parent, child], [child, parent]]) {
  const root = build(thread(timeline))
  assert.equal(root.children.length, 1)
  assert.equal(root.children[0].name, 'Parent mapper')
  assert.equal(root.children[0].status, 'succeeded')
  assert.equal(root.children[0].children.length, 1)
  assert.equal(root.children[0].children[0].name, 'Child check')
  assert.equal(root.children[0].children[0].status, 'failed')
  assert.equal(countThreadAgentNodes(root), 2)
  assert.equal(root.status, 'failed')
}

// Three levels where only the deepest node failed.
{
  const middle = launch('launch-middle', 'ok', { agentId: 'middle', parentAgentId: 'parent', status: 'succeeded', name: 'Middle pass' })
  const deepest = launch('launch-deepest', 'error', { agentId: 'deepest', parentAgentId: 'middle', status: 'failed', name: 'Deepest check' })
  const root = build(thread([parent, middle, deepest]))
  assert.equal(countThreadAgentNodes(root), 3)
  assert.equal(root.children[0].status, 'succeeded')
  assert.equal(root.children[0].children[0].status, 'succeeded')
  assert.equal(root.children[0].children[0].children[0].status, 'failed')
  assert.equal(root.status, 'failed')
}

// Controls: success, empty, a direct failure, active-before-failed precedence and a thread-level error.
const succeededChild = launch('launch-child', 'ok', { agentId: 'child', parentAgentId: 'parent', status: 'succeeded', name: 'Child check' })
const runningSibling = launch('launch-sibling', 'running', { agentId: 'sibling', parentAgentId: 'parent', status: 'running', name: 'Sibling run' })
const directFailure = launch('launch-direct', 'error', { agentId: 'direct', status: 'failed', name: 'Direct check' })
assert.equal(build(thread([parent, succeededChild])).status, 'succeeded')
assert.equal(build(thread([])).status, 'idle')
assert.equal(build(thread([directFailure])).status, 'failed')
assert.equal(build(thread([parent, child, runningSibling])).status, 'running')
assert.equal(build(thread([parent, runningSibling], 'error')).status, 'failed')

console.log('thread-agent-tree: the root reports a failed descendant at any depth')
