import assert from 'node:assert/strict'
import { parseDiagram } from './diagram'

const spaced = parseDiagram('sequenceDiagram\nparticipant A as Reader\nA ->> B: Ask a question\nB -->> A : Reply')
assert.equal(spaced.ok, true, 'Spaces around a sequence arrow are accepted like spaces around a flowchart arrow')
if (!spaced.ok) throw new Error(spaced.error)
assert.deepEqual(spaced.model.nodes.map((node) => [node.id, node.label]), [['A', 'Reader'], ['B', 'B']])
assert.deepEqual(spaced.model.edges, [
  { from: 'A', to: 'B', label: 'Ask a question', dashed: false },
  { from: 'B', to: 'A', label: 'Reply', dashed: true },
])

const compact = parseDiagram('sequenceDiagram\nA->>B: Ask a question\nB-->>A: Reply')
assert.equal(compact.ok, true)
if (compact.ok) assert.deepEqual(compact.model.edges, spaced.model.edges)
for (const refused of ['sequenceDiagram\nA ->> A: Self', 'sequenceDiagram\nA ->> B: <b>bold</b>', 'sequenceDiagram\nA - >> B: Broken arrow', 'sequenceDiagram\nA ->> B']) {
  assert.equal(parseDiagram(refused).ok, false, refused)
}
console.log('PASS spaced sequence arrows parse like compact ones; self-loops, markup and broken arrows stay refused')
