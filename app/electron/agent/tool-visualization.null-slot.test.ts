import assert from 'node:assert/strict'
import { normalizeVisualizationSpec } from './tool-visualization.ts'

// Strict tool calls send null for unused optional fields; those nodes keep the automatic left-to-right layout.
const spec = normalizeVisualizationSpec({
  kind: 'flow',
  nodes: [
    { id: 'a', title: 'Plan', column: null, row: null },
    { id: 'b', title: 'Build', column: '', row: true },
    { id: 'c', title: 'Ship', column: ' ', row: false },
  ],
  edges: [{ from: 'a', to: 'b' }, { from: 'b', to: 'c' }],
})
assert.deepEqual(spec.nodes?.map((n) => [n.column, n.row]), [[undefined, undefined], [undefined, undefined], [undefined, undefined]])

// Numbers and numeric text still place a node, clamped to the 0-8 grid.
const placed = normalizeVisualizationSpec({ kind: 'flow', nodes: [{ id: 'a', column: 0, row: '2' }, { id: 'b', column: 12.7, row: -3 }] })
assert.deepEqual(placed.nodes?.map((n) => [n.column, n.row]), [[0, 2], [8, 0]])
console.log('tool-visualization: null grid slots leave nodes to the automatic layout')
