import assert from 'node:assert/strict'
import { find, jsx, load, nodes, text } from './reading/reading-test-harness'

const { VisualizationCard } = load('src/components/visualization.tsx', {
  'react/jsx-runtime': jsx, clsx: (...parts: unknown[]) => parts.filter((part) => typeof part === 'string').join(' '),
  '../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string) => source }, '../lib/icons': { Icon: () => null },
})
type Box = { left: number; top: number; width: number; height: number }
const layout = (specNodes: Record<string, unknown>[], edges: Record<string, unknown>[] = []) => {
  const card = VisualizationCard({ spec: { kind: 'flow', title: 'Plan', nodes: specNodes, edges } })
  const flow = find(card, (node) => typeof node.type === 'function' && node.type.name === 'FlowVisualization')
  assert.ok(flow, 'The card renders a flow diagram')
  const tree = flow.type(flow.props)
  const canvas = find(tree, (node) => node.type === 'div' && node.props?.className === 'relative')
  assert.ok(canvas, 'The flow diagram has a canvas')
  const boxes = new Map<string, Box>()
  for (const node of nodes(tree)) if (node.type === 'div' && node.props?.style?.top !== undefined) boxes.set(text(node), node.props.style)
  assert.equal(boxes.size, specNodes.length, 'Every node is drawn')
  return { boxes, canvas: canvas.props.style as { width: number; height: number } }
}
const overlaps = (a: Box, b: Box) => a.left < b.left + b.width && b.left < a.left + a.width && a.top < b.top + b.height && b.top < a.top + a.height
const assertApart = (boxes: Map<string, Box>, message: string) => {
  const list = [...boxes.entries()]
  for (let i = 0; i < list.length; i++) for (let j = i + 1; j < list.length; j++) assert.ok(!overlaps(list[i][1], list[j][1]), `${message}: ${list[i][0]} and ${list[j][0]} do not overlap`)
}

const mixed = layout([{ id: 'a', title: 'Explicit', row: 1 }, { id: 'b', title: 'Unplaced' }])
assertApart(mixed.boxes, 'A node with no row stays clear of a node placed on row 1')
assert.ok(mixed.boxes.get('Unplaced')!.top > mixed.boxes.get('Explicit')!.top, 'The unplaced node moves to the next free row')
assert.ok(mixed.canvas.height >= Math.max(...[...mixed.boxes.values()].map((box) => box.top + box.height)), 'The canvas grows to fit the moved node')

const crowded = layout([{ id: 'a', title: 'Second', row: 2 }, { id: 'b', title: 'First free' }, { id: 'c', title: 'Second free' }, { id: 'd', title: 'Top', row: 0 }])
assertApart(crowded.boxes, 'Several unplaced nodes skip every claimed row')
assert.equal(crowded.boxes.get('Top')!.top < crowded.boxes.get('First free')!.top, true)

const columns = layout([
  { id: 'start', title: 'Start' }, { id: 'left', title: 'Left', row: 1 }, { id: 'right', title: 'Right' }, { id: 'end', title: 'End', row: 0 },
], [{ from: 'start', to: 'left' }, { from: 'start', to: 'right' }, { from: 'left', to: 'end' }, { from: 'right', to: 'end' }])
assertApart(columns.boxes, 'A branching flow with partial rows draws every box apart')
assert.equal(columns.boxes.get('Left')!.left, columns.boxes.get('Right')!.left, 'Both branches stay in the same column')

const auto = layout([{ id: 'a', title: 'One' }, { id: 'b', title: 'Two' }, { id: 'c', title: 'Three' }])
const autoTops = ['One', 'Two', 'Three'].map((title) => auto.boxes.get(title)!.top)
assert.ok(autoTops[0] < autoTops[1] && autoTops[1] < autoTops[2], 'Nodes without rows keep their order')
const fixed = layout([{ id: 'a', title: 'Low', row: 2 }, { id: 'b', title: 'High', row: 0 }])
assert.ok(fixed.boxes.get('High')!.top < fixed.boxes.get('Low')!.top, 'Explicit rows are kept as given')
const first = layout([{ id: 'a', title: 'Placed', row: 0 }, { id: 'b', title: 'After' }])
assert.equal(first.boxes.get('After')!.top - first.boxes.get('Placed')!.top, auto.boxes.get('Two')!.top - auto.boxes.get('One')!.top, 'A free slot keeps its usual position')
console.log('Flow diagrams place nodes without a row clear of nodes given an explicit row.')
