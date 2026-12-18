import assert from 'node:assert/strict'
import React from 'react'
import * as roomModes from '../../lib/room-modes'
import type { RoomEventItem } from '../../lib/types'
import { jsx, load, nodes, text } from '../reading/reading-test-harness'

const helpers = load('src/components/rooms/helpers.tsx', {
  '../../lib/room-modes': roomModes, '../../lib/format': { relativeTime: () => '' }, 'react/jsx-runtime': jsx,
  '../../lib/policy': { allowedProviders: () => [], projectDefaultModel: () => null }, '../../lib/provider-accounts': { providerAccountChoices: () => [] },
})
const { RoomTimeline } = load('src/components/rooms/RoomTimeline.tsx', {
  clsx: (...classes: string[]) => classes.filter(Boolean).join(' '), '../../lib/format': { basename: (value: string) => value },
  '../../lib/icons': { Icon: () => null }, '../../lib/fileicon': { FileGlyph: () => null }, './helpers': helpers, 'react/jsx-runtime': jsx,
})
let id = 0
const blocked = (target?: string) => ({ id: `e${++id}`, kind: 'check', seat: 'moderator', text: 'Final blocked: 1 ticket is missing evidence', target, createdAt: id } as unknown as RoomEventItem)
const groups = (events: RoomEventItem[]) => {
  const tree = RoomTimeline({ events }) as React.ReactElement
  const found = nodes(tree).filter((node) => typeof node.type === 'function' && node.type.name === 'RoomFinalBlockEvent')
  assert.ok(found.length > 0, 'The blocked final gate renders as a grouped banner')
  return found.map((node) => ({ count: node.props.count, targets: node.props.targets }))
}
const chip = (events: RoomEventItem[]) => {
  const [node] = nodes(RoomTimeline({ events }) as React.ReactElement).filter((item) => typeof item.type === 'function' && item.type.name === 'RoomFinalBlockEvent')
  return nodes(node.type(node.props) as React.ReactElement).filter((item) => item.type === 'span' && text(item).startsWith('to ')).map(text)
}

assert.deepEqual(groups([blocked('all')]), [{ count: 1, targets: [] }], 'A single block to all names no seat')
assert.deepEqual(groups([blocked('all'), blocked('all')]), [{ count: 2, targets: [] }], 'Repeated blocks to all still name no seat')
assert.deepEqual(chip([blocked('all'), blocked('all'), blocked('all')]), [], 'The grouped banner shows no "to all" chip')
assert.deepEqual(groups([blocked('planner'), blocked('all')]), [{ count: 2, targets: ['planner'] }], 'A repeat to all adds no "all" beside a seat')
assert.deepEqual(groups([blocked('all'), blocked('builder'), blocked('builder')]), [{ count: 3, targets: ['builder'] }], 'Named seats are still listed once')
assert.deepEqual(groups([blocked('planner'), blocked('reviewer')]), [{ count: 2, targets: ['planner', 'reviewer'] }])
assert.deepEqual(groups([blocked(), blocked()]), [{ count: 2, targets: [] }])
console.log('Grouped final-gate blocks never list "all" as a target seat.')
