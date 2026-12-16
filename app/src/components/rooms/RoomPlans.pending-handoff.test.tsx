import assert from 'node:assert/strict'
import * as roomModes from '../../lib/room-modes'
import { find, harness, jsx, load } from '../reading/reading-test-harness'

const helpers = load('src/components/rooms/helpers.tsx', {
  'react/jsx-runtime': jsx, '../../lib/room-modes': roomModes, '../../lib/format': { relativeTime: () => '' },
  '../../lib/policy': { allowedProviders: () => [], projectDefaultModel: () => null }, '../../lib/provider-accounts': { providerAccountChoices: () => [] },
})
const hooks = harness()
const { RoomLivePlanPanel } = load('src/components/rooms/RoomPlans.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '), '../../lib/icons': { Icon: 'icon' },
  '../../lib/ipc': { api: {} }, './helpers': helpers, './RoomTimeline': { roomEventSnippet: (value: string) => value },
})
const room = { id: 'room-1', projectId: 'p', name: 'Room', problem: 'Ship the parser', seats: [], memory: [] }
const event = (kind: string, seat: string, target: string, text: string, createdAt: number) => ({ id: `${kind}-${createdAt}`, tick: createdAt, kind, seat, target, text, createdAt })
const nextAction = (events: unknown[]) => {
  const tree = hooks.render(() => RoomLivePlanPanel({ room, events, leftToWork: [], activeWorkers: [], ticketJobsByTicket: new Map(), conflictBlockers: [], totalTickets: 0 }))
  const cell = find(tree, (node) => node.props?.label === 'Next action')
  assert.ok(cell, 'the Next action cell is rendered')
  return cell.props.value
}
const older = [event('ask', 'planner', 'builder', 'Which parser entry point?', 1), event('assign', 'moderator', 'reviewer', 'Review the plan', 2), event('speak', 'reviewer', '', 'Plan reviewed', 3)]
assert.equal(nextAction(older), 'builder answers planner', 'An older ask that is still open is the next action when the newest handoff was answered')
assert.equal(nextAction([...older, event('speak', 'builder', '', 'Use parse()', 4)]), 'Create the first executable ticket', 'Once every handoff is answered the plan moves on')
assert.equal(nextAction([...older, event('ask', 'reviewer', 'planner', 'Scope?', 5)]), 'planner answers reviewer', 'The newest open handoff still comes first')
console.log('PASS the live room plan names an open handoff even when a newer handoff was already answered')
