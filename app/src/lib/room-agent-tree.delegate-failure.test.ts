import assert from 'node:assert/strict'
import { buildRoomAgentTree } from './room-agent-tree'
import type { Room, RoomEventItem } from './types'

const delegate = (id: string, text: string, extra: Partial<RoomEventItem> = {}): RoomEventItem =>
  ({ id, tick: 2, kind: 'tool', seat: 'Planner', target: 'all', tool: 'delegate', text, createdAt: 2, ...extra })

function statuses(events: RoomEventItem[]): string[] {
  const room: Room = {
    id: 'room-1', projectId: 'project-1', name: 'Room', problem: 'Split the work', state: 'running', finalText: '',
    seats: [{ id: 'planner', name: 'Planner', role: 'Plans', providerId: 'openai', model: 'gpt-4.1' }],
    events: [{ id: 'task', tick: 1, kind: 'task', seat: 'you', target: 'all', text: 'Split the work', createdAt: 1 }, ...events],
    createdAt: 1, updatedAt: 2,
  }
  return buildRoomAgentTree(room)[0].children.map((node) => node.status)
}

// The host refuses a delegation before it records a status, so the event carries only its "Cannot delegate" text.
assert.deepEqual(statuses([delegate('refused', 'delegate: Cannot delegate: provider "cloud" is not configured.')]), ['failed'])
assert.deepEqual(statuses([delegate('misconfigured', 'delegate: Cannot delegate: seat misconfigured.')]), ['failed'])

// A delegate that throws after launch keeps the launch-time "running" status in its args.
assert.deepEqual(statuses([delegate('thrown', 'delegate: Tool error: model limit', { args: { status: 'running' } })]), ['failed'])

// Successful, running and explicitly failed delegations read as before.
assert.deepEqual(statuses([
  delegate('result', 'delegate: Sub-agent result: Found the panel.'),
  delegate('running', 'delegate: started', { args: { status: 'running' } }),
  delegate('failed', 'delegate: Sub-agent failed: Model limit.'),
  delegate('mention', 'delegate: Summary says the tool error was fixed.'),
]), ['done', 'active', 'failed', 'done'])

console.log('room-agent-tree: refused and thrown delegations show as failed')
