import assert from 'node:assert/strict'
import React from 'react'
import type { Ticket } from '../../lib/types'
import { harness, jsx, load, nodes, text } from '../reading/reading-test-harness'

const hook = harness()
const helpers = {
  ACTIVE_ROOM_STATES: [], ROLE_PROFILES: [], ROOM_COLLABORATION_OPTIONS: [], ROOM_MODE_OPTIONS: [], ROOM_STATE_LABEL: {}, Avatar: () => null,
  presetSeats: () => [], seatForRole: () => null, isActiveRunState: () => false, roomJobDetail: () => '', roomJobTitle: () => '', roomSupervisorPhase: () => '',
  ticketFileRefsForDisplay: () => [], ticketPhaseLabel: () => 'Build', ticketStatusLabel: (status: string) => status, ticketWorkerLabel: () => '',
}
const { RoomTicketQueue } = load('src/components/rooms/RoomPanels.tsx', {
  react: hook.hooks, 'react/jsx-runtime': jsx, clsx: (...classes: string[]) => classes.filter(Boolean).join(' '),
  '../../lib/format': { basename: (value: string) => value }, '../../lib/icons': { Icon: () => null }, '../../lib/fileicon': { FileGlyph: () => null },
  '../ui': { Button: () => null }, '../../lib/policy': { allowedProviders: () => [] }, '../../lib/provider-accounts': { modelDisplayName: String },
  './helpers': helpers, './RoomAgentsSection': { RoomAgentsSection: () => null },
})
const note = (summary: string) => ({ id: summary, kind: 'file', summary, ref: 'src/App.tsx', createdBy: 'builder', createdAt: 10 })
const ticket = (id: string, evidence: ReturnType<typeof note>[], requiredEvidence = ['tests']) =>
  ({ id, title: `Ticket ${id}`, status: 'in_progress', requiredEvidence, evidence } as unknown as Ticket)
const evidenceLabels = (tickets: Ticket[]) => {
  const queue = hook.render(() => RoomTicketQueue({ tickets, total: tickets.length, blockers: [], ticketJobsByTicket: new Map() }))
  const items = nodes(queue).filter((node) => typeof node.type === 'function' && node.type.name === 'RoomTicketQueueItem')
  assert.equal(items.length, tickets.length, 'Each ticket renders a queue card')
  return items.map((item) => {
    const card = hook.render(() => item.type(item.props) as React.ReactElement)
    const label = (node: any) => React.Children.toArray(node.props.children).join('')
    return nodes(card).filter((node) => node.type === 'span' && text(node).startsWith('ev ')).map(label).join('|')
  })
}

assert.deepEqual(evidenceLabels([ticket('reserved', [note('Reserved for build worker.')])]), ['ev 0/1'], 'A build reservation note is not evidence')
assert.deepEqual(evidenceLabels([ticket('review', [note('  reserved for review worker. ')])]), ['ev 0/1'], 'A review reservation note is not evidence')
assert.deepEqual(evidenceLabels([ticket('real', [note('Reserved for build worker.'), note('Unit tests pass')], ['tests', 'screenshot'])]), ['ev 1/2'])
assert.deepEqual(evidenceLabels([ticket('done', [note('Unit tests pass'), note('Screenshot attached')], ['tests', 'screenshot'])]), ['ev 2/2'])
assert.deepEqual(evidenceLabels([ticket('none', [note('Reserved for build worker.')], [])]), [''], 'Tickets without required evidence show no count')
console.log('Room ticket cards count only real evidence, matching the final evidence check.')
