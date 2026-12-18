import assert from 'node:assert/strict'
import type { Ticket } from '../../lib/types'
import { ticketNeedsAttention } from './attention'

const ticket = (status: Ticket['status'], priority: Ticket['priority']) => ({ id: `${status}-${priority}`, projectId: 'p1', title: 'Fix login', body: '', type: 'task', status, priority, effort: 'small', tags: [], parentId: null, assignee: null, threadId: null, runState: null, order: 0, createdAt: 1, updatedAt: 2 }) as Ticket
assert.equal(ticketNeedsAttention(ticket('completed', 'urgent')), false, 'A completed urgent ticket leaves the attention inbox')
for (const status of ['todo', 'ready', 'in_progress'] as const) assert.equal(ticketNeedsAttention(ticket(status, 'urgent')), true, `an urgent ${status} ticket still needs attention`)
assert.equal(ticketNeedsAttention(ticket('review', 'low')), true, 'a ticket in review still needs attention')
assert.equal(ticketNeedsAttention(ticket('needs_clarification', 'medium')), true)
assert.equal(ticketNeedsAttention(ticket('in_progress', 'high')), true)
assert.equal(ticketNeedsAttention(ticket('completed', 'high')), false)
console.log('PASS finished urgent tickets drop out of the attention inbox; open urgent tickets stay')
