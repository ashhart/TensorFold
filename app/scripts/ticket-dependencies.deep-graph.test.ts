import assert from 'node:assert/strict'
import { test } from 'node:test'
import type { Ticket } from '../electron/agent/types'
import { assertTicketDependencyGraph } from '../shared/ticket-dependencies'

function ticket(id: string, dependsOn: string[] = []): Ticket {
  return {
    id, projectId: 'project', title: id, body: '', type: 'task', status: 'todo',
    priority: 'medium', effort: 'small', tags: [], parentId: null, assignee: null,
    threadId: null, runState: null, order: 1, createdAt: 1, updatedAt: 1, dependsOn,
  }
}

function chain(): Ticket[] {
  return Array.from({ length: 12_000 }, (_, index) =>
    ticket(`step-${index}`, index < 11_999 ? [`step-${index + 1}`] : []))
}

test('a long valid dependency chain can be linked without exhausting the call stack', () => {
  const tickets = chain()
  assert.doesNotThrow(() => assertTicketDependencyGraph(tickets, ticket('candidate', ['step-0'])))
})

test('a cycle at the end of a long dependency chain reports the cycle', () => {
  const tickets = chain()
  tickets[tickets.length - 1].dependsOn = ['step-6000']
  assert.throws(() => assertTicketDependencyGraph(tickets, ticket('candidate', ['step-0'])),
    { name: 'Error', message: 'Ticket dependencies cannot contain a cycle.' })
})

test('shared descendants and completed traversal branches are not cycles', () => {
  const leaf = ticket('leaf')
  const left = ticket('left', ['leaf'])
  const right = ticket('right', ['leaf'])
  assert.doesNotThrow(() => assertTicketDependencyGraph([leaf, left, right],
    ticket('candidate', ['left', 'right', 'leaf'])))
  assert.throws(() => assertTicketDependencyGraph([ticket('left', ['right']), ticket('right', ['left'])],
    ticket('candidate', ['left'])), /cannot contain a cycle/)
  assert.throws(() => assertTicketDependencyGraph([], ticket('candidate', ['missing'])), /not found/)
  assert.throws(() => assertTicketDependencyGraph([], ticket('candidate', ['candidate'])), /itself/)
})
