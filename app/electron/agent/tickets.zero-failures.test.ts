import assert from 'node:assert/strict'
import { roomFinalGateBlockers } from './tickets'
import type { Ticket, TicketEvidence } from './types'

function builtTicket(check: string, kind: 'command' | 'test'): Ticket {
  const evidence: TicketEvidence[] = [
    { id: 'e1', kind: 'diff', summary: 'Patched src/parser.ts.', createdBy: 'builder', createdAt: 10 },
    { id: 'e2', kind, summary: check, createdBy: 'builder', createdAt: 11 },
  ]
  return {
    id: 'ticket-1', projectId: 'project-1', roomId: 'room-1', title: 'Parser fix', body: '', type: 'task',
    status: 'completed', priority: 'medium', effort: 'small', tags: [], risk: 'low', allowedCapabilities: ['read', 'write', 'shell'],
    requiredEvidence: [], evidence, parentId: null, assignee: null, threadId: null, runState: null, order: 1, createdAt: 1, updatedAt: 11,
  }
}

const stale = 'code changed without a later passing command.'
for (const kind of ['command', 'test'] as const) {
  for (const check of [
    'cargo test: test result: ok. 42 passed; 0 failed; 0 ignored',
    'npx vitest run: 42 passed, 0 failed',
    'tsc --noEmit: no error',
    'npm test: 41 passed; zero failures',
    'npm test: 41 passed; no failures',
    'npm test: 41 passed; 0 errors; zero errors; no errors',
    'npm test: 41 passed; 0 failures; no failed; zero failed',
  ]) {
    assert.ok(!roomFinalGateBlockers({ tickets: [builtTicket(check, kind)] }).includes(stale), `${kind}: ${check}`)
  }
  for (const check of [
    'npx vitest run: 1 failed, 41 passed',
    'npm test: 10 failed, 0 errors',
    'npm run lint: 3 errors',
    'npm test: 41 passed; non-zero failures',
    'npm test: 41 passed; non zero failures',
    'npm test: 41 passed; nonzero failures',
    'npm test: 41 passed; not zero failures',
    'npm test: 41 passed; not 0 failures',
    'npm test: 41 passed; no zero failures',
    'npm test: 41 passed; 0 failed; lint: 3 errors',
    'npm test: 41 passed; 0 errors; integration: 2 failures',
    'npm test: 41 passed; lint: 3 errors; no failures',
    'npm test: 41 passed; 10 failures; zero errors',
    'npm test: 41 passed; 0 failed; lint: 1 error',
    'npm test: 41 passed; 0 errors; integration: 1 failure',
    'npm test: 41 passed; ZERO FAILURES; lint: 3 ERRORS',
  ]) {
    assert.ok(roomFinalGateBlockers({ tickets: [builtTicket(check, kind)] }).includes(stale), `${kind}: ${check}`)
  }
}
console.log('tickets zero failures: ok')
