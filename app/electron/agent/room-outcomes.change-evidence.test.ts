import assert from 'node:assert/strict'
import { roomOutcomeGate } from './room-outcomes'

const finals = [
  'Changes: src/parser.ts now guards the null token. Tests: npm test passed.',
  'Fixed the null check in src/parser.ts; tests pass.',
  'Modified src/cache.ts to evict on write. Ran pytest, all green.',
  'Removed the dead retry branch from src/net.ts. Typecheck passed.',
  'Renamed loadConfig to readConfig across src/. Lint passed.',
  'Refactored src/queue.ts into two modules; the unit tests passed.',
]
for (const finalText of finals) {
  assert.deepEqual(roomOutcomeGate('implement', { finalText }), { satisfied: true, missing: [] }, finalText)
}

const plan = roomOutcomeGate('implement', { finalText: 'We should fix the parser next. Tests are still to be written.' })
assert.deepEqual(plan.missing, ['what actually changed (files/behavior)'])
console.log('room-outcomes change-evidence: ok')
