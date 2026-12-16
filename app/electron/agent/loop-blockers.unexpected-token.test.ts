import assert from 'node:assert/strict'
import { classifyBlockers, hasUserBlocker } from './loop-blockers'

// Parser errors name a "token" but need a code fix, so Loop Mode keeps retrying instead of asking for a secret.
const parseErrors = classifyBlockers([
  "Build fails: SyntaxError: Unexpected token '}' in src/app.ts",
  'JSON.parse throws Unexpected token < in JSON at position 0',
  'SyntaxError: Invalid or unexpected token',
])
assert.deepEqual(parseErrors.map((b) => b.kind), ['FIXABLE_BY_AGENT', 'FIXABLE_BY_AGENT', 'FIXABLE_BY_AGENT'])
assert.equal(hasUserBlocker(parseErrors), false)

// A missing token or password is still a secret only the user can provide.
const secrets = classifyBlockers(['Missing GitHub token for the release step', 'The deploy needs the database password'])
assert.deepEqual(secrets.map((b) => b.kind), ['NEEDS_USER_SECRET', 'NEEDS_USER_SECRET'])
