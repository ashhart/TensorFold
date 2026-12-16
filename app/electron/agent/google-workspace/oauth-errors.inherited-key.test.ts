import assert from 'node:assert/strict'
import { googleOAuthErrorMessage } from './oauth-errors'

// Object.prototype names are unknown codes, not help text, so no native function source reaches the user.
for (const code of ['constructor', 'toString', 'hasOwnProperty', '__proto__']) {
  const message = googleOAuthErrorMessage(code)
  assert.ok(!message.includes('[native code]'), `${code}: ${message}`)
  assert.match(message, /Desktop client configuration/)
  assert.match(message, new RegExp(`Google reported: ${code}\\.`))
}
assert.match(googleOAuthErrorMessage('access_denied'), /declined/)
