import assert from 'node:assert/strict'
import { AndroidPhoneError, validateAndroidEndpoint } from './android'

const invalidInput = (error: unknown) => error instanceof AndroidPhoneError && error.code === 'invalid-input'

for (const endpoint of ['[fc::1]:41234', '[fd::2]:41234', '[fc0::1]:41234', '[FD:0:0:0:0:0:0:1]:41234', '[f::1]:41234']) {
  assert.throws(() => validateAndroidEndpoint(endpoint), invalidInput, `${endpoint} is outside fc00::/7`)
}
assert.equal(validateAndroidEndpoint('[fd00::2]:41234'), '[fd00::2]:41234')
assert.equal(validateAndroidEndpoint('[FC12:3456::1]:41234'), '[fc12:3456::1]:41234')
assert.equal(validateAndroidEndpoint('[fdff:ffff::9]:41234'), '[fdff:ffff::9]:41234')
console.log('android unique-local endpoints: ok')
