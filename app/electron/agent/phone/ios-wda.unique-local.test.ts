import assert from 'node:assert/strict'
import { IosPhoneError, normalizeIosEndpoint } from './ios-wda'

const endpointError = (error: unknown) => error instanceof IosPhoneError && error.code === 'endpoint'

for (const endpoint of ['http://[fc::1]:8100', 'http://[fd::2]:8100', 'http://[fc0::1]:8100', 'https://[FD:0:0:0:0:0:0:1]:8100']) {
  assert.throws(() => normalizeIosEndpoint(endpoint, 'wifi'), endpointError, `${endpoint} is outside fc00::/7`)
}
assert.equal(normalizeIosEndpoint('http://[fd00::2]:8100', 'wifi'), 'http://[fd00::2]:8100')
assert.equal(normalizeIosEndpoint('https://[FC12:3456::1]:8100', 'wifi'), 'https://[FC12:3456::1]:8100')
assert.equal(normalizeIosEndpoint('http://[::1]:8100', 'wifi'), 'http://[::1]:8100')
console.log('ios unique-local endpoints: ok')
