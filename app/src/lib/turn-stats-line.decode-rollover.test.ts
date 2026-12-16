import assert from 'node:assert/strict'
import { turnStatsTitle } from './turn-stats-line'

const decode = (decodeSeconds: number) => turnStatsTitle({ model: 'm', providerId: 'local', modelCalls: 1, toolCalls: 0, decodeSeconds }, 'en')

// A decode time that rounds up to one second reads like one second, not as a sub-second "1.00 s".
assert.equal(decode(0.996), 'Decode 1.0 s')
assert.equal(decode(0.9999), 'Decode 1.0 s')
assert.equal(decode(1), 'Decode 1.0 s')

// Sub-second times keep two decimals and longer times keep one.
assert.equal(decode(0.25), 'Decode 0.25 s')
assert.equal(decode(0.976), 'Decode 0.98 s')
assert.equal(decode(0.994), 'Decode 0.99 s')
assert.equal(decode(0.995), 'Decode 0.99 s')
assert.equal(decode(1.04), 'Decode 1.0 s')
assert.equal(decode(12.34), 'Decode 12.3 s')

console.log('turn-stats-line decode rollover: ok')
