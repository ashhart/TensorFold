import assert from 'node:assert/strict'

const storage = new Map<string, string>()
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  value: { getItem: (k: string) => storage.get(k) ?? null, setItem: (k: string, v: string) => { storage.set(k, v) }, removeItem: (k: string) => { storage.delete(k) } },
})
Object.defineProperty(globalThis, 'window', { configurable: true, value: { location: { href: 'http://127.0.0.1:8765/' }, dispatchEvent: () => true } })
// Node 21+ has a navigator; an older runtime gets the one field the module reads.
if (!('navigator' in globalThis)) Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { userAgent: 'test-agent' } })

const { pairedToken, redeemPairingCredential } = await import('./remote-pairing')

// Replies shaped like the host's /v1/auth/pair: JSON bodies, and a retry-after header when it rate-limits.
const reply = (status: number, body: unknown, headers: Record<string, string> = {}) => (async () => new Response(JSON.stringify(body), {
  status, headers: { 'content-type': 'application/json', ...headers },
})) as unknown as typeof fetch

// After five failed codes the host answers 429 even for the right code; the user is told to wait, not to recheck.
{
  const limited = await redeemPairingCredential('right-code', reply(429, { error: 'pairing_rate_limited' }, { 'retry-after': '42' }))
  assert.equal(limited.ok, false)
  assert.equal(limited.error, 'Too many pairing attempts — wait 42 seconds, then try again.')
  assert.doesNotMatch(limited.error ?? '', /check the code/)
  const once = await redeemPairingCredential('right-code', reply(429, { error: 'pairing_rate_limited' }, { 'retry-after': '1' }))
  assert.equal(once.error, 'Too many pairing attempts — wait 1 second, then try again.')
  const bare = await redeemPairingCredential('right-code', reply(429, {}))
  assert.equal(bare.error, 'Too many pairing attempts — wait a minute, then try again.', 'a reply without retry-after still says to wait')
  assert.equal(pairedToken(), null)
}

// Controls: wrong, used and expired codes, and a successful pairing, behave as before.
{
  assert.equal((await redeemPairingCredential('bad', reply(400, { error: 'invalid' }))).error, 'Pairing failed — check the code and try again.')
  assert.match((await redeemPairingCredential('used', reply(400, { error: 'already_consumed' }))).error ?? '', /already used/)
  assert.match((await redeemPairingCredential('old', reply(400, { error: 'expired' }))).error ?? '', /expired/)
  const paired = await redeemPairingCredential('good', reply(200, { sessionId: 's1', token: 'device-token', label: 'Laptop' }))
  assert.deepEqual(paired, { ok: true })
  assert.equal(pairedToken(), 'device-token')
}

console.log('remote pairing: a rate-limited redeem says to wait instead of to check the code')
