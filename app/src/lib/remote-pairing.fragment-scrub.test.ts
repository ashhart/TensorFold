import assert from 'node:assert/strict'

// Browser shims, installed before the module under test is imported.
const storage = new Map<string, string>()
let href = 'https://h:8765/'
Object.defineProperty(globalThis, 'localStorage', {
  configurable: true,
  value: {
    getItem: (k: string) => storage.get(k) ?? null,
    setItem: (k: string, v: string) => { storage.set(k, v) },
    removeItem: (k: string) => { storage.delete(k) },
  },
})
Object.defineProperty(globalThis, 'window', {
  configurable: true,
  value: {
    get location() { return { href } },
    history: { replaceState: (_s: unknown, _t: string, url: string) => { href = url } },
    dispatchEvent: () => true,
  },
})
try {
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { userAgent: 'test-agent' } })
} catch {}

const { preparePairedSession, pairedToken } = await import('./remote-pairing')

const redeemed: string[] = []
const fetchImpl = (async (_url: RequestInfo | URL, init?: RequestInit) => {
  redeemed.push(JSON.parse(String(init?.body ?? '{}')).credential)
  return { ok: true, status: 200, json: async () => ({ token: 'tok-1', label: 'Phone' }) }
}) as unknown as typeof fetch

async function scrub(link: string): Promise<string> {
  storage.clear()
  href = link
  assert.equal(await preparePairedSession(fetchImpl), 'paired', link)
  assert.equal(pairedToken(), 'tok-1')
  return href
}

// The host issues "#pair=<credential>&pin=<sha256>": the credential goes and the pin stays a clean parameter.
assert.equal(await scrub('https://h:8765/#pair=cred%2F1&pin=ab12'), 'https://h:8765/#pin=ab12')
assert.equal(redeemed.at(-1), 'cred/1')

// The credential is removed wherever it sits among the other fragment parameters.
assert.equal(await scrub('https://h:8765/#pin=ab12&pair=cred-2'), 'https://h:8765/#pin=ab12')
assert.equal(await scrub('https://h:8765/#a=1&pair=cred-3&b=2'), 'https://h:8765/#a=1&b=2')

// A fragment holding only the credential leaves no "#", and a legacy query credential keeps the fragment.
assert.equal(await scrub('https://h:8765/#pair=cred-4'), 'https://h:8765/')
assert.equal(await scrub('https://h:8765/?pair=cred-5#pin=ab12'), 'https://h:8765/#pin=ab12')

console.log('remote-pairing fragment scrub: ok')
