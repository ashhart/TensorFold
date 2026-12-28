// Run: jiti electron/agent/update-checker.freshness.test.ts
import assert from 'node:assert/strict'
import { assertUpdateManifestFresh, MAX_UNEXPIRING_MANIFEST_AGE_MS, MAX_UPDATE_MANIFEST_VALIDITY_MS } from './update-checker'

const now = Date.parse('2026-06-01T00:00:00Z')
const day = 24 * 60 * 60 * 1000
const iso = (ms: number) => new Date(ms).toISOString()

assert.doesNotThrow(() => assertUpdateManifestFresh({ publishedAt: iso(now - day), expiresAt: iso(now + 30 * day) }, now))
assert.doesNotThrow(() => assertUpdateManifestFresh({ publishedAt: iso(now - 10 * day), expiresAt: undefined }, now), 'older manifests without expiry stay valid for a bounded time')
assert.doesNotThrow(() => assertUpdateManifestFresh({ publishedAt: undefined, expiresAt: now + day }, now), 'epoch milliseconds are accepted')
assert.throws(() => assertUpdateManifestFresh({ publishedAt: iso(now - 40 * day), expiresAt: iso(now - 1) }, now), /expired/)
assert.throws(() => assertUpdateManifestFresh({ publishedAt: iso(now - MAX_UNEXPIRING_MANIFEST_AGE_MS - day), expiresAt: undefined }, now), /too old/)
assert.throws(() => assertUpdateManifestFresh({ publishedAt: undefined, expiresAt: undefined }, now), /missing a signed publish or expiry/)
assert.throws(() => assertUpdateManifestFresh({ publishedAt: iso(now + 3 * day), expiresAt: iso(now + 30 * day) }, now), /future/)
assert.throws(() => assertUpdateManifestFresh({ publishedAt: iso(now - day), expiresAt: iso(now - day + MAX_UPDATE_MANIFEST_VALIDITY_MS + day) }, now), /validity window/)
assert.throws(() => assertUpdateManifestFresh({ publishedAt: 'not a date', expiresAt: iso(now + day) }, now), /invalid publish/)
assert.throws(() => assertUpdateManifestFresh({ publishedAt: iso(now), expiresAt: { at: 1 } }, now), /invalid expiry/)
console.log('signed update manifests must be fresh')
