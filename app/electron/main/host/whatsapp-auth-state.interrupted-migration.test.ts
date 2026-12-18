import assert from 'node:assert/strict'
import { existsSync, mkdirSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs'
import { mkdtemp } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

const home = await mkdtemp(path.join(os.tmpdir(), 'tensorfold-whatsapp-interrupted-'))
process.env.VONTRA_HOME = home
const { overwriteAndUnlink, readProtectedJson, writeProtectedJson } = await import('../../store.ts')
const { authFolderFor, createProtectedWhatsAppAuthState } = await import('./whatsapp-auth-state.ts')

const B = { BufferJSON: { replacer: (_key: string, value: unknown) => value, reviver: (_key: string, value: unknown) => value }, initAuthCreds: () => ({ registered: false }) }
const folder = authFolderFor(home, 'wa_interrupted')
mkdirSync(folder, { recursive: true, mode: 0o700 })
writeFileSync(path.join(folder, 'creds.json'), JSON.stringify({ registered: true, me: { id: 'synthetic-me' } }), { mode: 0o600 })
writeFileSync(path.join(folder, 'session-user-1.json'), JSON.stringify({ secret: 'LEGACY-SESSION-SENTINEL' }), { mode: 0o600 })
const outside = path.join(home, 'outside.json')
writeFileSync(outside, '{"kept":true}')
let failOnce = true
const deps = { readProtected: readProtectedJson, writeProtected: writeProtectedJson, now: () => 1,
  shredFile: async (file: string) => { if (failOnce) { failOnce = false; throw new Error('synthetic shred failure') } await overwriteAndUnlink(file) } }

await assert.rejects(() => createProtectedWhatsAppAuthState(B, home, 'wa_interrupted', deps), /synthetic shred failure/)
assert.equal(existsSync(path.join(folder, 'creds.json')), true, 'the interrupted migration left its plaintext behind')
symlinkSync(outside, path.join(folder, 'session-link.json'))
const resumed = await createProtectedWhatsAppAuthState(B, home, 'wa_interrupted', deps)
assert.equal(resumed.state.creds.me.id, 'synthetic-me', 'the protected copy written before the failure is used')
assert.equal(existsSync(path.join(folder, 'creds.json')), false, 'leftover plaintext creds are shredded once the protected copy verifies')
assert.equal(existsSync(path.join(folder, 'session-user-1.json')), false, 'leftover plaintext Signal keys are shredded too')
assert.equal(readFileSync(outside, 'utf8'), '{"kept":true}', 'a linked entry is never followed')
console.log('PASS WhatsApp auth: plaintext left by an interrupted migration is shredded on the next protected open')
