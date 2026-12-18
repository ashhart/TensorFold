import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { isSecretMask, SECRET_MASK } from '../../../agent/settings-secrets'
import { stampSecretRotations } from '../../../agent/secret-rotation'

const output = ts.transpileModule(readFileSync(new URL('./email.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const original = { id: 'mail', kind: 'imap', label: 'Mail', path: '', enabled: true, host: 'imap.example.invalid', port: 993, tls: true, user: 'fixture', password: 'fixture-mail-password', createdAt: 0, updatedAt: 0, lastSyncAt: null }
const update = async (patch: Record<string, unknown>) => {
  const handlers = new Map<string, Function>(), store: any = { settings: { email: { sources: [{ ...original }] } } }
  const imports: Record<string, unknown> = {
    '../../../agent/security': { isSecretMask }, '../../../agent/secret-rotation': { stampSecretRotations },
    '../../../store': { saveSettings: async () => {} }, '../../state': { store }, '../audit': { requireSecurityRole() {} },
    '../connector-event-spine': { publicConnectorSettings: () => ({}) },
  }
  const loaded = { exports: {} as any }
  new Function('require', 'module', 'exports', output)((name: string) => imports[name] ?? {}, loaded, loaded.exports)
  loaded.exports.registerEmailIpc({ handle: (name: string, action: Function) => handlers.set(name, action), spine: {}, emailTransport: {} })
  await handlers.get('email:updateSource')!({}, { id: 'mail', patch })
  return store.settings.email.sources[0]
}

// The stored IMAP password is never sent to a server, TLS mode, port or login it was not saved for.
for (const [change, patch] of [['host', { host: 'other.example.invalid' }], ['TLS mode', { tls: false }], ['port', { port: 1993 }], ['login', { user: 'someone-else' }], ['kind', { kind: 'maildir' }]] as const) {
  assert.equal((await update(patch)).password, '', `a ${change} change without a new password clears the stored one`)
  assert.equal((await update({ ...patch, password: SECRET_MASK })).password, '', `a ${change} change with the masked password clears the stored one`)
}
const moved = await update({ host: 'other.example.invalid', password: 'fixture-new-password' })
assert.equal(moved.host, 'other.example.invalid')
assert.equal(moved.password, 'fixture-new-password', 'a new password typed with the new server is kept')

// Edits that keep the same endpoint keep the password.
for (const patch of [{ label: 'Renamed' }, { enabled: false }, { channelPrompt: 'Be brief.' }, { host: ' IMAP.example.invalid ', password: SECRET_MASK }]) {
  assert.equal((await update(patch)).password, 'fixture-mail-password', JSON.stringify(patch))
}
console.log('PASS email:updateSource keeps a stored IMAP password bound to its server endpoint')
