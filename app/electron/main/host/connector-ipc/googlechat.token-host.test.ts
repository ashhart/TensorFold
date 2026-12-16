import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { isSecretMask, SECRET_MASK } from '../../../agent/settings-secrets'
import { stampSecretRotations } from '../../../agent/secret-rotation'

const output = ts.transpileModule(readFileSync(new URL('./googlechat.ts', import.meta.url), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
const original = { id: 'chat', label: 'Chat', enabled: true, webhookUrl: '', accessToken: 'fixture-chat-token', baseUrl: '', allowedChannels: '', lastSyncAt: null, lastError: null, createdAt: 0, updatedAt: 0 }
const update = async (patch: Record<string, unknown>, stored: Record<string, unknown> = {}) => {
  const handlers = new Map<string, Function>(), store: any = { settings: { googlechat: { sources: [{ ...original, ...stored }] } } }
  const imports: Record<string, unknown> = {
    '../../../agent/security': { isSecretMask }, '../../../agent/secret-rotation': { stampSecretRotations },
    '../../../store': { saveSettings: async () => {} }, '../../state': { store }, '../audit': { requireSecurityRole() {} },
    '../connector-event-spine': { publicConnectorSettings: () => ({}) },
  }
  const loaded = { exports: {} as any }
  new Function('require', 'module', 'exports', output)((name: string) => imports[name] ?? {}, loaded, loaded.exports)
  loaded.exports.registerGoogleChatIpc({ handle: (name: string, action: Function) => handlers.set(name, action), spine: {}, syncQueue: {} })
  await handlers.get('googlechat:updateSource')!({}, { id: 'chat', patch })
  return store.settings.googlechat.sources[0]
}

// The stored bearer token is never sent to an API host it was not saved for.
assert.equal((await update({ baseUrl: 'https://chat.example.invalid/v1' })).accessToken, '', 'a new API host without a token clears the stored one')
assert.equal((await update({ baseUrl: 'https://chat.example.invalid/v1', accessToken: SECRET_MASK })).accessToken, '', 'a new API host with the masked token clears the stored one')
assert.equal((await update({ baseUrl: '' }, { baseUrl: 'https://chat.example.invalid/v1' })).accessToken, '', 'moving back to the default host clears the stored token')
const moved = await update({ baseUrl: 'https://chat.example.invalid/v1', accessToken: 'fixture-new-token' })
assert.equal(moved.baseUrl, 'https://chat.example.invalid/v1')
assert.equal(moved.accessToken, 'fixture-new-token', 'a new token typed with the new host is kept')

// Edits that keep the same API host keep the token.
for (const patch of [{ label: 'Renamed' }, { enabled: false }, { accessToken: SECRET_MASK }, { baseUrl: ' ', accessToken: SECRET_MASK }]) {
  assert.equal((await update(patch)).accessToken, 'fixture-chat-token', JSON.stringify(patch))
}
assert.equal((await update({ baseUrl: 'https://chat.example.invalid/v1/' }, { baseUrl: 'https://chat.example.invalid/v1' })).accessToken, 'fixture-chat-token', 'a trailing slash is the same host')
console.log('PASS googlechat:updateSource keeps a stored access token bound to its API host')
