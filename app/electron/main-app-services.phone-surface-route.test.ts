import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { surfaceModelOverride } from './agent/provider-accounts'
import { isExternalProvider } from '../shared/provider-trust'

const source = readFileSync(new URL('./main-app-services.ts', import.meta.url), 'utf8')
const start = source.indexOf('  authorizeThread: '), end = source.indexOf('\n  markChatLocal:', start)
assert.ok(start > 0 && end > start, 'authorizeThread is wired into the phone host')
const expression = source.slice(start + '  authorizeThread: '.length, end).trim().replace(/,$/, '')
const output = ts.transpileModule(`const authorizeThread = ${expression}`, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText

const local = { id: 'tensorfold', name: 'TensorFold', baseUrl: 'http://localhost:18080/v1', apiKey: '', models: ['local-model'], kind: 'local' }
const cloud = { id: 'cloud', name: 'Cloud', transport: 'chat-completions', baseUrl: 'https://api.example.invalid/v1', apiKey: 'fixture-key', models: ['cloud-model'], kind: 'cloud' }
const authorize = (settings: Record<string, unknown>, providerId: string | null = null) => {
  const store = { settings: { providers: [local, cloud], ...settings }, threads: [{ id: 'chat-1', kind: 'chat', providerId, status: 'idle' }] }
  const collaborators = { exports: {}, store, HEADLESS_MODE: false, isExternalProvider, runtimeProvider: (provider: unknown) => provider, engineService: () => null, surfaceModelOverride }
  const names = Object.keys(collaborators)
  const run = new Function(...names, `${output}\nreturn authorizeThread`)(...Object.values(collaborators))
  return () => run('chat-1')
}

assert.equal(isExternalProvider(local as never), false)
assert.equal(isExternalProvider(cloud as never), true)
assert.doesNotThrow(authorize({ activeProviderId: 'cloud', activeModel: 'cloud-model', assistantProviderId: 'tensorfold', assistantModel: 'local-model' }), 'an unpinned chat routed to the local engine may get phone access')
assert.throws(authorize({ activeProviderId: 'tensorfold', activeModel: 'local-model', assistantProviderId: 'cloud', assistantModel: 'cloud-model' }), /built-in TensorFold engine/, 'an unpinned chat routed to a cloud model is refused')
assert.doesNotThrow(authorize({ activeProviderId: 'tensorfold', activeModel: 'local-model' }), 'without a chat route the active provider decides')
assert.throws(authorize({ activeProviderId: 'tensorfold', assistantProviderId: 'tensorfold', assistantModel: 'local-model' }, 'cloud'), /built-in TensorFold engine/, 'a pinned provider wins over the chat route')
console.log('PASS phone access resolves an unpinned chat through its chat surface route like a run does')
