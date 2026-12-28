import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'

const handlers = new Map<string, (...args: any[]) => any>()
const store: any = { artifacts: [] }
let persisted = 0, release!: (text: string) => void
const imports: Record<string, unknown> = {
  '../../agent/security': { auditPreview: (value: unknown) => String(value) },
  './audit': { auditEvent: async () => {}, requireSecurityRole() {} },
  './ipc': { handle: (name: string, fn: any) => handlers.set(name, fn) },
  '../../agent/suggestions': { skillSuggestionDiff() {} },
  '../../agent/web-fetch-vetting': { markLocalComposerPayload: (payload: object) => payload },
  '../../agent/artifacts': {
    MAX_INLINE_ARTIFACT_CHARS: 1_000,
    artifactPathAccessKind: () => 'local',
    redactArtifactRecord: (artifact: any, content: string | null) => ({ artifact: { ...artifact, redaction: 'redacted', redactionReport: [{ count: 1 }] }, content: content && content.replace('secret', '[redacted]') }),
    artifactPreview() {}, artifactsForThread() {},
  },
  '../../agent/artifact-files': { readArtifactTextBounded: async () => '', readArtifactTextPrefix: () => new Promise<string>((resolve) => { release = resolve }) },
  '../state': { store },
}
const module = { exports: {} as any }
const source = ts.transpileModule(readFileSync('electron/main/host/misc-ipc.ts', 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
new Function('require', 'module', 'exports', source)((id: string) => { assert.ok(id in imports, `unexpected import ${id}`); return imports[id] }, module, module.exports)
module.exports.registerMiscIpc({ persistArtifacts: () => { persisted++ } })
const card = (id: string, extra: object = {}) => ({ id, title: id, inlineText: null, path: null, provenance: {}, ...extra })
const redact = async (id: string, during: () => void) => {
  const pending = handlers.get('artifacts:redact')!({}, id)
  for (let i = 0; i < 10 && !release; i++) await Promise.resolve()
  during()
  release('a secret line'); release = undefined as any
  return pending
}

// An agent run files a new artifact at the front during the read: the redacted copy replaces its own record.
store.artifacts = [card('a0', { inlineText: 'kept' }), card('a1', { path: '/synthetic-root/notes.md' })]
const next = await redact('a1', () => { store.artifacts = [card('fresh', { inlineText: 'new' }), ...store.artifacts] })
assert.deepEqual(store.artifacts.map((a: any) => a.id), ['fresh', 'a0', 'a1'])
assert.equal(store.artifacts[2], next)
assert.equal(next.inlineText, 'a [redacted] line')
assert.equal(next.path, null)
assert.equal(persisted, 1)

// A delete or purge during the read is not undone by a late write of the redacted copy.
for (const during of [() => { store.artifacts = store.artifacts.filter((a: any) => a.id !== 'a2') }, () => { store.artifacts = [] }]) {
  store.artifacts = [card('a0', { inlineText: 'kept' }), card('a2', { path: '/synthetic-root/other.md' })]
  const before = store.artifacts.length
  await assert.rejects(() => redact('a2', during), /changed during redaction/)
  assert.ok(store.artifacts.length < before)
  assert.ok(!store.artifacts.some((a: any) => a?.id === 'a2'))
  assert.ok(Object.keys(store.artifacts).every((key) => store.artifacts[key]))
}
assert.equal(persisted, 1)
console.log('PASS artifacts:redact writes the redacted copy to its own record after the file read')
