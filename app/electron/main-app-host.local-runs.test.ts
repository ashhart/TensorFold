import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import ts from 'typescript'
import { surfaceModelOverride } from './agent/provider-accounts'

const source = readFileSync(new URL('./main-app-host.ts', import.meta.url), 'utf8')
const start = source.indexOf('  activeLocalRuns: '), end = source.indexOf('\n  learningBusy:', start)
assert.ok(start > 0 && end > start, 'activeLocalRuns is wired into the desktop mode runtime')
const expression = source.slice(start + '  activeLocalRuns: '.length, end).trim().replace(/,$/, '')
const output = ts.transpileModule(`const activeLocalRuns = ${expression}`, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText

type ThreadLike = { id: string; kind: 'chat' | 'task'; providerId?: string | null; status: string; workspace?: { kind: string } | null }
const countFor = (settings: Record<string, unknown>, threads: ThreadLike[], live: string[] = []): number => {
  const store = { settings: { providers: [], ...settings }, threads }
  const aborters = new Map(live.map((id) => [id, new AbortController()]))
  return new Function('exports', 'store', 'aborters', 'surfaceModelOverride', `${output}\nreturn activeLocalRuns`)({}, store, aborters, surfaceModelOverride)()
}

const unpinnedChat: ThreadLike = { id: 'chat-1', kind: 'chat', providerId: null, status: 'running' }
assert.equal(countFor({ activeProviderId: 'tensorfold', activeModel: 'local-model' }, [unpinnedChat]), 1, 'an unpinned chat on the active built-in engine is a local run')
assert.equal(countFor({ activeProviderId: 'tensorfold' }, [{ ...unpinnedChat, status: 'idle' }], ['chat-1']), 1, 'a live controller counts as a run')
assert.equal(countFor({ activeProviderId: 'cloud', assistantProviderId: 'tensorfold', assistantModel: 'local-model' }, [unpinnedChat]), 1, 'the chat surface route to the built-in engine is a local run')
assert.equal(countFor({ activeProviderId: 'cloud', assistantProviderId: 'tensorfold', assistantModel: 'local-model' }, [{ ...unpinnedChat, kind: 'task' }]), 0, 'a task uses the code surface, not the chat route')
assert.equal(countFor({ activeProviderId: 'tensorfold' }, [{ ...unpinnedChat, providerId: 'cloud' }]), 0, 'a thread pinned to another provider is not local')
assert.equal(countFor({ activeProviderId: 'tensorfold' }, [{ ...unpinnedChat, workspace: { kind: 'ssh' } }]), 0, 'an SSH workspace run is not local')
assert.equal(countFor({ activeProviderId: 'tensorfold' }, [{ ...unpinnedChat, providerId: 'tensorfold' }, { ...unpinnedChat, id: 'chat-2', status: 'idle' }]), 1)
console.log('PASS the tray local-run count resolves unpinned threads like the benchmark and compare guards')
