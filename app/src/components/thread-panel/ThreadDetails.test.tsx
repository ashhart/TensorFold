import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import ts from 'typescript'
import { renderToStaticMarkup } from 'react-dom/server'
import { reviewedLanguageImport } from '../preferences/language-test-fixture'
import * as threadWorkspace from '../../lib/thread-workspace'
import type { GitStatus, Thread } from '../../lib/types'

const compilerOptions = { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true }
const jsx = {
  jsx: (type: any, props: any, key: any) => React.createElement(type, { ...props, ...(key == null ? {} : { key }) }),
  jsxs: (type: any, props: any, key: any) => React.createElement(type, { ...props, ...(key == null ? {} : { key }) }),
  Fragment: React.Fragment,
}

const called: string[] = []
let gitToolsRendered = 0

function loadComponent(relFile: string, imports: Record<string, unknown>) {
  const mod = { exports: {} as any }
  const code = ts.transpileModule(readFileSync(path.join(__dirname, relFile), 'utf8'), { compilerOptions }).outputText
  new Function('require', 'module', 'exports', code)((id: string) => {
    const reviewed = reviewedLanguageImport(id, imports)
    if (reviewed.matched) return reviewed.value
    assert.ok(id in imports, `unexpected import ${id} in ${relFile}`)
    return imports[id]
  }, mod, mod.exports)
  return mod.exports
}

const fakeApi = {
  gitStatus: async () => { called.push('gitStatus'); return null },
  gitDiff: async () => { called.push('gitDiff'); return [] },
  listFiles: async () => { called.push('listFiles'); return [] },
  getWorktrees: async () => { called.push('getWorktrees'); return { branches: [], worktrees: [], current: null } },
  commit: async () => { called.push('commit'); return { ok: true } },
  revertFiles: async () => { called.push('revertFiles'); return { ok: true } },
  exec: async () => { called.push('exec'); return { code: 0, stdout: '', stderr: '' } },
}

const state = {
  settings: { remoteOrchestrators: [{ id: 'h1', name: 'Remote Box', enabled: true }], providers: [], approvalMode: 'ask' },
  status: {},
  approvals: {},
  jobs: [],
  projects: [],
  setView: () => {},
}
const useStore = (selector: any) => selector(state)

const sharedImports: Record<string, unknown> = {
  react: { useMemo: (fn: () => any) => fn(), useState: (init: any) => [typeof init === 'function' ? init() : init, () => {}] },
  'react/jsx-runtime': jsx,
  clsx: (...parts: any[]) => parts.filter(Boolean).join(' '),
  '../../lib/store': { useStore },
  '../../lib/icons': { Icon: () => null },
  '../../lib/fileicon': { FileGlyph: () => null },
  '../../lib/format': { formatDuration: () => '1s', basename: (p: string) => p.split('/').pop() ?? p },
  '../../lib/ipc': { api: fakeApi },
  '../../lib/thread-workspace': threadWorkspace,
  '../../lib/agentic-run-contract': { buildAgenticRunContract: () => ({ session: { state: 'idle' } }) },
  '../../lib/workbench-verdict': { workbenchPrReviewState: () => null },
  '../../lib/thread-agent-tree': { buildThreadAgentTree: () => ({ id: 'root', children: [] }), countThreadAgentNodes: () => 0 },
  '../ContextPreview': { ContextPreviewSection: () => null },
  './primitives': {
    workingLine: () => 'Idle',
    deriveActivity: () => ({ outputs: [], sources: [], commands: 0 }),
    FileRow: () => null,
    estTokens: () => 0,
    kfmt: (n: number) => String(n),
    labelize: (s: string) => s,
    PanelSection: ({ title, children }: any) => React.createElement('section', null, React.createElement('h3', null, title), children),
    STATUS_TINT: {},
  },
  './RunContractSummary': { RunContractSummary: () => null, SESSION_TINT: { idle: '' } },
  './WorkbenchDoneGate': { WorkbenchDoneGate: () => null },
  './AgentTreeView': { ThreadAgentTreeView: () => null },
  './EngineSection': { EngineSection: () => null },
  './TurnsSection': { TurnsSection: () => null },
  './ArtifactsSection': { ArtifactsSection: () => null },
  './HandoffSection': { HandoffSection: () => null },
  './RecapSection': { RecapSection: () => null },
  './PinsSection': { PinsSection: () => null },
  './NotepadSection': { NotepadSection: () => null },
  './DoomPlan': { DoomPlan: () => null },
  './ReviewChangesModal': { ReviewChangesModal: () => null },
  './GitToolsSection': {
    GitToolsSection: () => { gitToolsRendered++; return React.createElement('div', { 'data-git-tools': '1' }) },
  },
}

const { EnvironmentSection } = loadComponent('EnvironmentSection.tsx', sharedImports)
sharedImports['./EnvironmentSection'] = { EnvironmentSection }
const { ThreadDetails } = loadComponent('ThreadDetails.tsx', sharedImports)
const { FilesChangedCard } = loadComponent('FilesChangedCard.tsx', sharedImports)

const baseThread: Thread = {
  id: 't1', title: 'Remote task', kind: 'task', cwd: '/tmp/shared-path', providerId: null, model: null,
  status: 'idle', createdAt: 1, updatedAt: 2, apiMessages: [], timeline: [], orchestratorHostId: 'h1',
}
const fakeGit: GitStatus = { branch: 'main', files: [{ path: 'README.md', status: 'M', additions: 1, deletions: 0 }], additions: 1, deletions: 0 }

const remoteMarkup = renderToStaticMarkup(React.createElement(ThreadDetails, { thread: baseThread, git: fakeGit, onChanged: () => {} }))
assert.equal(gitToolsRendered, 0, 'GitToolsSection must not mount for an orchestrator-owned thread')
assert.match(remoteMarkup, /Remote Box/)
assert.match(remoteMarkup, /Workspace tools run on the Orchestrator host/)

const remoteCard = renderToStaticMarkup(React.createElement(FilesChangedCard, { thread: baseThread, git: fakeGit, onChanged: () => {} }))
assert.equal(remoteCard, '', 'FilesChangedCard must not render local revert/diff controls for an orchestrator-owned thread')
assert.deepEqual(called, [], 'no local workspace IPC runs for an orchestrator-owned thread')

const localThread: Thread = { ...baseThread, id: 't2', orchestratorHostId: undefined }
renderToStaticMarkup(React.createElement(ThreadDetails, { thread: localThread, git: fakeGit, onChanged: () => {} }))
assert.equal(gitToolsRendered, 1, 'local task threads keep GitToolsSection')

console.log('ThreadDetails orchestrator isolation tests passed')
