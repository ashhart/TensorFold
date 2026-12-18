import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'

function loadToolCard(stateRef: { current: any }): (props: any) => any {
  const source = readFileSync(path.join(process.cwd(), 'src/components/timeline.tsx'), 'utf8')
  const output = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true },
  }).outputText
  const store: any = (selector: (s: any) => any) => selector(stateRef.current)
  store.getState = () => stateRef.current
  const jsx = (type: any, props: any, key: any) => React.createElement(type, { ...props, ...(key == null ? {} : { key }) })
  const clsx = (...parts: any[]) => parts.flat().filter((p) => typeof p === 'string' && p.length > 0).join(' ')
  const imports: Record<string, any> = {
    react: { memo: (c: any) => c, useMemo: (fn: any) => fn(), useRef: (v: any) => ({ current: v }), useState: (v: any) => [v, () => {}] },
    'react/jsx-runtime': { jsx, jsxs: jsx, Fragment: React.Fragment },
    clsx: { __esModule: true, default: clsx },
    'react-markdown': { __esModule: true, default: () => null },
    'remark-gfm': { __esModule: true, default: () => null },
    './composer/MessageQuotes': { MessageQuoteAction: () => null },
    '../lib/preferences/useAuthoredText': { useAuthoredText: () => (text: string) => text },
    '../lib/markdown-citations': { remarkCitationAutolinks: () => null },
    '../lib/icons': { Icon: () => null },
    '../lib/fileicon': { FileGlyph: () => null },
    '../lib/highlight': { mdComponents: {} },
    './reading/math-markdown': { remarkBoundedMath: () => null },
    '../lib/store': { useStore: store },
    '../lib/activity-grouping': { reasoningDisplayState: () => ({}) },
    '../lib/ipc': { api: {} },
    '../lib/voice': { speakText() {}, speechSupported: () => false, stopSpeaking() {} },
    '../lib/diff-words': { pairWordDiffs: () => new Map() },
    './visualization': { VisualizationCard: () => null, splitVisualizationMarkdown: () => [] },
    '../lib/turn-blocks': { isEstimatedThroughputMeta: () => false, shortToolMeta: (m?: string) => m || '' },
    '../lib/artifact-preview': { telemetryFromStats: () => null },
    './reading/artifact-telemetry': { ArtifactTelemetryContext: { Provider: ({ children }: { children?: unknown }) => children } },
    './AttachmentChips': { AttachmentChips: () => null },
    './RenderErrorBoundary': { RenderErrorBoundary: ({ children }: { children?: unknown }) => children },
    './ApprovalCard': { formatApprovalSubjectForDisplay: (value: string) => value },
    '../lib/run-recovery': { runRecovery: () => null },
  }
  const module = { exports: {} as any }
  new Function('require', 'module', 'exports', output)((id: string) => {
    assert.ok(id in imports, `Unexpected ToolCard import: ${id}`)
    return imports[id]
  }, module, module.exports)
  return module.exports.ToolCard
}

const stateRef: {
  current: {
    resolveAppAction: () => Promise<void>
    view: { name: string; id?: string }
    threads: Array<{ id: string; orchestratorHostId?: string }>
  }
} = {
  current: {
    resolveAppAction: async () => {},
    view: { name: 'thread', id: 'local' },
    threads: [{ id: 'local' }, { id: 'projected', orchestratorHostId: 'synthetic-host' }],
  },
}
const ToolCard = loadToolCard(stateRef)
const inertItem = { id: 'tool-1', kind: 'tool', tool: 'read_file', title: 'Read', path: 'README.md', state: 'done' }
const proposalItem = {
  ...inertItem,
  id: 'tool-2',
  appAction: { kind: 'change_setting', state: 'pending', payload: { key: 'theme', value: 'dark' } },
}

// Local thread renders inert cards and retains Apply for pending setting proposals.
stateRef.current = { ...stateRef.current, view: { name: 'thread', id: 'local' } }
const localInert = renderToStaticMarkup(ToolCard({ item: inertItem }))
assert.match(localInert, /README\.md/)
const localProposal = renderToStaticMarkup(ToolCard({ item: proposalItem }))
assert.match(localProposal, />Apply</)
assert.match(localProposal, />Dismiss</)

// Projected remote thread renders without throwing and omits the local Apply control.
stateRef.current = { ...stateRef.current, view: { name: 'thread', id: 'projected' } }
const projectedInert = renderToStaticMarkup(ToolCard({ item: inertItem }))
assert.match(projectedInert, /README\.md/)
const projectedProposal = renderToStaticMarkup(ToolCard({ item: proposalItem }))
assert.doesNotMatch(projectedProposal, />Apply</)
assert.doesNotMatch(projectedProposal, />Dismiss</)

// Non-thread views render cleanly without initializing threadId out of order and omit Apply.
stateRef.current = { ...stateRef.current, view: { name: 'home' } }
const homeInert = renderToStaticMarkup(ToolCard({ item: inertItem }))
assert.match(homeInert, /README\.md/)
const homeProposal = renderToStaticMarkup(ToolCard({ item: proposalItem }))
assert.doesNotMatch(homeProposal, />Apply</)

console.log('PASS ToolCard renders in local, projected and non-thread views without TDZ error')
