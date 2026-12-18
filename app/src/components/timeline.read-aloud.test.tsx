import assert from 'node:assert/strict'
import type { VoiceSettings } from '../lib/types'
import { find, harness, jsx, load, text } from './reading/reading-test-harness'

const utterances: Utterance[] = []
let cancels = 0
class Utterance {
  onend: (() => void) | null = null
  onerror: ((event: { error: string }) => void) | null = null
  constructor(readonly text: string) { utterances.push(this) }
}
const savedWindow = Object.getOwnPropertyDescriptor(globalThis, 'window')
const savedUtterance = Object.getOwnPropertyDescriptor(globalThis, 'SpeechSynthesisUtterance')
Object.defineProperty(globalThis, 'window', { configurable: true, value: {
  speechSynthesis: { cancel: () => { cancels++ }, getVoices: () => [], speak: () => {} },
} })
Object.defineProperty(globalThis, 'SpeechSynthesisUtterance', { configurable: true, value: Utterance })
const speech = load('src/lib/voice.ts', { './ipc': { api: {} } })
const owners = { a: harness(), b: harness() }
const replies = { a: 'Reply A', b: 'Reply B' }
let owner = owners.a
const react = {
  memo: (component: unknown) => component,
  useState: (initial: unknown) => owner.hooks.useState(initial),
  useRef: (initial: unknown) => owner.hooks.useRef(initial),
  useMemo: (build: () => unknown) => owner.hooks.useMemo(build),
}
const voice = { enabled: true, ttsEnabled: true, ttsProvider: 'browser', rate: 1, pitch: 1, volume: 1,
  autoSummarizeBeforeRead: false } as VoiceSettings
const state = { settings: { voice } }
const useStore = Object.assign((select: (value: typeof state) => unknown) => select(state), { getState: () => state })
const { AssistantMessage } = load('src/components/timeline.tsx', {
  react, 'react/jsx-runtime': jsx,
  clsx: { __esModule: true, default: (...parts: unknown[]) => parts.filter((part) => typeof part === 'string').join(' ') },
  'react-markdown': { __esModule: true, default: () => null }, 'remark-gfm': { __esModule: true, default: () => null },
  './composer/MessageQuotes': { MessageQuoteAction: () => null },
  '../lib/preferences/useAuthoredText': { useAuthoredText: () => (source: string) => source },
  '../lib/markdown-citations': { remarkCitationAutolinks: () => null }, '../lib/icons': { Icon: () => null },
  '../lib/fileicon': { FileGlyph: () => null }, '../lib/highlight': { mdComponents: {} },
  './reading/math-markdown': { remarkBoundedMath: () => null }, '../lib/store': { useStore },
  '../lib/activity-grouping': { reasoningDisplayState: () => ({}) }, '../lib/ipc': { api: {} },
  '../lib/voice': speech,
  '../lib/diff-words': { pairWordDiffs: () => new Map() },
  './visualization': { VisualizationCard: () => null, splitVisualizationMarkdown: (markdown: string) => [{ type: 'markdown', text: markdown }] },
  '../lib/turn-blocks': { isEstimatedThroughputMeta: () => false, shortToolMeta: (meta?: string) => meta || '' },
  '../lib/artifact-preview': { telemetryFromStats: () => null },
  './reading/artifact-telemetry': { ArtifactTelemetryContext: { Provider: ({ children }: { children?: unknown }) => children } },
  './AttachmentChips': { AttachmentChips: () => null },
  './RenderErrorBoundary': { RenderErrorBoundary: ({ children }: { children?: unknown }) => children },
  './ApprovalCard': { formatApprovalSubjectForDisplay: (value: string) => value },
  '../lib/run-recovery': { runRecovery: () => null },
})


const render = (which: 'a' | 'b') => {
  owner = owners[which]
  return owner.render(() => AssistantMessage({ text: replies[which] }))
}
const labels = (which: 'a' | 'b') => {
  const tree = render(which)
  return ['Read', 'Brief', 'Stop'].filter((label) => find(tree, (node) => node.type === 'button' && text(node) === label))
}
const click = (which: 'a' | 'b', label: string) => {
  const button = find(render(which), (node) => node.type === 'button' && text(node) === label)
  assert.ok(button, `Reply ${which.toUpperCase()} shows ${label}`)
  button.props.onClick()
}

try {
  assert.deepEqual(labels('a'), ['Read', 'Brief'])
  click('a', 'Read')
  assert.deepEqual(labels('a'), ['Stop'])
  const first = utterances.at(-1)!
  replies.b = '![plot](plot.png)'
  assert.equal(speech.speechText(replies.b, voice), '')
  assert.equal(speech.speechText(replies.b, voice, true), '')
  const beforeRejected = cancels
  for (const action of ['Read', 'Brief']) {
    click('b', action)
    assert.deepEqual(labels('a'), ['Stop'], 'A keeps Stop when B has no speakable text')
    assert.deepEqual(labels('b'), ['Read', 'Brief'])
    assert.equal(cancels, beforeRejected, 'Rejected B never stops A')
    assert.equal(utterances.length, 1, 'Rejected B does not replace the active utterance')
  }
  replies.b = 'Reply B'
  click('b', 'Read')
  assert.equal(utterances.at(-1)!.text, 'Reply B')
  assert.deepEqual(labels('a'), ['Read', 'Brief'], 'The real voice lifecycle settles the replaced row')
  assert.deepEqual(labels('b'), ['Stop'])
  first.onerror?.({ error: 'interrupted' })
  first.onend?.()
  assert.deepEqual(labels('b'), ['Stop'], 'Late settlement of A does not release B')
  utterances.at(-1)!.onend?.()
  assert.deepEqual(labels('b'), ['Read', 'Brief'])
  click('a', 'Brief')
  assert.deepEqual(labels('a'), ['Stop'])
  click('b', 'Read')
  assert.deepEqual(labels('a'), ['Read', 'Brief'])
  const beforeStop = cancels
  click('b', 'Stop')
  assert.ok(cancels > beforeStop)
  assert.deepEqual(labels('b'), ['Read', 'Brief'])
  click('a', 'Read')
  utterances.at(-1)!.onerror?.({ error: 'synthesis-failed' })
  assert.deepEqual(labels('a'), ['Read', 'Brief'], 'Errors release the current row')
} finally {
  speech.stopSpeaking()
  if (savedWindow) Object.defineProperty(globalThis, 'window', savedWindow)
  else Reflect.deleteProperty(globalThis, 'window')
  if (savedUtterance) Object.defineProperty(globalThis, 'SpeechSynthesisUtterance', savedUtterance)
  else Reflect.deleteProperty(globalThis, 'SpeechSynthesisUtterance')
}
console.log('Read-aloud ownership follows accepted speech replacement and preserves Stop on rejected reads.')
