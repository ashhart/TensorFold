import assert from 'node:assert/strict'
import { readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { find, harness, jsx, load } from './reading/reading-test-harness'

const spanish: Record<string, string> = {}
for (const name of readdirSync('src/lib/preferences/packs/es')) if (name.endsWith('.json')) Object.assign(spanish, JSON.parse(readFileSync(path.join('src/lib/preferences/packs/es', name), 'utf8')))
const thread = { id: 'chat-one', kind: 'chat', model: 'model-a', timeline: [], documentSourceIds: [], runRecovery: { state: 'failed', runId: 'run-one', message: 'The provider stopped answering.' } }
const state = {
  settings: { uiPreferences: { locale: 'es' }, providers: [], activeProviderId: null }, threads: [thread], tickets: [], status: {}, approvals: {}, jobs: [], projects: [],
  approve: () => {}, patchThread: () => {}, collapseToolRunsDefault: false, threadDockRequest: null,
}
const useStore = Object.assign((selector: (value: typeof state) => unknown) => selector(state), { getState: () => state })
const hooks = harness()
hooks.hooks.useLayoutEffect = hooks.hooks.useEffect
const stub = (id: string, ...names: string[]) => [id, Object.fromEntries(names.map((name) => [name, name]))]
const stubs = Object.fromEntries([
  stub('./documents/CollectionPicker', 'CollectionPicker'), stub('./search/ConversationOutline', 'ConversationOutline'), stub('./models/ModelHelperDialog', 'ModelHelperDialog'),
  stub('./run-recovery/RunOutcomeReviewDialog', 'RunOutcomeReviewDialog'), stub('./reading/ReadableExportDialog', 'ReadableExportDialog'), stub('./Composer', 'Composer'),
  stub('./ThreadPanel', 'ThreadPanel'), stub('./thread-panel/RunPlanCard', 'RunPlanCard'), stub('./ApprovalCard', 'ApprovalCard'), stub('./turn/TurnWorkRow', 'TurnWorkRow'),
  stub('./turn/EditedFilesCard', 'EditedFilesCard'), stub('./turn/TurnStatsLine', 'TurnStatsLine'), stub('./turn/TurnOutcome', 'TurnOutcome'), stub('./user-question/QuestionCard', 'QuestionCard'),
  stub('./bots/BotChatContext', 'BotChatContext'), stub('./bots/BotComposerSettings', 'BotComposerSettings'), stub('./BrandMark', 'BrandMark'),
])
const { ThreadView } = load('src/components/Thread.tsx', {
  ...stubs, react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
  './run-recovery/RunRecoveryCard': { RunRecoveryCard: 'run-recovery' }, './SentUserMessage': { SentUserMessage: 'sent-message', EarlierMessageRevisions: 'earlier-revisions' },
  './timeline': { AssistantMessage: 'assistant', CueBubble: 'cue', ErrorBlock: 'error', ToolCard: 'tool', VisualizationCard: 'visualization' },
  '../lib/message-quotes': { requestMessageQuote: () => {} }, './search/search-events': { requestConversationSearch: () => {} },
  './search/useTranscriptWindow': { useTranscriptWindow: () => ({ segments: [] }) }, './search/useConversationSearchTarget': { useConversationSearchTarget: () => ({ itemId: null, notice: null }) },
  '../lib/thread-approval': { threadPendingApproval: () => null }, '../lib/store': { useStore }, '../lib/ipc': { api: { platform: 'darwin' } }, '../lib/icons': { Icon: 'icon' },
  '../lib/turn-blocks': { buildTurnRows: () => [] }, '../lib/thread-annotations': { isPinned: () => false, parseAnnotations: () => [], pinMessage: () => [], serializeAnnotations: () => '', unpinMessage: () => [] },
  '../lib/thread-workspace': { effectiveThreadCwd: () => '', effectiveThreadWorkspace: () => null, threadUsesLocalWorkspaceTools: () => true }, '../lib/room-worker-effort': { activeRoomWorkerEffort: () => undefined },
  '../../shared/provider-trust': { isBuiltInProvider: () => false, isExternalProvider: () => false }, '../lib/engine': { useEngineStatus: () => null }, '../lib/chat-loading-phase': { builtinChatLoadingPhase: () => null },
})

function composer(label: string) {
  const attributes: Record<string, string> = { 'aria-label': label, 'data-vontra-composer': 'true' }
  let focused = 0
  const querySelector = (selector: string) => {
    const match = /^textarea\[([\w-]+)="([^"]*)"\]$/.exec(selector)
    return match && attributes[match[1]] === match[2] ? { focus: () => { focused++ } } : null
  }
  return { parent: { querySelector }, focused: () => focused }
}
function adjust(label: string) {
  const tree = hooks.render(() => ThreadView({ threadId: 'chat-one' }))
  const view = composer(label)
  find(tree, (node) => typeof node.props?.onScroll === 'function').ref.current = { parentElement: view.parent }
  find(tree, (node) => node.type === 'run-recovery').props.onEditRequest()
  return view.focused()
}

const translated = spanish['Message composer']
assert.ok(translated && translated !== 'Message composer', 'the Spanish pack translates the composer label')
assert.equal(adjust(translated), 1, 'Adjust request focuses the composer when its label is translated')
assert.equal(adjust('Message composer'), 1, 'Adjust request still focuses the English composer')
console.log('Adjust request finds the composer in every interface language')
