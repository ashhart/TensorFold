import assert from 'node:assert/strict'
import { createConversationSearchClient } from '../../lib/conversation-search-client'
import * as events from './search-events'
import * as filters from '../../../shared/conversation-search-filters'
import { searchFiltersFromDraft, emptySearchFilterDraft } from './search-filter-draft'
import { find, jsx, load, settle } from '../reading/reading-test-harness'

function harness() {
  const values: any[] = [], dependencies: any[][] = [], effects: (() => void)[] = [], cleanups: any[] = []
  let cursor = 0
  const changed = (index: number, deps?: any[]) => !deps || !dependencies[index] || deps.some((value, position) => value !== dependencies[index][position])
  const hooks: any = {
    useState(initial: any) { const index = cursor++; if (!(index in values)) values[index] = typeof initial === 'function' ? initial() : initial; return [values[index], (next: any) => { values[index] = typeof next === 'function' ? next(values[index]) : next }] },
    useRef(initial: any) { const index = cursor++; return values[index] ??= { current: initial } },
    useMemo(build: any, deps: any[]) { const index = cursor++; if (changed(index, deps)) { values[index] = build(); dependencies[index] = deps }; return values[index] },
    useEffect(effect: any, deps?: any[]) { const index = cursor++; if (changed(index, deps)) { effects.push(() => { cleanups[index]?.(); cleanups[index] = effect() }); if (deps) dependencies[index] = deps } },
  }
  return { hooks, render<T>(build: () => T): T { cursor = 0; return build() }, flush() { while (effects.length) effects.shift()!() }, cleanup() { cleanups.forEach((cleanup) => cleanup?.()) } }
}
const original = new Map(['window', 'document', 'setTimeout', 'clearTimeout'].map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)]))
const listeners = new Map<string, Set<any>>(), timers = new Map<number, () => void>()
let serial = 0
const win = { addEventListener(name: string, callback: any) { if (!listeners.has(name)) listeners.set(name, new Set()); listeners.get(name)!.add(callback) }, removeEventListener(name: string, callback: any) { listeners.get(name)?.delete(callback) }, dispatchEvent(event: any) { listeners.get(event.type)?.forEach((callback) => callback(event)) } }
const stubs = { window: win, document: { body: {}, querySelector: () => null, getElementById: () => null }, setTimeout: (callback: () => void) => { const id = ++serial; timers.set(id, callback); return id }, clearTimeout: (id: number) => timers.delete(id) }
for (const [key, value] of Object.entries(stubs)) Object.defineProperty(globalThis, key, { configurable: true, writable: true, value })
const tickTimers = () => { const callbacks = [...timers.values()]; timers.clear(); callbacks.forEach((callback) => callback()) }

try {
  const pending: Array<{ request: any; resolve(result: any): void }> = [], opened: string[] = [], revealed: string[] = []
  const store: any = { view: { name: 'thread', id: 'current-thread' }, projects: [], threads: [], openThread: (id: string) => opened.push(id), setNotice() {} }
  const hooks = harness()
  const { ConversationSearchHost } = load('src/components/search/ConversationSearchHost.tsx', {
    './SearchFilterControls': { SearchFilterControls: 'filter-controls' }, './search-filter-draft': { searchFiltersFromDraft, emptySearchFilterDraft }, '../../../shared/conversation-search-filters': filters,
    react: hooks.hooks, 'react/jsx-runtime': jsx, 'react-dom': { createPortal: (node: any) => node },
    '../../lib/preferences/hooks': { useUiText: () => () => 'Search messages' }, '../../lib/ipc': { api: { platform: 'browser', conversationSearch: (request: any) => new Promise((resolve) => pending.push({ request, resolve })) } },
    '../../lib/store': { useStore: Object.assign((select: any) => select(store), { getState: () => store }) }, '../../lib/conversation-search-client': { createConversationSearchClient },
    '../navigation/useAccessibleDialog': { useAccessibleDialog() {} }, '../ui': { Button: 'button' }, './SearchResultRow': { SearchResultRow: 'result-row' },
    './search-events': { ...events, revealConversationMatch: (match: any) => { revealed.push(match.itemId) } },
  })
  const render = () => hooks.render(() => ConversationSearchHost({}))
  const commit = async () => { render(); hooks.flush(); await settle(); return render() }
  const input = () => find(render(), (node) => node.type === 'input' && node.props.role === 'combobox')
  const match = (threadId: string, itemId: string) => ({ threadId, title: `Synthetic ${threadId}`, kind: 'chat', projectId: null, updatedAt: 1, itemId, source: 'timeline', excerpt: 'needle', highlights: [{ start: 0, end: 6 }], score: 1 })
  let prevented = 0
  const press = (key: string, keyCode: number, nativeEvent: { isComposing?: boolean; keyCode?: number }, eventKeyCode: number | undefined = keyCode) => {
    input().props.onKeyDown({ key, keyCode: eventKeyCode, nativeEvent, preventDefault() { prevented++ } })
    return render()
  }
  const active = () => input()?.props['aria-activedescendant']

  render(); hooks.flush()
  events.requestConversationSearch({ scope: 'all', query: 'needle' }); await commit(); tickTimers(); await commit()
  assert.equal(pending.length, 1)
  assert.equal(pending[0].request.query, 'needle')
  pending[0].resolve({ query: 'needle', scope: 'all', matches: [match('matched-thread', 'matched-item'), match('other-thread', 'other-item')], omitted: 0, truncated: false })
  await settle(); const tree = await commit()
  assert.ok(find(tree, (node) => node.type === 'result-row' && node.props.match.threadId === 'matched-thread'), 'The match is rendered before any key is sent')
  assert.equal(active(), 'conversation-search-result-0')

  const composing: Array<[string, { isComposing?: boolean; keyCode?: number }, number | undefined]> = [
    ['native isComposing', { isComposing: true, keyCode: 13 }, 13],
    ['event keyCode 229', { isComposing: false, keyCode: 13 }, 229],
    ['native keyCode 229', { keyCode: 229 }, undefined],
  ]
  for (const [label, nativeEvent, keyCode] of composing) {
    for (const key of ['Enter', 'ArrowDown', 'ArrowUp']) {
      const after = press(key, 13, nativeEvent, keyCode)
      assert.ok(after, `${label} ${key} keeps the search dialog open`)
      assert.deepEqual([opened, revealed, prevented], [[], [], 0], `${label} ${key} neither opens a result nor prevents the IME default`)
      assert.equal(input().props.value, 'needle')
      assert.equal(active(), 'conversation-search-result-0', `${label} ${key} leaves the active result unchanged`)
    }
  }

  press('ArrowDown', 40, { isComposing: false, keyCode: 40 })
  assert.equal(active(), 'conversation-search-result-1', 'Ordinary ArrowDown still moves the active result')
  press('ArrowUp', 38, { isComposing: false, keyCode: 38 })
  assert.equal(active(), 'conversation-search-result-0', 'Ordinary ArrowUp still moves the active result')
  assert.equal(prevented, 2)
  const closed = press('Enter', 13, { isComposing: false, keyCode: 13 })
  assert.deepEqual(opened, ['matched-thread'], 'Ordinary Enter opens the active match')
  assert.deepEqual(revealed, ['matched-item'])
  assert.equal(prevented, 3)
  assert.equal(closed, null, 'Opening a match closes search')
  hooks.cleanup()
  console.log('IME composition keys stay in conversation search; ordinary Enter and arrows still navigate')
} finally {
  for (const [key, descriptor] of original) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor)
    else delete (globalThis as any)[key]
  }
}
