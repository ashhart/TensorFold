import assert from 'node:assert/strict'
import { find, harness, jsx, load, text } from '../reading/reading-test-harness'
import * as annotationHelpers from '../../lib/thread-annotations'
import * as transcriptWindow from '../../lib/transcript-window'

const globals = globalThis as Record<string, unknown>
const saved = ['window', 'document', 'requestAnimationFrame'].map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)] as const)
const events = new EventTarget()
const frames: (() => void)[] = []
const reveals: string[] = []
const onReveal = (event: Event) => { reveals.push(event.type) }
Object.defineProperty(globalThis, 'window', { configurable: true, writable: true, value: events })
Object.defineProperty(globalThis, 'document', { configurable: true, writable: true, value: { getElementById: () => null } })
Object.defineProperty(globalThis, 'requestAnimationFrame', { configurable: true, writable: true, value: (callback: () => void) => frames.push(callback) })
const cleanups: (() => void)[] = []

try {
  const searchEvents = await import('../search/search-events')
  events.addEventListener(searchEvents.REVEAL_CONVERSATION_MATCH, onReveal)
  cleanups.push(() => events.removeEventListener(searchEvents.REVEAL_CONVERSATION_MATCH, onReveal))
  const rows = [{ id: 'old-item' }, ...Array.from({ length: 199 }, (_, index) => ({ id: `item-${index + 1}` }))]
    .map(({ id }) => ({ type: 'item', item: { id, kind: 'user', text: 'Fixture message' }, turn: {} }) as any)
  const pins = [
    { id: 'pin-one', itemId: 'old-item', label: 'Older pinned message', done: false, createdAt: 1 },
    { id: 'pin-two', itemId: 'item-199', label: 'Recent pinned message', done: false, createdAt: 2 },
  ]
  const thread = (pinned: typeof pins) => ({ id: 'thread-one', timeline: [], annotations: annotationHelpers.serializeAnnotations({ pinned, notes: '' }) }) as any

  const windowHooks = harness()
  cleanups.push(() => windowHooks.cleanup())
  const { useTranscriptWindow } = load('src/components/search/useTranscriptWindow.ts', {
    react: { ...windowHooks.hooks, useLayoutEffect: windowHooks.hooks.useEffect },
    '../../lib/transcript-window': transcriptWindow,
  })
  const windowCovers = (targetId: string | null, index: number) => {
    const result = windowHooks.render(() => useTranscriptWindow('thread-one', rows, targetId, { current: null }))
    windowHooks.flush()
    return result.segments.some((segment: any) => segment.kind === 'visible' && segment.start <= index && index < segment.end)
  }
  assert.equal(windowCovers(null, 0), false, 'the oldest row starts outside the mounted transcript page')

  const views: unknown[] = []
  const patches: unknown[] = []
  const state = { setView: (view: unknown) => { views.push(view) }, patchThread: async (...args: unknown[]) => { patches.push(args) } }
  const pinHooks = harness()
  cleanups.push(() => pinHooks.cleanup())
  const { PinsSection } = load('src/components/thread-panel/PinsSection.tsx', {
    react: pinHooks.hooks, 'react/jsx-runtime': jsx,
    clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
    '../../lib/store': { useStore: (selector: (value: typeof state) => unknown) => selector(state) },
    '../../lib/thread-annotations': annotationHelpers,
    '../../lib/icons': { Icon: () => null },
    './primitives': { PanelSection: 'panel-section' },
    '../search/search-events': searchEvents,
  })
  const render = (pinned = pins) => pinHooks.render(() => PinsSection({ thread: thread(pinned) }))
  const button = (tree: unknown, label: string) => {
    const node = find(tree, (item) => item.type === 'button' && (text(item) === label || item.props?.title === label))
    assert.ok(node, label)
    return node
  }
  const runFrames = () => { while (frames.length) frames.shift()!() }

  button(render(), 'Older pinned message').props.onClick()
  runFrames()
  const target = searchEvents.consumeConversationSearchTarget('thread-one')
  assert.ok(target, 'clicking an unmounted pin requests the shared reveal path')
  assert.equal(target.threadId, 'thread-one')
  assert.equal(target.itemId, 'old-item')
  assert.equal(target.origin, 'outline')
  assert.deepEqual(views, [{ name: 'thread', id: 'thread-one' }], 'one thread-navigation action')
  assert.deepEqual(patches, [], 'navigation does not edit annotations')
  assert.deepEqual(reveals, [searchEvents.REVEAL_CONVERSATION_MATCH])
  assert.equal(windowCovers(target.itemId, 0), true, 'the consumed pin target materializes the old page')
  console.log('  ok pin_navigation_reveals_an_unmounted_transcript_item')

  button(render(), 'Recent pinned message').props.onClick()
  runFrames()
  const recent = searchEvents.consumeConversationSearchTarget('thread-one')
  assert.equal(recent?.itemId, 'item-199', 'an already-mounted pin routes through the same reveal request')
  assert.equal(recent?.origin, 'outline')
  assert.equal(views.length, 2)
  console.log('  ok an already-mounted pin routes correctly')

  assert.equal(render([]), null, 'no pins renders nothing')
  console.log('  ok no pins renders null')

  button(render(), 'Mark done').props.onClick()
  const done = annotationHelpers.parseAnnotations((patches[0] as any[])[1].annotations)
  assert.equal((patches[0] as any[])[0], 'thread-one')
  assert.equal(done.pinned.find((pin) => pin.itemId === 'old-item')?.done, true)
  button(render(), 'Unpin').props.onClick()
  const unpinned = annotationHelpers.parseAnnotations((patches[1] as any[])[1].annotations)
  assert.deepEqual(unpinned.pinned.map((pin) => pin.itemId), ['item-199'])
  runFrames()
  assert.equal(searchEvents.consumeConversationSearchTarget('thread-one'), null, 'done and unpin do not navigate')
  assert.equal(views.length, 2)
  assert.equal(reveals.length, 2)
  console.log('  ok done and unpin keep their annotation patches without navigation')
} finally {
  for (const cleanup of cleanups.reverse()) cleanup()
  for (const [key, descriptor] of saved) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor)
    else delete globals[key]
  }
}
console.log('PinsSection navigation tests passed')
