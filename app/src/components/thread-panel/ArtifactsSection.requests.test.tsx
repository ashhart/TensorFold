import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, settle, text } from '../reading/reading-test-harness'

const artifact = (id: string) => ({ id, title: id, kind: 'report', redaction: 'not_required', provenance: { turn: 1 } }) as any
const preview = (id: string) => ({ meta: `${id} metadata`, excerpt: `${id} contents`, truncated: false })

function mount() {
  const hooks = harness(), requested: string[] = [], pending: Record<string, { resolve: (value: unknown) => void; reject: (error: unknown) => void }> = {}
  let thread = { id: 'preview-thread', updatedAt: 1 } as any
  const api = {
    listArtifacts: async () => [artifact('A'), artifact('B')],
    previewArtifact: (id: string) => { requested.push(id); return new Promise((resolve, reject) => { pending[id] = { resolve, reject } }) },
    redactArtifact: async () => {},
  }
  const { ArtifactsSection } = load('src/components/thread-panel/ArtifactsSection.tsx', {
    react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...names: unknown[]) => names.filter(Boolean).join(' '),
    '../../lib/artifact-preview': { detectPreviewableArtifact: () => null, isPreviewableArtifactRecord: () => false, telemetryFromTimeline: () => null },
    '../../lib/icons': { Icon: 'icon' }, '../../lib/ipc': { api }, '../reading/ArtifactPreviewModal': { ArtifactPreviewModal: 'preview-modal' },
    './primitives': { PanelSection: 'panel-section' },
  })
  const render = () => { const tree = hooks.render(() => ArtifactsSection({ thread })); hooks.flush(); return tree }
  const select = (id: string) => find(render(), (node) => node.type === 'button' && text(node) === id).props.onClick()
  const shown = () => nodes(render()).filter((node) => node.type === 'pre').map(text)
  const meta = () => text(find(render(), (node) => node.type === 'div' && node.props.className === 'mb-1 text-[11px] text-ink-4'))
  const errorText = () => text(find(render(), (node) => node.type === 'p') ?? null)
  const settled = async () => { await settle(); render() }
  const setThread = (next: any) => { thread = next; render() }
  return { hooks, requested, pending, render, select, shown, meta, errorText, settled, setThread }
}

const late = mount()
late.render(); await late.settled()
late.select('A'); late.select('B')
assert.deepEqual(late.requested, ['A', 'B'])
late.pending.B.resolve(preview('B')); await late.settled()
assert.deepEqual(late.shown(), ['B contents'])
assert.equal(late.meta(), 'B metadata')
late.pending.A.resolve(preview('A')); await late.settled()
assert.deepEqual(late.shown(), ['B contents'], 'An older preview cannot replace the newest selection')
late.hooks.cleanup()

const failure = mount()
failure.render(); await failure.settled()
failure.select('A'); failure.select('B')
failure.pending.B.resolve(preview('B')); await failure.settled()
failure.pending.A.reject(new Error('Synthetic older preview failure')); await failure.settled()
assert.deepEqual(failure.shown(), ['B contents'])
assert.equal(failure.errorText(), '', 'An older rejection stays silent')
failure.select('A'); await failure.settled()
assert.deepEqual(failure.shown(), [], 'A new selection clears the previously displayed preview')
failure.pending.A.reject(new Error('Synthetic current preview failure')); await failure.settled()
assert.equal(failure.errorText(), 'Synthetic current preview failure', 'The current request still reports its failure')
failure.hooks.cleanup()

const closed = mount()
closed.render(); await closed.settled()
closed.select('A'); closed.select('B')
closed.pending.B.resolve(preview('B')); await closed.settled()
closed.select('B'); await closed.settled()
closed.pending.A.resolve(preview('A')); await closed.settled()
assert.deepEqual(closed.shown(), [], 'A closed preview stays closed when an older request finishes')
closed.hooks.cleanup()

const moved = mount()
moved.render(); await moved.settled()
moved.select('A')
moved.setThread({ id: 'other-thread', updatedAt: 1 }); await moved.settled()
moved.pending.A.resolve(preview('A')); await moved.settled()
assert.deepEqual(moved.shown(), [], 'A thread change invalidates the pending preview')
moved.hooks.cleanup()

const unmounted = mount()
unmounted.render(); await unmounted.settled()
unmounted.select('B')
unmounted.hooks.cleanup()
unmounted.pending.B.resolve(preview('B')); await unmounted.settled()
assert.deepEqual(unmounted.shown(), [], 'Unmount invalidates the pending preview')
console.log('The last artifact selection owns late preview results and errors')
