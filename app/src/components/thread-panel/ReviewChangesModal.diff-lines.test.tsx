import assert from 'node:assert/strict'
import { find, harness, jsx, load, nodes, text } from '../reading/reading-test-harness'

const seeded: string[] = [], views: unknown[] = []
const state = { setView: (view: unknown) => { views.push(view) }, seedComposer: (value: string) => { seeded.push(value) }, settings: { uiPreferences: { locale: 'en' } } }
const hooks = harness()
const { ReviewChangesModal } = load('src/components/thread-panel/ReviewChangesModal.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../../lib/store': { useStore: (selector: (input: typeof state) => unknown) => selector(state) }, '../../lib/icons': { Icon: 'icon' },
  '../../lib/fileicon': { FileGlyph: 'glyph' }, '../../lib/format': { basename: (path: string) => path.split('/').pop() }, './primitives': { STATUS_TINT: {} },
})
const diff = ['diff --git a/db/schema.sql b/db/schema.sql', 'index 1111111..2222222 100644', '--- a/db/schema.sql', '+++ b/db/schema.sql',
  '@@ -1,3 +1,3 @@', '--- old note', '+-- new note', ' select 1;', '----', '+++i;', '+---'].join('\n')
let closed = 0
const tree = hooks.render(() => ReviewChangesModal({ files: [{ path: 'db/schema.sql', status: 'M', additions: 3, deletions: 2, diff }], activePath: 'db/schema.sql',
  loading: false, error: null, onPick() {}, onClose: () => { closed++ }, threadId: 'synthetic-thread' }))
const rows = nodes(find(tree, (node) => node.type === 'pre')).filter((node) => node.type === 'div')
assert.equal(rows.length, 11)
const tone = (line: string) => {
  const row = rows.find((node) => text(node).endsWith(line))
  assert.ok(row, `diff line ${line} is rendered`)
  const name = String(row.props.className)
  return name.includes('text-positive') ? 'added' : name.includes('text-danger') ? 'removed' : name.includes('text-ink-3') ? 'header' : name.includes('text-accent') ? 'hunk' : 'context'
}
assert.deepEqual(['--- a/db/schema.sql', '+++ b/db/schema.sql', '@@ -1,3 +1,3 @@'].map(tone), ['header', 'header', 'hunk'], 'File headers keep their header tone')
assert.equal(tone('--- old note'), 'removed', 'A removed "-- old note" line is shown as removed, not as a file header')
assert.equal(tone('----'), 'removed', 'A removed "---" rule is shown as removed')
assert.equal(tone('+++i;'), 'added', 'An added "++i;" line is shown as added')
assert.equal(tone('+---'), 'added')
assert.equal(tone('+-- new note'), 'added')
assert.equal(tone('select 1;'), 'context')

find(tree, (node) => node.type === 'button' && node.props.title === 'Ask the agent why this file changed').props.onClick()
assert.equal(seeded.length, 1)
const excerpt = seeded[0].split('```diff\n')[1].split('\n```')[0].split('\n')
assert.deepEqual(excerpt, ['--- old note', '+-- new note', '----', '+++i;', '+---'], 'Ask why quotes every changed line and no file header')
assert.deepEqual(views, [{ name: 'thread', id: 'synthetic-thread' }]); assert.equal(closed, 1)
console.log('PASS changed lines starting with --- or +++ are coloured and quoted as changes, file headers stay headers')
