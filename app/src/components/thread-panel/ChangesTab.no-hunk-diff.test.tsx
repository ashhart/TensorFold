import assert from 'node:assert/strict'
import * as threadChanges from '../../lib/thread-changes'
import { find, harness, jsx, load, nodes, settle, text } from '../reading/reading-test-harness'

const gitFiles = [
  { path: 'assets/logo.png', status: 'M', diff: 'diff --git a/assets/logo.png b/assets/logo.png\nindex 1111111..2222222 100644\nBinary files a/assets/logo.png and b/assets/logo.png differ\n' },
  { path: 'run.sh', status: 'M', diff: 'diff --git a/run.sh b/run.sh\nold mode 100644\nnew mode 100755\n' },
  { path: 'notes.txt', status: 'M', diff: 'diff --git a/notes.txt b/notes.txt\n--- a/notes.txt\n+++ b/notes.txt\n@@ -1 +1 @@\n-old\n+new\n' },
]
const edit = [{ type: 'add', text: 'echo ready', newNo: 1 }]
const file = (path: string, editDiff: unknown) => ({ path, status: 'M', additions: 1, deletions: 0, editDiff })
const turns = [{ key: 'turn-1', turn: 1, prompt: 'Update the assets', files: [file('assets/logo.png', null), file('run.sh', edit), file('notes.txt', edit)] }]
const hooks = harness()
const { ChangesTab } = load('src/components/thread-panel/ChangesTab.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '),
  '../../lib/ipc': { api: { gitDiff: async () => gitFiles } }, '../../lib/icons': { Icon: 'icon' }, '../../lib/fileicon': { FileGlyph: 'file-glyph' },
  '../../lib/thread-changes': threadChanges, './DiffView': { DiffView: 'diff-view' },
})
const render = () => hooks.render(() => ChangesTab({ thread: { id: 'thread-1' }, cwd: '/work/repo', workspace: null, turns }))
render(); hooks.flush(); await settle()
const tree = render()
const body = (path: string) => { const row = find(tree, (node) => node.props?.['data-path'] === path); assert.ok(row, `${path} is listed`); return row }
const shownDiff = (path: string) => nodes(body(path)).find((node) => node.type === 'diff-view')?.props.diff
assert.equal(shownDiff('assets/logo.png'), undefined, 'A binary change is not drawn as an empty diff box')
assert.match(text(body('assets/logo.png')), /No text diff for this file\./, 'A binary change says it has no text diff')
assert.deepEqual(shownDiff('run.sh'), edit, 'A mode-only change falls back to the thread\'s own edit of the file')
assert.deepEqual(shownDiff('notes.txt')?.map((line: any) => line.type), ['hunk', 'del', 'add'], 'A text change still shows the git diff')
console.log('PASS a git diff with no hunks falls back to the thread edit or the no-text-diff note')
