import assert from 'node:assert/strict'
import { jsx, load } from '../reading/reading-test-harness'

const { deriveActivity } = load('src/components/thread-panel/primitives.tsx', {
  'react/jsx-runtime': jsx, clsx: (...values: unknown[]) => values.filter(Boolean).join(' '), '../../lib/store': { useStore: () => () => {} },
  '../../lib/fileicon': { FileGlyph: 'span' }, '../../lib/format': { basename: (value: string) => value.split('/').pop() },
})
const tool = (id: string, item: Record<string, unknown>) => ({ id, kind: 'tool', ...item })
const activity = (timeline: unknown[]) => deriveActivity({ timeline, apiMessages: [] })

const patched = activity([
  tool('read', { tool: 'read_file', path: 'src/a.ts', state: 'ok' }),
  tool('patch', { tool: 'apply_patch', path: 'workspace', changedPaths: ['src/a.ts', 'src/b.ts'], state: 'ok' }),
  tool('refused', { tool: 'apply_patch', path: 'src/c.ts', changedPaths: ['src/c.ts'], state: 'error' }),
  tool('command', { tool: 'run_command', state: 'ok' }),
])
assert.deepEqual(patched.outputs, [{ path: 'src/a.ts', verb: 'Edited' }, { path: 'src/b.ts', verb: 'Edited' }],
  'Files a successful apply_patch changed are listed as outputs, never its workspace label or a refused patch')
assert.deepEqual(patched.sources, [], 'A file that was read and then patched is an output, not a source')
assert.equal(patched.commands, 1)

const created = activity([
  tool('write', { tool: 'write_file', path: 'src/new.ts', state: 'ok' }),
  tool('patch', { tool: 'apply_patch', path: 'src/new.ts', changedPaths: ['src/new.ts'], state: 'ok' }),
  tool('legacy', { tool: 'apply_patch', path: 'src/old.ts', state: 'ok' }),
  tool('edit', { tool: 'edit_file', path: 'src/d.ts', state: 'ok' }),
  tool('read', { tool: 'read_file', path: 'src/e.ts', state: 'ok' }),
])
assert.deepEqual(created.outputs, [{ path: 'src/new.ts', verb: 'Created' }, { path: 'src/d.ts', verb: 'Edited' }],
  'A patch keeps a created file as Created, and other tools are listed as before')
assert.deepEqual(created.sources, ['src/e.ts'])
console.log('PASS the work pane lists files changed by apply_patch as outputs')
