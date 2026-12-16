// Run: jiti src/lib/thread-recap.multi-file-patch.test.ts
import assert from 'node:assert/strict'
import { buildThreadRecap } from './thread-recap'
import type { TimelineItem } from './types'

// A multi-file apply_patch has no result path, so its item path is the `workspace` label target.
const timeline = [
  { id: 'u1', kind: 'user', text: 'Split the helpers.' },
  { id: 'p1', kind: 'tool', tool: 'apply_patch', state: 'ok', path: 'workspace', changedPaths: ['src/a.ts', 'src/b.ts'] },
  { id: 'e1', kind: 'tool', tool: 'edit_file', state: 'ok', path: 'src/c.ts', changedPaths: ['src/c.ts'] },
  { id: 'w1', kind: 'tool', tool: 'write_file', state: 'ok', path: 'src/legacy.ts' },
] as TimelineItem[]

const recap = buildThreadRecap(timeline)
assert.deepEqual(recap.filesChanged, ['src/a.ts', 'src/b.ts', 'src/c.ts', 'src/legacy.ts'], 'no "workspace" file is listed')
assert.match(recap.text, /4 files changed/)
assert.doesNotMatch(recap.text, /workspace/)

console.log('thread-recap: a multi-file patch credits its files, not the workspace label')
