import assert from 'node:assert/strict'
import { basename } from './format'
import { threadPlace } from './thread-row'
import { stepLabel } from './turn-blocks'
import type { TimelineItem } from './types'

// Drive-letter and UNC paths name their last segment, like the POSIX paths beside them.
assert.equal(basename('C:\\work\\web-dashboard'), 'web-dashboard')
assert.equal(basename('C:\\work\\web-dashboard\\'), 'web-dashboard')
assert.equal(basename('d:/work/api/src/App.tsx'), 'App.tsx')
assert.equal(basename('C:\\repo/src\\main.ts'), 'main.ts')
assert.equal(basename('\\\\build-share\\projects\\zora'), 'zora')
assert.equal(basename('C:\\'), 'C:')

// POSIX paths are unchanged, including a filename that contains a backslash.
assert.equal(basename('/srv/work/web-dashboard'), 'web-dashboard')
assert.equal(basename('/srv/work/web-dashboard/'), 'web-dashboard')
assert.equal(basename('notes/a\\b.txt'), 'a\\b.txt')
assert.equal(basename('/'), '/')
assert.equal(basename(''), '')

// The sidebar place and the live step label use it for Windows task folders and tool paths.
assert.equal(threadPlace({ kind: 'task', cwd: 'C:\\work\\web-dashboard', projectId: null }, null), 'web-dashboard')
const edit = { id: 'e1', kind: 'tool', tool: 'edit_file', path: 'C:\\work\\web-dashboard\\src\\App.tsx', state: 'running' } as TimelineItem
assert.equal(stepLabel(edit, 'en'), 'Editing App.tsx')

console.log('format windows basename: ok')
