// Run: jiti src/lib/activity-grouping.apply-patch.test.ts
import assert from 'node:assert/strict'
import { activityGroupLabel, groupToolRuns } from './activity-grouping'
import type { TimelineItem } from './types'

// A single-file apply_patch result is titled with its file; a multi-file one is titled "Patch".
const timeline = [
  { id: 'p1', kind: 'tool', tool: 'apply_patch', state: 'ok', title: 'src/a.ts', path: 'src/a.ts' },
  { id: 'p2', kind: 'tool', tool: 'apply_patch', state: 'ok', title: 'src/b.ts', path: 'src/b.ts' },
  { id: 'p3', kind: 'tool', tool: 'apply_patch', state: 'ok', title: 'Patch', path: 'workspace' },
] as TimelineItem[]

const groups = groupToolRuns(timeline)
assert.equal(groups.length, 1)
assert.equal(activityGroupLabel(groups[0]), 'Patch files · 3 patches', 'the run is not labelled with src/a.ts')
assert.equal(activityGroupLabel(timeline.slice(0, 1)), 'Patch files · 1 patch')

console.log('activity-grouping: a run of patches is labelled as patches, not as its first file')
