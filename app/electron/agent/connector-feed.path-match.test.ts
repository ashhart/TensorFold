import assert from 'node:assert/strict'
import { connectorMemoryCandidateDrafts, connectorMissionTriggers } from './connector-feed'
import { createMission } from './missions'
import type { ConnectorEvent, Project } from './types'

const now = 1_725_000_000_000
const project = (cwd: string): Project => ({ id: 'p1', name: 'Docs', cwd, memory: '', team: '', createdAt: now, updatedAt: now })
const docEvent = (path: string, priority: ConnectorEvent['priority'] = 'normal'): ConnectorEvent => ({
  id: `evt:${path}`, connectorId: 'docs', pluginName: 'Documents', action: 'document_indexed', direction: 'inbound',
  classification: 'document', priority, trustLevel: 'suggest', requiresApproval: false, approvalId: null,
  approvalStatus: null, resolvedAt: null, resolvedBy: null, title: 'Roadmap changed', summary: 'A local source changed.',
  actor: 'Documents', threadKey: 'docs:source:item', payloadKeys: ['path'], createdAt: now,
  sources: [{ id: `docs:${path}`, connectorId: 'docs', sourceId: 'project', itemId: 'roadmap.md', title: 'roadmap.md', path, excerpt: '', createdAt: now }],
})
const byPath = (cwd: string, path: string) => connectorMemoryCandidateDrafts([docEvent(path)], { projects: [project(cwd)] }).length === 1
const mission = (cwd: string) => ({ ...createMission({ title: 'Ship docs', objective: 'Keep docs current.', cwd }, now), status: 'running' as const })
const triggers = (cwd: string, path: string) => connectorMissionTriggers([docEvent(path, 'high')], [mission(cwd)]).length

assert.ok(byPath('D:\\Work\\vontra', 'D:\\Work\\vontra\\docs\\roadmap.md'), 'a Windows document inside the project is matched')
assert.ok(byPath('D:\\Work\\vontra\\', 'd:/work/vontra/roadmap.md'), 'separator style and drive-letter case do not matter')
assert.ok(byPath('\\\\nas\\team\\vontra', '\\\\NAS\\team\\vontra\\roadmap.md'), 'a UNC share folder is matched')
assert.ok(byPath('/workspace/vontra', '/workspace/vontra/docs/../roadmap.md'))
assert.ok(!byPath('D:\\Work\\vontra', 'D:\\Work\\vontra-old\\roadmap.md'), 'a sibling folder with the same prefix is not inside')
assert.ok(!byPath('D:\\Work\\vontra', 'D:\\Work\\vontra\\..\\secrets\\roadmap.md'), 'a Windows ".." path is not inside')
assert.ok(!byPath('/workspace/vontra', '/workspace/vontra/../secrets/roadmap.md'), 'a ".." path that leaves the project is not inside')
assert.ok(!byPath('/workspace/vontra', '/Workspace/Vontra/roadmap.md'), 'POSIX paths stay case-sensitive')
assert.ok(!byPath('/workspace/vontra', '/workspace/vontra\\roadmap.md'), 'a POSIX sibling file named "vontra\\roadmap.md" is not inside')
assert.ok(!byPath('/workspace/vontra', 'D:\\workspace\\vontra\\roadmap.md'), 'a Windows path is not inside a POSIX folder')

assert.equal(triggers('/workspace/vontra', '/workspace/vontra\\roadmap.md'), 0, 'a POSIX sibling file triggers nothing')
assert.equal(triggers('/workspace/vontra', '/workspace/vontra/../../etc/roadmap.md'), 0, 'a path that climbs out triggers nothing')
assert.equal(triggers('/workspace/vontra', '/workspace/vontra/roadmap.md'), 1)
assert.equal(triggers('D:\\Work\\vontra', 'd:/work/vontra/notes/roadmap.md'), 1, 'a Windows mission folder is triggered by its documents')
console.log('connector feed path-match tests passed')
