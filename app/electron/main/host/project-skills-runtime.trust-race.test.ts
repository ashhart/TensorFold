// Run: node electron/main/host/project-skills-runtime.trust-race.test.ts
import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { createProjectSkillsRuntime, PROJECT_SKILLS_DIR } from './project-skills-runtime'

const root = await mkdtemp(path.join(tmpdir(), 'vontra-skill-trust-race-'))
const project = { id: 'proj-race', cwd: root, workspace: null }
for (const name of ['alpha', 'bravo']) {
  await mkdir(path.join(root, PROJECT_SKILLS_DIR, name), { recursive: true })
  await writeFile(path.join(root, PROJECT_SKILLS_DIR, name, 'SKILL.md'), `---\nname: ${name}\ndescription: Synthetic ${name} skill.\n---\n\nSynthetic ${name} body.\n`)
}
let disk: any = null
const runtime = createProjectSkillsRuntime({ loadTrust: async () => disk, saveTrust: (registry) => { disk = JSON.parse(JSON.stringify(registry)) } })
const trusted = (views: { skill: { id: string }; trust: string }[]) => views.filter(view => view.trust === 'trusted').map(view => view.skill.id).sort()

try {
  await runtime.setProjectSkillTrust(project, 'alpha', true)
  // A revoke of alpha lands while the trust of bravo is still rescanning the repo for bravo's live hash.
  await Promise.all([runtime.setProjectSkillTrust(project, 'bravo', true), runtime.setProjectSkillTrust(project, 'alpha', false)])
  const views = await runtime.scanProjectSkills(project)
  assert.deepEqual(trusted(views), ['ps_proj-race_bravo'], 'the concurrent revoke of alpha is not undone by the trust of bravo')
  assert.deepEqual(runtime.cachedProjectSkills(project.id).map(skill => skill.id), ['ps_proj-race_bravo'])
  const restarted = createProjectSkillsRuntime({ loadTrust: async () => disk, saveTrust: () => {} })
  assert.deepEqual(trusted(await restarted.scanProjectSkills(project)), ['ps_proj-race_bravo'], 'the saved registry keeps the revoke too')
  console.log('PASS project skills: a trust change keeps a revoke made while it was rescanning')
} finally { await rm(root, { recursive: true, force: true }) }
