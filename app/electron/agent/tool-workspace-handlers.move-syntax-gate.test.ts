import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { executeWorkspaceTool } from './tool-workspace-handlers'

const cwd = await mkdtemp(path.join(os.tmpdir(), 'move-gate-'))
const ctx = { cwd } as any
const exists = (file: string) => stat(path.join(cwd, file)).then(() => true, () => false)
try {
  await writeFile(path.join(cwd, 'config.json'), '{\n  "port": 8080\n}\n')
  const broken = ['*** Begin Patch', '*** Update File: config.json', '*** Move to: settings.json', '@@', '-  "port": 8080', '+  "port": 8080,', '*** End Patch'].join('\n')
  const refused = await executeWorkspaceTool('apply_patch', { patch: broken }, ctx)
  assert.equal(refused?.ok, false, 'a moved file left unparseable is refused like an in-place update')
  assert.match(String(refused?.output), /settings\.json/)
  assert.equal(await exists('settings.json'), false)
  assert.equal(await readFile(path.join(cwd, 'config.json'), 'utf8'), '{\n  "port": 8080\n}\n')

  await writeFile(path.join(cwd, 'old.json'), '{ "a": 1, }\n')
  const rename = await executeWorkspaceTool('apply_patch', { patch: '*** Begin Patch\n*** Update File: old.json\n*** Move to: new.json\n*** End Patch' }, ctx)
  assert.equal(rename?.ok, true, 'a plain rename of an already broken file is not blocked')
  assert.equal(await exists('new.json'), true)

  const valid = ['*** Begin Patch', '*** Update File: config.json', '*** Move to: app.json', '@@', '-  "port": 8080', '+  "port": 9090', '*** End Patch'].join('\n')
  assert.equal((await executeWorkspaceTool('apply_patch', { patch: valid }, ctx))?.ok, true)
  assert.match(await readFile(path.join(cwd, 'app.json'), 'utf8'), /9090/)
} finally {
  await rm(cwd, { recursive: true, force: true })
}
console.log('PASS apply_patch syntax-checks an Update File that also moves the file')
