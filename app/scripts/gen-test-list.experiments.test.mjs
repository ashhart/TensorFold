import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

const root = await mkdtemp(path.join(os.tmpdir(), 'test-list-experiments-'))
const originalCwd = process.cwd(), originalLog = console.log
try {
  const files = ['electron/host.test.ts', 'src/view.test.tsx', 'scripts/build.test.mjs',
    'experiments/nested/behavior.test.ts', 'experiments/node_modules/ignored.test.ts']
  for (const file of files) {
    await mkdir(path.dirname(path.join(root, file)), { recursive: true })
    await writeFile(path.join(root, file), '')
  }
  let output = ''
  process.chdir(root)
  console.log = message => { output = String(message) }
  await import('./gen-test-list.mjs')
  const expected = files.filter(file => !file.includes('/node_modules/')).sort()
  assert.deepEqual(output.split(' && ').map(command => command.replace(/^jiti /, '')), expected)
} finally {
  process.chdir(originalCwd)
  console.log = originalLog
  await rm(root, { recursive: true, force: true })
}
console.log('Generated test list includes nested experiments and keeps dependency exclusions')
