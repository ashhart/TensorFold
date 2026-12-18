import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { assertRepoPackageManager } from './check-package-manager.mjs'

const tmp = await mkdtemp(path.join(os.tmpdir(), 'npmrc-effective-setting-'))
try {
  await writeFile(path.join(tmp, 'package.json'), JSON.stringify({ packageManager: 'npm@10.9.8' }))
  await writeFile(path.join(tmp, 'package-lock.json'), '{}')
  for (const source of [
    'ignore-scripts=true\nignore-scripts=false\n',
    'ignore-scripts=true\r\nignore-scripts = false\r\n',
    'ignore-scripts=true\nignore-scripts=\n',
  ]) {
    await writeFile(path.join(tmp, '.npmrc'), source)
    await assert.rejects(() => assertRepoPackageManager(tmp), /lifecycle scripts are denied/)
  }
  for (const source of [
    'ignore-scripts=true\n',
    'ignore-scripts=false\nignore-scripts=true\n',
    'ignore-scripts=false\r\n  ignore-scripts = true\r\n',
    '# ignore-scripts=false\nignore-scripts=true\n; ignore-scripts=false\n',
  ]) {
    await writeFile(path.join(tmp, '.npmrc'), source)
    assert.equal((await assertRepoPackageManager(tmp)).version, '10.9.8')
  }
} finally {
  await rm(tmp, { recursive: true, force: true })
}
console.log('PASS package-manager validation uses the final ignore-scripts assignment')
