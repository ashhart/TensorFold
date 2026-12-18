import assert from 'node:assert/strict'
import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { loadStaticFile } from './remote-static'

const base = await mkdtemp(path.join(os.tmpdir(), 'remote-static-'))
try {
  const dist = path.join(base, 'dist')
  const outside = path.join(base, 'outside')
  await mkdir(path.join(dist, 'assets', 'nested'), { recursive: true })
  await mkdir(outside)
  await writeFile(path.join(dist, 'index.html'), '<html>shell</html>')
  await writeFile(path.join(dist, 'assets', 'nested', 'app.3fa9c2d1.js'), 'console.log(1)')
  await writeFile(path.join(outside, 'secret.txt'), 'private')
  await writeFile(path.join(outside, 'index.html'), '<html>outside</html>')
  await symlink(outside, path.join(dist, 'linked'), 'dir')
  await symlink(path.join(outside, 'secret.txt'), path.join(dist, 'secret.txt'))

  assert.equal(await loadStaticFile(dist, '/linked/secret.txt'), null, 'a symlinked folder cannot read outside the root')
  assert.equal(await loadStaticFile(dist, '/linked/index.html'), null, 'nor serve another index.html through it')
  assert.equal(await loadStaticFile(dist, '/secret.txt'), null, 'a symlinked file stays refused')
  assert.equal((await loadStaticFile(dist, '/assets/nested/app.3fa9c2d1.js'))?.content.toString(), 'console.log(1)')
  assert.equal((await loadStaticFile(dist, '/settings'))?.content.toString(), '<html>shell</html>', 'SPA fallback still works')

  const aliasRoot = path.join(base, 'alias')
  await symlink(dist, aliasRoot, 'dir')
  assert.equal((await loadStaticFile(aliasRoot, '/'))?.content.toString(), '<html>shell</html>', 'a symlinked root itself is fine')
  assert.equal((await loadStaticFile(aliasRoot, '/assets/nested/app.3fa9c2d1.js'))?.contentType, 'text/javascript; charset=utf-8')
  assert.equal(await loadStaticFile(aliasRoot, '/linked/secret.txt'), null)
  console.log('Static serving refuses files reached through a symlinked folder inside the root')
} finally {
  await rm(base, { recursive: true, force: true })
}
