import assert from 'node:assert/strict'
import { statSync, writeFileSync } from 'node:fs'
import { chmod, mkdir, mkdtemp, rm, stat, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { buildComputerHelper, helperIsCurrent, helperPaths, readSources, sourceDigest } from './build-computer-helper.mjs'

const tmp = await mkdtemp(path.join(os.tmpdir(), 'helper-owner-executable-'))
try {
  const paths = helperPaths(tmp)
  await mkdir(path.join(paths.sourceDir, 'ComputerUseChecks/Sources/ComputerUseChecks'), { recursive: true })
  await writeFile(path.join(paths.sourceDir, 'main.swift'), 'print("fixture")\n')
  let compiles = 0
  const run = (command, args) => {
    if (command === 'xcrun' && args[0] === '--find') return { status: 0, stdout: 'swiftc\n' }
    if (command === 'xcrun' && args[0] === 'swiftc') {
      compiles++
      writeFileSync(args[args.indexOf('-o') + 1], 'helper fixture')
      return { status: 0 }
    }
    assert.equal(command, paths.binary)
    assert.deepEqual(args, ['--self-test'])
    if (!(statSync(command).mode & 0o100)) return { status: null, error: new Error('EACCES') }
    return { status: 0, stdout: '{"ok":true,"checks":1}\n' }
  }
  const build = () => buildComputerHelper({ root: tmp, platform: 'darwin', run, log: () => {} })
  assert.equal((await build()).compiled, true)
  const digest = sourceDigest(await readSources(paths.sourceDir))
  assert.equal(await helperIsCurrent(paths, digest), true)
  await chmod(paths.binary, 0o655)
  assert.equal(await helperIsCurrent(paths, digest), false, 'group/other execute cannot replace owner execute')
  assert.equal((await build()).compiled, true)
  assert.equal(compiles, 2)
  assert.equal((await stat(paths.binary)).mode & 0o777, 0o755)
  assert.equal((await build()).compiled, false)
  assert.equal(compiles, 2)
} finally {
  await rm(tmp, { recursive: true, force: true })
}
console.log('PASS cached helper without owner execute permission is rebuilt before its self-test')
