import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { linuxSandboxArgv, planLinuxMounts } from './linux-sandbox'

const root = mkdtempSync(path.join(realpathSync(tmpdir()), 'linux-sandbox-alias-'))
try {
  const cwd = path.join(root, 'ws')
  const real = path.join(root, 'usr', 'lib')
  mkdirSync(cwd, { recursive: true })
  mkdirSync(real, { recursive: true })
  const lib = path.join(root, 'lib')
  const lib64 = path.join(root, 'lib64')
  symlinkSync(real, lib)
  symlinkSync(real, lib64)
  const options = { allowCwdWrite: false, allowNetwork: false, extraReadRoots: [lib, lib64] }
  const argv = linuxSandboxArgv(cwd, options)
  const links = argv.flatMap((arg, i) => (arg === '--symlink' && argv[i + 1] === real ? [argv[i + 2]] : []))
  assert.deepEqual(links, [lib, lib64], 'every name of a shared directory stays visible')
  const mounts = planLinuxMounts(cwd, options).filter((mount) => mount.path === real)
  assert.deepEqual(mounts, [{ mode: 'ro', path: real }], 'the shared directory is mounted once')
  console.log('linux sandbox alias links: ok')
} finally {
  rmSync(root, { recursive: true, force: true })
}
