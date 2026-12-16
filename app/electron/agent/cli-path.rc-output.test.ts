import assert from 'node:assert/strict'
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { computeAugmentedPath, loginShellPath } from './cli-path'

if (process.platform === 'win32') {
  assert.equal(loginShellPath(), '', 'Windows does not recover a POSIX login PATH')
} else {
  const dir = mkdtempSync(path.join(os.tmpdir(), 'cli-path-rc-'))
  const fakeShell = (name: string, body: string): string => {
    const file = path.join(dir, name)
    writeFileSync(file, `#!/bin/sh\n${body}\n`)
    chmodSync(file, 0o755)
    return file
  }
  const loginPath = '/srv/tools/bin:/usr/local/bin:/usr/bin:/bin'
  const savedShell = process.env.SHELL
  try {
    process.env.SHELL = fakeShell('noisy', `printf 'Last login: Tue on ttys001'\necho 'Welcome back'\nPATH=${loginPath} /bin/sh -c "$2"\necho 'bye'`)
    assert.equal(loginShellPath(), loginPath, 'rc output before and after the PATH is dropped')
    assert.equal(computeAugmentedPath('/usr/bin:/bin', loginShellPath()).split(':')[2], '/srv/tools/bin')

    process.env.SHELL = fakeShell('quiet', `PATH=${loginPath} exec /bin/sh -c "$2"`)
    assert.equal(loginShellPath(), loginPath, 'a quiet shell still yields its PATH')

    process.env.SHELL = fakeShell('broken', `echo 'no path here'\nexit 0`)
    assert.equal(loginShellPath(), '', 'output without the PATH yields nothing')

    process.env.SHELL = fakeShell('failing', `PATH=${loginPath} /bin/sh -c "$2"\nexit 3`)
    assert.equal(loginShellPath(), '', 'a failing shell yields nothing')
  } finally {
    if (savedShell === undefined) delete process.env.SHELL
    else process.env.SHELL = savedShell
    rmSync(dir, { recursive: true, force: true })
  }
}
