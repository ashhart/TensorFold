import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawnSync } from 'node:child_process'

// The stand-in xcrun is a POSIX shell script, which Windows cannot run directly, so only POSIX runs it.
if (process.platform === 'win32') {
  console.log('mobile native pinning check: skipped on Windows (POSIX xcrun stand-in)')
} else {
  // A stand-in xcrun on PATH: no SDK, compiler or simulator is used, and TMPDIR points at a private folder.
  const scratch = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'tensorfold-pinning-scratch-')))
  try {
    const bin = path.join(scratch, 'bin'); const temp = path.join(scratch, 'tmp')
    fs.mkdirSync(bin); fs.mkdirSync(temp)
    const xcrun = path.join(bin, 'xcrun')
    const script = path.resolve('mobile/scripts/verify-native-pinning.mjs')
    const run = (compiler, args = ['fixture-simulator']) => {
      fs.writeFileSync(xcrun, `#!/bin/sh
case "$1" in
  --sdk) echo /fixture-sdk ;;
  swiftc) ${compiler} ;;
  simctl) echo 'PASS: fixture checks' ;;
  *) exit 2 ;;
esac
`, { mode: 0o755 })
      return spawnSync(process.execPath, [script, ...args], { encoding: 'utf8', timeout: 60_000, env: { ...process.env, PATH: `${bin}${path.delimiter}${process.env.PATH}`, TMPDIR: temp } })
    }
    const left = () => fs.readdirSync(temp).filter(name => name.startsWith('tensorfold-native-pinning-'))
    const built = 'out=""; prev=""; for a in "$@"; do if [ "$prev" = -o ]; then out="$a"; fi; prev="$a"; done; : > "$out"'
    const passed = run(built)
    assert.equal(passed.status, 0, passed.stderr)
    assert.match(passed.stdout, /PASS: fixture checks/)
    assert.deepEqual(left(), [], 'A passing run removes its copied source and compiled checker')
    const failed = run('echo "fixture compile error" >&2; exit 1')
    assert.notEqual(failed.status, 0)
    assert.deepEqual(left(), [], 'A compile failure removes its scratch folder too')
    const missing = run(built, [])
    assert.match(missing.stderr, /already booted iOS simulator UUID/)
    assert.deepEqual(left(), [], 'A missing simulator argument creates no scratch folder')
  } finally { fs.rmSync(scratch, { recursive: true, force: true }) }
  console.log('mobile native pinning check: its scratch folder is removed on every exit path')
}
