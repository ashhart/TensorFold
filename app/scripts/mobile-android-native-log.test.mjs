import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawnSync } from 'node:child_process'

// The stand-in Gradle is a POSIX shell script, which Windows cannot run directly, so only POSIX runs it.
if (process.platform === 'win32') {
  console.log('mobile Android QA log: skipped on Windows (POSIX Gradle stand-in)')
} else {
  // The public QR fixture link names a private-LAN host, a fictional one-time code and an all-zero pin.
  const { link } = JSON.parse(fs.readFileSync(path.resolve('mobile/src/fixtures/pairing-qr.json'), 'utf8'))
  const credential = new URLSearchParams(new URL(link).hash.slice(1)).get('pair')
  const half = Math.floor(credential.length / 2)
  const scratch = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'tensorfold-android-log-')))
  try {
    const root = path.join(scratch, 'mobile')
    for (const folder of ['scripts', 'android', '.expo/native-smoke']) fs.mkdirSync(path.join(root, folder), { recursive: true })
    fs.copyFileSync(path.resolve('mobile/scripts/verify-android-native.mjs'), path.join(root, 'scripts/verify-android-native.mjs'))
    fs.writeFileSync(path.join(root, '.expo/native-smoke/connection.json'), JSON.stringify({ pairingLink: link }))
    // A stand-in Gradle prints the code in two writes a second apart, so it reaches the script as two chunks.
    const gradle = path.join(root, 'android/gradlew')
    fs.writeFileSync(gradle, `#!/bin/sh
printf 'stderr link %s\\n' '${link}' >&2
printf 'instrumentation code %s' '${credential.slice(0, half)}'
sleep 1
printf '%s accepted\\n' '${credential.slice(half)}'
printf 'BUILD SUCCESSFUL'
`, { mode: 0o755 })
    const result = spawnSync(process.execPath, [path.join(root, 'scripts/verify-android-native.mjs')], { cwd: scratch, encoding: 'utf8', timeout: 60_000 })
    assert.equal(result.status, 0, result.stderr)
    const log = fs.readFileSync(path.join(root, '.expo/native-smoke/android-native.log'), 'utf8')
    assert.equal(log.includes(credential), false, 'A one-time code split across output chunks must still be redacted')
    assert.match(log, /instrumentation code \[disposable credential\] accepted/)
    assert.match(log, /stderr link \[disposable pairing link\]/)
    assert.ok(log.includes('BUILD SUCCESSFUL'), 'The last unterminated line is kept')
  } finally { fs.rmSync(scratch, { recursive: true, force: true }) }
  console.log('mobile Android QA log: pairing codes split across output chunks are redacted')
}
