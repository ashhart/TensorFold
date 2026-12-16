import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawnSync } from 'node:child_process'

// A disposable copy of the mobile tree layout, so a run that gets past the guard writes only into scratch.
const scratch = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'tensorfold-build-watch-')))
try {
  const root = path.join(scratch, 'mobile')
  fs.mkdirSync(path.join(root, 'scripts'), { recursive: true })
  fs.copyFileSync(path.resolve('mobile/scripts/build-watch.mjs'), path.join(root, 'scripts/build-watch.mjs'))
  fs.writeFileSync(path.join(root, 'package.json'), '{"private":true}\n')
  fs.writeFileSync(path.join(root, 'app.json'), '{"expo":{"ios":{"bundleIdentifier":"dev.example.fixture"}}}\n')
  const run = output => spawnSync(process.execPath, [path.join(root, 'scripts/build-watch.mjs'), output], { cwd: scratch, encoding: 'utf8', timeout: 60_000 })
  const refused = /Supply an absolute private output directory outside the app source/
  const unsafe = {
    'a path that climbs back into the app source': `${scratch}/elsewhere/../mobile/qa-build`,
    'the app source itself, spelled with a trailing separator': `${root}/`,
    'a folder that holds the app source': scratch,
  }
  for (const [name, output] of Object.entries(unsafe)) {
    const result = run(output)
    assert.notEqual(result.status, 0, name)
    assert.match(result.stderr, refused, name)
  }
  assert.equal(fs.existsSync(path.join(root, 'qa-build')), false, 'Nothing is created inside the app source')
  assert.equal(fs.existsSync(path.join(scratch, 'TensorFoldWatchQA.xcodeproj')), false, 'Nothing is written next to the app source')
  for (const output of ['relative/output', '']) assert.match(run(output).stderr, refused, `refused: ${JSON.stringify(output)}`)
  // A separate private folder passes the guard; the scratch copy then stops at its missing build tools.
  const outside = path.join(scratch, 'private-output')
  const allowed = run(outside)
  assert.doesNotMatch(allowed.stderr, refused)
  assert.equal(fs.existsSync(path.join(outside, 'TensorFoldWatchQA.xcodeproj')), true)
} finally { fs.rmSync(scratch, { recursive: true, force: true }) }
console.log('mobile build-watch: output folders inside, equal to or holding the app source are refused')
