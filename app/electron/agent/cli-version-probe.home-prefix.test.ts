import assert from 'node:assert/strict'
import { classifyVersionProbe, shortProblem } from './cli-version-probe'

const HOME = '/srv/al'

assert.equal(shortProblem('error: config at /srv/alice/.tool is invalid', HOME), 'error: config at /srv/alice/.tool is invalid')
assert.equal(shortProblem('cannot read /srv/al-backup/bin/tool', `${HOME}/`), 'cannot read /srv/al-backup/bin/tool')
assert.equal(shortProblem('error: config at /srv/al/.tool is invalid', HOME), 'error: config at ~/.tool is invalid')
assert.equal(shortProblem("cd '/srv/al' failed; HOME=/srv/al.", HOME), "cd '~' failed; HOME=~.")
const WIN = 'C:\\Profiles\\al'
assert.equal(shortProblem(`cannot read ${WIN}\\.tool`, WIN), 'cannot read ~\\.tool')
assert.equal(shortProblem(`cannot read ${WIN}\\.tool`, `${WIN}\\`), 'cannot read ~\\.tool')
assert.equal(shortProblem(`cd "${WIN}" failed`, WIN), 'cd "~" failed')
assert.equal(shortProblem(`cannot read ${WIN}ice\\.tool`, WIN), `cannot read ${WIN}ice\\.tool`)
assert.equal(shortProblem(`cannot read ${WIN}-backup\\bin`, `${WIN}\\`), `cannot read ${WIN}-backup\\bin`)
assert.deepEqual(
  classifyVersionProbe({ code: 1, stdout: '', stderr: 'tool: /srv/alice/.config/tool.json: permission denied\n' }, HOME),
  { version: null, problem: 'tool: /srv/alice/.config/tool.json: permission denied' },
)
console.log('cli-version-probe home prefix: ok')
