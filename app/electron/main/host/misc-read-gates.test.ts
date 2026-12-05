import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'

// IPC registration needs Electron's ipcMain, so the handler bodies are checked as source.
const source = readFileSync(path.join(__dirname, 'misc-ipc.ts'), 'utf8')
const body = (channel: string) => {
  const start = source.indexOf(`handle('${channel}'`)
  assert.ok(start >= 0, `${channel} is registered`)
  const next = source.indexOf("handle('", start + 1)
  return source.slice(start, next < 0 ? source.length : next)
}

// Reads now need the role their mutating neighbours (trust, redact, delete) already need.
for (const channel of ['skills:project', 'suggestions:diff', 'artifacts:list', 'artifacts:preview', 'artifacts:export', 'observers:status', 'providerStatus:get']) {
  const handler = body(channel)
  const gate = handler.indexOf("requireSecurityRole('operator'")
  assert.ok(gate > 0, `${channel} requires the operator role`)
  for (const read of ['store.', 'projectSkills.', 'observerHub.', 'providerStatus.status', 'readArtifactText', 'artifactsForThread(']) {
    const at = handler.indexOf(read)
    assert.ok(at < 0 || gate < at, `${channel} checks the role before ${read}`)
  }
}
for (const channel of ['skills:trustProjectSkill', 'artifacts:redact', 'artifacts:delete']) {
  assert.match(body(channel), /requireSecurityRole\('operator'/, `${channel} keeps its operator gate`)
}
// The provenance check on path-backed artifacts stays ahead of every file read.
for (const channel of ['artifacts:preview', 'artifacts:export']) {
  const handler = body(channel)
  assert.ok(handler.indexOf('artifactPathAccessKind(artifact)') < handler.indexOf('readArtifactText'), `${channel} checks provenance before reading`)
}

console.log('ok: artifact, suggestion, skill, observer and provider-status reads are role-gated')
