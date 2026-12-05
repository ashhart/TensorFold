import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'

// IPC registration needs Electron's ipcMain and node-pty, so the handler bodies are checked as source.
const source = readFileSync(path.join(__dirname, 'terminal-runtime.ts'), 'utf8')
const body = (channel: string) => {
  const start = source.indexOf(`handle('${channel}'`)
  assert.ok(start >= 0, `${channel} is registered`)
  const end = source.indexOf('\n  })', start)
  return source.slice(start, end)
}

// Every terminal read checks the caller's role before it reads a session, a CLI or the store.
for (const channel of ['terminal:listClis', 'terminal:listCliTools', 'terminal:list', 'terminal:restorable', 'terminal:backlog', 'terminal:since']) {
  const handler = body(channel)
  const gate = handler.indexOf("requireSecurityRole('operator'")
  assert.ok(gate > 0, `${channel} requires the operator role`)
  for (const read of ['live.', 'store.', 'cliToolStatuses(', 'ownedLive(', 'projectExists(']) {
    const at = handler.indexOf(read)
    assert.ok(at < 0 || gate < at, `${channel} checks the role before ${read}`)
  }
}

// Output and listings answer only for sessions of the project the caller names.
assert.match(body('terminal:backlog'), /ownedLive\(payload\?\.sessionId, payload\?\.projectId\)/, 'backlog reads only a session of the named project')
assert.match(body('terminal:since'), /const t = ownedLive\(payload\?\.sessionId, payload\?\.projectId\)/, 'since reads and acknowledges only a session of the named project')
assert.doesNotMatch(body('terminal:backlog') + body('terminal:since'), /live\.get\(/, 'no read takes a session by id alone')
assert.match(body('terminal:list'), /if \(!projectExists\(projectId\)\) return \[\]/, 'a project that does not exist lists no sessions')
assert.match(source, /const ownedLive = [^\n]*\n[^\n]*projectExists\(projectId\)[^\n]*\n[^\n]*t\?\.session\.projectId === projectId \? t : undefined/, 'a session of another project is not returned')

// The preload and every renderer call site send the session's own project.
const app = path.join(__dirname, '..', '..', '..')
const preload = readFileSync(path.join(app, 'electron', 'preload.ts'), 'utf8')
assert.match(preload, /terminalBacklog: \(sessionId: string, projectId: string\): Promise<string> => ipcRenderer\.invoke\('terminal:backlog', \{ sessionId, projectId \}\)/)
assert.match(preload, /ipcRenderer\.invoke\('terminal:since', \{ sessionId, projectId, since \}\)/)
const xterm = readFileSync(path.join(app, 'src', 'components', 'terminals', 'useXterm.ts'), 'utf8')
assert.match(xterm, /api\.terminalBacklog\(sessionId, projectId\)/, 'a re-opened pane names its session\'s project')
const composer = readFileSync(path.join(app, 'src', 'components', 'composer', 'useComposerWorkspace.ts'), 'utf8')
assert.match(composer, /api\.terminalBacklog\(activeTerminalSession\.id, activeTerminalSession\.projectId\)/, 'a terminal reference names its session\'s project')

console.log('ok: terminal reads are role-gated and scoped to the named project')
