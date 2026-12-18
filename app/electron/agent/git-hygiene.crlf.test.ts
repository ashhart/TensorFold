import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { sanitizeGitHygieneFindings, scanGitHygiene } from './git-hygiene'

const root = await mkdtemp(path.join(tmpdir(), 'hygiene-crlf-'))
try {
  const email = ['mara', 'corp.io'].join('@')
  const secret = ['fixture', 'private', 'value'].join('-')
  const files: Record<string, [string, string]> = {
    'crlf.md': [
      `# Notes\r\nContact ${email} for access\r\n\r\nAPI_KEY=${secret}\r\nlast line\r\n`,
      '# Notes\r\nContact [redacted-email] for access\r\n\r\nAPI_KEY= [redacted]\r\nlast line\r\n',
    ],
    'mixed.md': [`one\r\ntwo ${email}\nthree\r\n`, 'one\r\ntwo [redacted-email]\nthree\r\n'],
    'lf.md': [`one\nAPI_KEY=${secret}\n`, 'one\nAPI_KEY= [redacted]\n'],
  }
  for (const [name, [before]] of Object.entries(files)) await writeFile(path.join(root, name), before, 'utf8')

  const report = await scanGitHygiene(root, '')
  const findings = report.findings.filter((f) => f.source === 'working_tree' && f.autoFixable && f.file! in files)
  assert.deepEqual([...new Set(findings.map((f) => `${f.file}:${f.line}`))].sort(), ['crlf.md:2', 'crlf.md:4', 'lf.md:2', 'mixed.md:2'])

  const result = await sanitizeGitHygieneFindings(root, findings)
  assert.deepEqual([...result.changedFiles].sort(), ['crlf.md', 'lf.md', 'mixed.md'])
  for (const [name, [, after]] of Object.entries(files)) {
    assert.equal(await readFile(path.join(root, name), 'utf8'), after, `${name} keeps its line endings and changes only the redacted lines`)
  }
} finally {
  await rm(root, { recursive: true, force: true })
}
