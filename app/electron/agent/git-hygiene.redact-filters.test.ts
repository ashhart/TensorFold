import assert from 'node:assert/strict'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { sanitizeGitHygieneFindings, scanGitHygiene } from './git-hygiene'

const root = await mkdtemp(path.join(tmpdir(), 'hygiene-redact-'))
try {
  const email = ['mara', 'corp.io'].join('@')
  const docs = ['help', 'example.com'].join('@')
  const volume = ['', 'Volumes', 'example', 'build'].join('/')
  const secret = ['fixture', 'private', 'value'].join('-')
  const files: Record<string, [string, string]> = {
    'config.ts': [
      `export const cfg = { API_KEY: process.env.API_KEY_VALUE, owner: '${email}', docs: '${docs}', out: '${volume}' }\n`,
      `export const cfg = { API_KEY: process.env.API_KEY_VALUE, owner: '[redacted-email]', docs: '${docs}', out: '${volume}' }\n`,
    ],
    '.env': [`API_KEY=${secret} # ask ${docs}\n`, `API_KEY= [redacted] # ask ${docs}\n`],
  }
  for (const [name, [before]] of Object.entries(files)) await writeFile(path.join(root, name), before, 'utf8')

  const report = await scanGitHygiene(root, '')
  const findings = report.findings.filter((f) => f.source === 'working_tree' && f.autoFixable && f.file! in files)
  assert.deepEqual(findings.map((f) => `${f.file}:${f.kind}`).sort(), ['.env:env_secret', 'config.ts:email'])

  await sanitizeGitHygieneFindings(root, findings)
  for (const [name, [, after]] of Object.entries(files)) {
    assert.equal(await readFile(path.join(root, name), 'utf8'), after, `${name}: only the reported values are redacted`)
  }
} finally {
  await rm(root, { recursive: true, force: true })
}
