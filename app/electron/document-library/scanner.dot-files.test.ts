// Run: node electron/document-library/scanner.dot-files.test.ts
import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { DocumentConnectorSettings } from '../agent/types'
import { collectCandidates, scanDocumentSnapshot } from './scanner'

const root = await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-scan-dot-files-'))
try {
  await fs.writeFile(path.join(root, 'notes.md'), '# Notes\nvisible evidence')
  await fs.writeFile(path.join(root, '.draft.md'), '# Draft\nhidden evidence')
  await fs.mkdir(path.join(root, '.github'))
  await fs.writeFile(path.join(root, '.github', 'guide.md'), '# Guide\nworkflow evidence')
  const source = { id: 'dot-files', label: 'Dot files', path: root, kind: 'dir' as const, enabled: true, createdAt: 1, updatedAt: 1, lastSyncAt: null }

  const inventory = await collectCandidates(source, 1, 100)
  assert.deepEqual(inventory.files.map(file => path.relative(root, file)), [path.join('.github', 'guide.md'), 'notes.md'])
  assert.deepEqual(inventory.outcomes.map(item => [item.relativePath, item.status, item.retryable]), [['.draft.md', 'skipped', true]])

  const settings: DocumentConnectorSettings = { sources: [source], maxDocuments: 10, maxDocumentBytes: 100_000, lastSyncAt: null }
  const scan = await scanDocumentSnapshot(settings)
  const summary = scan.sources[0].lastScan!
  assert.equal(summary.failed, 0, 'a dot-file the evidence check always refuses is not reported as a failed read')
  assert.equal(summary.ready, 2)
  assert.equal(summary.skipped, 1)
  assert.deepEqual(scan.documents.map(item => item.relativePath).sort(), [path.join('.github', 'guide.md'), 'notes.md'])
  console.log('PASS scanner: dot-files inside a folder source are skipped, not collected and then failed')
} finally { await fs.rm(root, { recursive: true, force: true }) }
