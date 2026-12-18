import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { DocumentProcessingQueue } from './processing'
import { makeDocumentSource } from '../agent/document-connector'

async function main() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-document-inventory-commit-'))
  process.env.VONTRA_HOME = path.join(root, 'profile')
  try {
    const folder = path.join(root, 'documents'); await fs.mkdir(folder)
    await fs.writeFile(path.join(folder, 'alpha.txt'), 'Amber lark evidence')
    await fs.writeFile(path.join(folder, 'tool.bin'), 'not a document')
    const settings = { sources: [makeDocumentSource(folder)], maxDocumentBytes: 8_192, maxDocuments: 20, lastSyncAt: null }
    const outcomes: string[] = []
    let refuse = true
    const queue = new DocumentProcessingQueue({
      directory: path.join(root, 'profile', 'library'),
      getSettings: () => settings,
      commit: async (_source, outcome) => {
        outcomes.push(`${outcome.relativePath}:${outcome.status}`)
        if (refuse && outcome.status !== 'ready') throw new Error('Managed library file limit reached; clear unused collections before retrying.')
      },
      read: async (_source, file) => ({ id: 'doc', sourceId: settings.sources[0].id, title: path.basename(file), path: file, relativePath: path.basename(file), content: 'Amber lark evidence', size: 19, modifiedAt: 1, revision: 'r1' } as any),
    })

    const started = await queue.control({ action: 'start' })
    assert.equal(started.jobs.length, 2)
    await queue.wait()
    const settled = await queue.snapshot()
    const alpha = settled.jobs.find(job => job.relativePath === 'alpha.txt')!
    const tool = settled.jobs.find(job => job.relativePath === 'tool.bin')!
    assert.equal(alpha.state, 'ready', 'A refused checkpoint for one file must not strand the queued files of the same scan')
    assert.ok(outcomes.includes('alpha.txt:ready'))
    assert.equal(tool.state, 'failed')
    assert.match(tool.error ?? '', /file limit reached/)
    assert.equal(settled.running, false)

    refuse = false
    await queue.control({ action: 'start' }); await queue.wait()
    const again = await queue.snapshot()
    assert.equal(again.jobs.find(job => job.relativePath === 'alpha.txt')?.state, 'ready', 'A later scan is accepted')
    assert.equal(again.jobs.find(job => job.relativePath === 'tool.bin')?.state, 'unsupported')
    console.log('PASS document inventory: a refused commit of a finished file fails that job and still processes the scan')
  } finally {
    await fs.rm(root, { recursive: true, force: true })
  }
}

main().catch(error => { console.error(error); process.exit(1) })
