import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { makeDocumentSource, scanDocumentItems } from './document-connector'
import type { DocumentConnectorSettings } from './types'

// PDF text keeps ligatures such as U+FB01 and U+FB03; NFKC widens them, so cut the excerpt from that same text.
async function main() {
  const root = await fs.mkdtemp(path.join(os.tmpdir(), 'document-excerpt-'))
  try {
    const docs = path.join(root, 'docs')
    await fs.mkdir(docs)
    const ligatures = 'Signiﬁcant eﬃcient conﬁguration '.repeat(30)
    await fs.writeFile(path.join(docs, 'contract.txt'), `${ligatures}The renewal deadline is March 3.\n`, 'utf8')
    await fs.writeFile(path.join(docs, 'travel.txt'), `${'İstanbul office '.repeat(40)}The visa appointment is on Friday.\n`, 'utf8')
    const settings: DocumentConnectorSettings = { sources: [makeDocumentSource(docs, 1)], maxDocuments: 10, maxDocumentBytes: 200_000, lastSyncAt: null }

    const renewal = await scanDocumentItems(settings, { query: 'renewal deadline', limit: 10 })
    assert.equal(renewal.documents.length, 1)
    assert.match(renewal.documents[0].excerpt ?? '', /The renewal deadline is March 3\./)

    const visa = await scanDocumentItems(settings, { query: 'visa appointment', limit: 10 })
    assert.equal(visa.documents.length, 1)
    assert.match(visa.documents[0].excerpt ?? '', /visa appointment is on Friday/)
    console.log('document-connector excerpt follows the normalized match')
  } finally {
    await fs.rm(root, { recursive: true, force: true })
  }
}

main().catch((error) => { console.error(error); process.exit(1) })
