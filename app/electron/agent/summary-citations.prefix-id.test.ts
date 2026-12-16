import assert from 'node:assert/strict'
import { ensureSummaryCitations } from './summary-citations'
import type { ConnectorSourceRef } from './types'

const source = (id: string, title: string): ConnectorSourceRef => ({ id, connectorId: 'email', sourceId: 'work', itemId: id, title })
const twelve = source('email:work:INBOX:12', 'Budget')
const hundred = source('email:work:INBOX:123', 'Offsite')

{
  const summary = 'The offsite moved to Friday (email:work:INBOX:123).\n\nSources:\n- email:work:INBOX:123 | Offsite'
  const result = ensureSummaryCitations({ summary, sources: [twelve, hundred] })
  assert.equal(result.summary, `${summary}\n\nAdditional sources:\n- email:work:INBOX:12 | Budget`)
}

{
  const summary = 'Budget approved, see email:work:INBOX:12.\nOffsite: email:work:INBOX:123, then email:work:INBOX:12:\n\nSources: above'
  const result = ensureSummaryCitations({ summary, sources: [twelve, hundred] })
  assert.equal(result.summary, summary, 'an id ending a sentence or followed by a colon still cites its source')
}

{
  const doc = (id: string): ConnectorSourceRef => ({ id, connectorId: 'docs', title: id })
  const result = ensureSummaryCitations({ summary: 'Read docs:docs:notes.md and docs:docs:plan-v2.\n\nSources: inline', sources: [doc('docs:docs:notes'), doc('docs:docs:plan')] })
  assert.match(result.summary, /Additional sources:\n- docs:docs:notes \| docs:docs:notes\n- docs:docs:plan \| docs:docs:plan$/)
}
console.log('summary-citations prefix ids: ok')
