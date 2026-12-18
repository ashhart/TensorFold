import assert from 'node:assert/strict'
import { backupDigest, buildBackupArchive, encodeArchive, parseArchive } from './archive'

const blank = { settings: {}, conversations: [], projects: [], bots: [], drafts: [], attachments: [] }
const bytes = (text: string) => new Uint8Array(Buffer.from(text, 'utf8'))
const imageBytes = bytes('synthetic image bytes'), imageId = backupDigest(imageBytes)
const textBytes = bytes('synthetic parsed document text'), textId = backupDigest(textBytes)
const lostId = backupDigest(bytes('synthetic bytes that are not in the snapshot'))
const missingWarnings = (warnings: string[]) => warnings.filter((warning) => warning.includes('has no managed'))

const attachments = [
  { id: 'image', name: 'Diagram.png', mediaType: 'image/png', originalBlobId: imageId, parsedBlobId: null },
  { id: 'document', name: 'Notes.pdf', mediaType: 'application/pdf', originalBlobId: null, parsedBlobId: textId },
]
const blobs = new Map([[imageId, imageBytes], [textId, textBytes]])
const complete = buildBackupArchive({ revision: 'synthetic', data: { ...blank, attachments }, blobs }, { attachments: true }, 1)
assert.deepEqual(missingWarnings(complete.warnings), [], 'an image without a parsed copy and a document without an original are complete')
assert.equal(complete.blobs.length, 2)
assert.equal(parseArchive(encodeArchive(complete)).blobs.size, 2)

const partial = buildBackupArchive({ revision: 'synthetic', data: { ...blank, attachments: [
  { id: 'lost-image', name: 'Lost.png', mediaType: 'image/png', originalBlobId: lostId, parsedBlobId: null },
  { id: 'text-image', name: 'Scan.png', mediaType: 'image/png', originalBlobId: null, parsedBlobId: textId },
  { id: 'empty', name: 'Missing.pdf', mediaType: 'application/pdf', originalBlobId: null, parsedBlobId: null },
] }, blobs }, { attachments: true }, 1)
assert.deepEqual(missingWarnings(partial.warnings), [
  'Attachment Lost.png has no managed original; it must be selected or processed again.',
  'Attachment Lost.png has no managed parsed content; it must be selected or processed again.',
  'Attachment Scan.png has no managed original; it must be selected or processed again.',
  'Attachment Missing.pdf has no managed original; it must be selected or processed again.',
  'Attachment Missing.pdf has no managed parsed content; it must be selected or processed again.',
], 'a lost blob, a needed half and an attachment without content still warn')
assert.equal(partial.data.attachments[0].originalBlobId, null, 'a lost blob reference is cleared')

const many = Array.from({ length: 120 }, (_, index) => ({ id: `doc-${index}`, name: `Synthetic ${index}.pdf`, mediaType: 'application/pdf', originalBlobId: null, parsedBlobId: lostId }))
const capped = buildBackupArchive({ revision: 'synthetic', data: { ...blank, settings: { confidentialTerms: ['safe:v1:synthetic-sealed-term'] }, attachments: many }, blobs }, { settings: true, attachments: true }, 1)
assert.equal(capped.warnings.length, 100)
assert.ok(capped.warnings.some((warning) => warning.startsWith('Excluded 0 credential/action fields and redacted 1 ')), 'the cap keeps the credential exclusion notice')

console.log('PASS workspace-backup archive: only lost or needed attachment halves warn, and the credential notice survives the warning cap')
