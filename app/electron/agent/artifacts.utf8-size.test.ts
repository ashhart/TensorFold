import assert from 'node:assert/strict'
import { artifactPreview, createArtifactRecord } from './artifacts.ts'

// Inline content is sized in UTF-8 bytes, like a file on disk, not in UTF-16 code units.
const notes = createArtifactRecord({ title: 'Notes', inlineText: '日本語のメモ', provenance: { threadId: 't1' } }, 1, 'art_cjk')
assert.equal(notes.sizeBytes, 18)
assert.match(artifactPreview(notes).meta, /· 18 B ·/)
assert.equal(createArtifactRecord({ title: 'Mood', inlineText: 'ok 😀', provenance: { threadId: 't1' } }, 1, 'art_emoji').sizeBytes, 7)

// ASCII and a caller-supplied size are unchanged.
assert.equal(createArtifactRecord({ title: 'Log', inlineText: 'All good.', provenance: { threadId: 't1' } }, 1, 'art_ascii').sizeBytes, 9)
assert.equal(createArtifactRecord({ title: 'Big', inlineText: 'é', sizeBytes: 4096, provenance: { threadId: 't1' } }, 1, 'art_given').sizeBytes, 4096)
console.log('artifacts: inline sizes count UTF-8 bytes')
