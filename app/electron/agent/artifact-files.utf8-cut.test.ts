import assert from 'node:assert/strict'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { readArtifactTextPrefix } from './artifact-files.ts'

const root = await mkdtemp(path.join(os.tmpdir(), 'artifact-utf8-cut-'))
try {
  // A byte cap that lands inside a multi-byte character drops that character instead of ending in U+FFFD.
  const notes = path.join(root, 'notes.txt')
  await writeFile(notes, 'ab€ and more')
  assert.equal(await readArtifactTextPrefix(notes, 3), 'ab')
  assert.equal(await readArtifactTextPrefix(notes, 4), 'ab')
  assert.equal(await readArtifactTextPrefix(notes, 5), 'ab€')
  const emoji = path.join(root, 'emoji.txt')
  await writeFile(emoji, 'ok 😀 done')
  for (const cap of [4, 5, 6]) assert.equal(await readArtifactTextPrefix(emoji, cap), 'ok ')
  assert.equal(await readArtifactTextPrefix(emoji, 7), 'ok 😀')

  // A file read in full is decoded as before, including invalid trailing bytes.
  const broken = path.join(root, 'broken.txt')
  await writeFile(broken, Buffer.from([0x61, 0x62, 0xe2, 0x82]))
  assert.equal(await readArtifactTextPrefix(broken, 64), 'ab�')
  console.log('artifact-files: a byte-capped prefix never ends in a split character')
} finally {
  await rm(root, { recursive: true, force: true })
}
