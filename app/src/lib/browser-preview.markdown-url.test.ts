import assert from 'node:assert/strict'
import { localPreviewCandidates, normalizeLocalPreviewUrl } from './browser-preview'

const threadUrls = (text: string) => localPreviewCandidates({ cwd: '/work/demo', timeline: [{ id: 'a1', kind: 'assistant', text }] })
  .filter((candidate) => candidate.source === 'thread').map((candidate) => candidate.url)

// Assistant replies wrap dev-server URLs in Markdown; the first thread URL becomes the Preview's default page.
assert.deepEqual(threadUrls('Open `http://localhost:5173/` in Preview.'), ['http://localhost:5173/'])
assert.deepEqual(threadUrls('Docs at `localhost:3000/docs/`.'), ['http://localhost:3000/docs/'])
assert.deepEqual(threadUrls('See [http://localhost:5173/](http://localhost:5173/).'), ['http://localhost:5173/'])
assert.deepEqual(threadUrls('See [the dashboard](http://127.0.0.1:4173/dashboard).'), ['http://127.0.0.1:4173/dashboard'])
assert.deepEqual(threadUrls('Running at **http://localhost:3000/app**'), ['http://localhost:3000/app'])
assert.equal(normalizeLocalPreviewUrl('localhost:5173/app**'), 'http://localhost:5173/app')

// Plain paths, queries and fragments are unchanged.
assert.deepEqual(threadUrls('Try localhost:3000/dashboard). Then http://localhost:5173/a/b?x=1&y=2#top'), [
  'http://localhost:3000/dashboard',
  'http://localhost:5173/a/b?x=1&y=2#top',
])

// Bracketed query keys are part of the URL, plain or wrapped in Markdown; only unmatched delimiters are trimmed.
const tagged = 'http://localhost:3000/?tags[]=red&filter[status]=open#list'
assert.deepEqual(threadUrls('Open http://localhost:3000/?tags[]=red'), ['http://localhost:3000/?tags[]=red'])
assert.deepEqual(threadUrls(`Filtered: ${tagged}.`), [tagged])
assert.deepEqual(threadUrls(`Open \`${tagged}\` in Preview.`), [tagged])
assert.deepEqual(threadUrls(`See [${tagged}](${tagged}).`), [tagged])
assert.deepEqual(threadUrls(`See [filtered list](${tagged}).`), [tagged])
assert.deepEqual(threadUrls(`Running at **${tagged}**`), [tagged])
assert.deepEqual(threadUrls('[open](http://localhost:5173/a?k[x]=1) or [http://localhost:3000/b]'), [
  'http://localhost:5173/a?k[x]=1',
  'http://localhost:3000/b',
])
assert.equal(normalizeLocalPreviewUrl('localhost:3000/?tags[]=red'), 'http://localhost:3000/?tags[]=red')

console.log('browser preview Markdown-wrapped URL tests passed')
