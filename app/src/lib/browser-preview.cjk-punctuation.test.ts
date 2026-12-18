import assert from 'node:assert/strict'
import { localPreviewCandidates, normalizeLocalPreviewUrl } from './browser-preview'

const threadUrls = (text: string) => localPreviewCandidates({ cwd: '/work/demo', timeline: [{ id: 'a1', kind: 'assistant', text }] })
  .filter((candidate) => candidate.source === 'thread').map((candidate) => candidate.url)

// CJK replies put the next sentence straight after the URL; the first thread URL is Preview's default page.
assert.deepEqual(threadUrls('预览地址：http://localhost:5173/，打开即可。'), ['http://localhost:5173/'])
assert.deepEqual(threadUrls('サーバーは http://localhost:3000/login。ブラウザで開いてください'), ['http://localhost:3000/login'])
assert.deepEqual(threadUrls('（见 http://127.0.0.1:4173/dashboard）'), ['http://127.0.0.1:4173/dashboard'])
assert.deepEqual(threadUrls('打开「http://localhost:5173/app」、然后刷新'), ['http://localhost:5173/app'])
assert.deepEqual(threadUrls('地址 http://localhost:3000/admin！'), ['http://localhost:3000/admin'])

// Sentence punctuation after an English URL's path is not part of it either.
assert.deepEqual(threadUrls('The app is running at http://localhost:3000/login!'), ['http://localhost:3000/login'])
assert.deepEqual(threadUrls('Is it http://localhost:5173/app? Then open http://localhost:4173/docs:'), [
  'http://localhost:5173/app',
  'http://localhost:4173/docs',
])

// CJK letters and the marks 々 and 〆 are path data, plain or wrapped in Markdown.
assert.deepEqual(threadUrls('打开 http://localhost:3000/文档/ 查看'), ['http://localhost:3000/%E6%96%87%E6%A1%A3/'])
assert.deepEqual(threadUrls('Open `http://localhost:5173/人々/` in Preview.'), ['http://localhost:5173/%E4%BA%BA%E3%80%85/'])
assert.deepEqual(threadUrls('見る http://localhost:3000/〆切?tab=人々 です'), [
  'http://localhost:3000/%E3%80%86%E5%88%87?tab=%E4%BA%BA%E3%80%85',
])

// A query or fragment ending in ! : or ? keeps it, in a thread and in the address bar.
assert.deepEqual(threadUrls('Try http://localhost:5173/search?q=why?'), ['http://localhost:5173/search?q=why?'])
assert.deepEqual(threadUrls('Try http://localhost:5173/search?q=wow! now'), ['http://localhost:5173/search?q=wow!'])
assert.deepEqual(threadUrls('See http://localhost:3000/#!'), ['http://localhost:3000/#!'])
assert.deepEqual(threadUrls('See http://localhost:3000/docs#step:'), ['http://localhost:3000/docs#step:'])
assert.equal(normalizeLocalPreviewUrl('localhost:5173/search?q=why?'), 'http://localhost:5173/search?q=why?')
assert.equal(normalizeLocalPreviewUrl('localhost:5173/search?q=wow!'), 'http://localhost:5173/search?q=wow!')
assert.equal(normalizeLocalPreviewUrl('localhost:3000/docs#step:'), 'http://localhost:3000/docs#step:')
assert.equal(normalizeLocalPreviewUrl('localhost:3000/wow!'), 'http://localhost:3000/wow!')
assert.equal(normalizeLocalPreviewUrl('localhost:3000/ns:'), 'http://localhost:3000/ns:')

// Plain queries and bracketed keys are unchanged.
assert.equal(normalizeLocalPreviewUrl('localhost:5173/a?x=1&y=2#top'), 'http://localhost:5173/a?x=1&y=2#top')
assert.equal(normalizeLocalPreviewUrl('localhost:3000/?tags[]=red'), 'http://localhost:3000/?tags[]=red')

console.log('browser preview URLs end at CJK and sentence punctuation and keep URL data')
