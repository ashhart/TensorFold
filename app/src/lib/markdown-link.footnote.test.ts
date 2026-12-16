import assert from 'node:assert/strict'

// Browser shim, installed before the module under test pulls in ./ipc.
const opened: string[] = []
Object.defineProperty(globalThis, 'window', {
  configurable: true,
  value: {
    vontra: { openExternal: async (url: string) => { opened.push(url) } },
    dispatchEvent: () => true,
  },
})

const { MarkdownLink } = await import('./markdown-link')

function click(href: string | undefined): boolean {
  let prevented = false
  MarkdownLink({ href, children: 'x' }).props.onClick({ preventDefault: () => { prevented = true } })
  return prevented
}

// GFM footnote references and back-references point at ids in the same message, so the browser scrolls to them.
for (const href of ['#user-content-fn-1', '#user-content-fnref-1', '#section-2']) {
  opened.length = 0
  assert.equal(click(href), false, href)
  assert.deepEqual(opened, [], href)
}

// External links still open through the main process instead of navigating the window.
opened.length = 0
assert.equal(click('https://example.com/a#b'), true)
assert.deepEqual(opened, ['https://example.com/a#b'])

// A bare "#" or a missing href keeps the default navigation suppressed, as before.
assert.equal(click('#'), true)
assert.equal(click(undefined), true)

console.log('markdown-link footnotes: ok')
