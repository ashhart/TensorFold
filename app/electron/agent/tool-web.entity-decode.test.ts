import assert from 'node:assert/strict'
import { stripHtml } from './tool-web'

assert.equal(stripHtml('<p>Use &amp;lt;div&amp;gt; tags</p>'), 'Use &lt;div&gt; tags', 'escaped markup is decoded once, not twice')
assert.equal(stripHtml('<code>a &amp;amp; b</code>'), 'a &amp; b')
assert.equal(stripHtml('<p>It&amp;#39;s</p>'), 'It&#39;s')
assert.equal(stripHtml('smile &#128512; and &#x1F680;'), 'smile 😀 and 🚀', 'astral code points are kept whole')
assert.equal(stripHtml('&lt;b&gt; &quot;x&quot; &apos;y&#39; &#65;&#x42;'), `<b> "x" 'y' AB`)
assert.equal(stripHtml('bad &#1114112; &#0; ok'), 'bad &#1114112; &#0; ok', 'out-of-range references are left as text, not thrown')
console.log('tool-web entity decode tests passed')
