import assert from 'node:assert/strict'
import { harness, jsx, load, text } from './reading/reading-test-harness'

// Authored copy is plain text, so an HTML entity inside a string would render literally.
const hooks = harness()
const { PairingGate } = load('src/components/PairingGate.tsx', {
  react: hooks.hooks, 'react/jsx-runtime': jsx,
  '../lib/preferences/language-packs': { authoredText: (_locale: string, source: string) => source },
  '../lib/preferences/current-locale': { currentUiLanguage: () => 'en' },
  '../lib/remote-pairing': { redeemPairingCredential: async () => ({ ok: true }) },
})
const rendered = text(hooks.render(() => PairingGate()))
assert.match(rendered, /from the host’s/, 'the possessive renders as a real apostrophe')
assert.doesNotMatch(rendered, /&[a-z]+;/i, 'no HTML entity is shown literally')
console.log('PASS pairing copy has no literal HTML entities')
