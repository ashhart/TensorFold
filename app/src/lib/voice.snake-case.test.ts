import assert from 'node:assert/strict'
Object.defineProperty(globalThis, 'window', { configurable: true, value: { tensorfoldStudio: {} } })
const { speechText, stripSpeechText, summarizeForSpeech } = await import('./voice')

// Coding replies name identifiers; read aloud, an underscore inside a word separates two words.
assert.equal(stripSpeechText('Renamed `load_user` to `fetch_user`.'), 'Renamed load user to fetch user.')
assert.equal(stripSpeechText('Set MAX_RETRIES in config_v2.yaml'), 'Set MAX RETRIES in config v2.yaml')
assert.equal(stripSpeechText('Call `get__item` from the café_menu module'), 'Call get item from the café menu module')
assert.equal(speechText('Fixed `parse_args`.', { autoSummarizeBeforeRead: false } as any), 'Fixed parse args.')
assert.match(summarizeForSpeech(`Fixed the build in \`run_tests\`. ${'More detail. '.repeat(10)}`, 60), /run tests/)

// Markdown emphasis and underscores at a word's edge are still dropped.
assert.equal(stripSpeechText('This is _important_ and __bold__ and *also*.'), 'This is important and bold and also.')
assert.equal(stripSpeechText('Edit `__init__.py` and `_private`.'), 'Edit init.py and private.')

console.log('voice: underscores inside identifiers are read as word breaks')
