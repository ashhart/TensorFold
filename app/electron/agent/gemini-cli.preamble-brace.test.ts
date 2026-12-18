import assert from 'node:assert/strict'
import { parseGeminiOutput } from './gemini-cli'

assert.deepEqual(parseGeminiOutput('Warning: option {foo} is deprecated\n{"response":"hi"}'), { response: 'hi', errorMessage: null })
assert.deepEqual(parseGeminiOutput('{"level":"warn","msg":"slow"}\n{\n  "response": "done {ok}",\n  "stats": {}\n}'),
  { response: 'done {ok}', errorMessage: null })
assert.deepEqual(parseGeminiOutput('Retrying {attempt 2}\n{"error":{"message":"quota exceeded"}}'),
  { response: '', errorMessage: 'quota exceeded' })
assert.deepEqual(parseGeminiOutput('Loaded cached credentials. {"response":"same line"}'), { response: 'same line', errorMessage: null })
assert.deepEqual(parseGeminiOutput('Warning: {foo}\nno object here'), { response: '', errorMessage: null })
assert.deepEqual(parseGeminiOutput(''), { response: '', errorMessage: null })
console.log('gemini output after braced warnings: ok')
