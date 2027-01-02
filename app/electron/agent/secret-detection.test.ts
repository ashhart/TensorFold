import assert from 'node:assert/strict'
import { redactSecretValues } from './secret-detection'

const mask = '<redacted>'
for (const [input, expected] of [
  ['password = "correct horse battery staple" next', `password =${mask} next`],
  ["pwd='open sesame now please' done", `pwd=${mask} done`],
  ['token: "abc def ghi jkl"', `token:${mask}`],
  ['password=hunter2hunter2 rest', `password=${mask} rest`],
  ['password = "abc" kept', 'password = "abc" kept'],
] as const) {
  const result = redactSecretValues(input, mask)
  assert.equal(result.text, expected)
  assert.ok(result.hits.includes('assignment') === (expected !== input))
}
console.log('secret-detection: quoted passphrases are masked through the closing quote')
