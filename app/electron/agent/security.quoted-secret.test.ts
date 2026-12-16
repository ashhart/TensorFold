import assert from 'node:assert/strict'
import { auditPreview, SECRET_MASK } from './security'

const passphrase = 'correct horse battery staple'
const toolArgs = auditPreview(JSON.stringify({ path: '/srv/app/.env', password: passphrase, mode: 'write' }))
assert.equal(toolArgs, `{"path":"/srv/app/.env","password":${SECRET_MASK},"mode":"write"}`)
assert.equal(auditPreview(`password = "${passphrase}" next`), `password =${SECRET_MASK} next`)
assert.equal(auditPreview("pwd='open sesame now please' done"), `pwd=${SECRET_MASK} done`)
assert.equal(auditPreview('token: "abc def ghi jkl"'), `token:${SECRET_MASK}`)
assert.equal(auditPreview(JSON.stringify({ client_secret: 'say "open" sesame' })), `{"client_secret":${SECRET_MASK}}`)
for (const value of [toolArgs, auditPreview(`password = "${passphrase}"`)]) {
  for (const word of passphrase.split(' ')) assert.doesNotMatch(value, new RegExp(word))
}
assert.equal(auditPreview('password=hunter2hunter2 rest'), `password=${SECRET_MASK} rest`)
assert.equal(auditPreview('password = "abc" kept'), 'password = "abc" kept')
assert.equal(auditPreview('{"title":"Reset password flow","state":"open"}'), '{"title":"Reset password flow","state":"open"}')
console.log('auditPreview: quoted secret values are masked whole')
