import assert from 'node:assert/strict'
import { isLinkLocalOrMetadataHost, isLoopbackHost, isLoopbackIp, isPrivateHost } from './security-addresses'

// Public DNS names that merely begin with IPv6 prefix letters must not be mistaken for address literals.
for (const name of ['fdic.gov', 'fcc.gov', 'fd.example.com', 'fe80.example.com', 'feast.example', 'feb.example.org']) {
  assert.equal(isPrivateHost(name), false, `${name} is a public name, not a private IPv6 literal`)
  assert.equal(isLinkLocalOrMetadataHost(name), false, `${name} is a public name, not a link-local IPv6 literal`)
}

for (const literal of ['[fc00::1]', '[fd12:3456::1]', '[fe80::1]', '[FE9F::2]', '[fea0::3]', '[feb0::4]', 'fd00::5']) {
  assert.equal(isPrivateHost(literal), true, `${literal} stays private`)
}
for (const literal of ['[fe80::1]', '[FEB0::4]', '[::]', 'fe80::1%eth0']) {
  assert.equal(isLinkLocalOrMetadataHost(literal), true, `${literal} stays link-local or unspecified`)
}
assert.equal(isLinkLocalOrMetadataHost('[fd12::1]'), false, 'unique-local is not link-local')
assert.equal(isLinkLocalOrMetadataHost('metadata.google.internal'), true)
assert.equal(isPrivateHost('localhost'), true)
assert.equal(isPrivateHost('[::ffff:a00:1]'), true, 'a mapped LAN address stays private')
assert.equal(isPrivateHost('[2001:db8::1]'), false)
assert.equal(isPrivateHost('example.com'), false)
for (const name of ['127.evil.com', '127.0.0.1.evil.com', '127.0.0.999', '127.1']) {
  assert.equal(isLoopbackHost(name), false, `${name} is not a numeric 127/8 literal`)
  assert.equal(isLoopbackIp(name), false, `${name} is not a numeric 127/8 IP`)
}
for (const literal of ['127.0.0.1', '127.255.255.254', '[::1]', '[::ffff:127.0.0.1]']) {
  assert.equal(isLoopbackHost(literal), true, `${literal} is loopback`)
  assert.equal(isLoopbackIp(literal), true, `${literal} is a loopback IP`)
}
assert.equal(isLoopbackHost('localhost'), true)

console.log('Host classification treats IPv6 prefixes only as address literals, never as DNS name prefixes')
