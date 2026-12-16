import assert from 'node:assert/strict'
import { resolveSshHostSettings } from './ssh-config'

const config = [
  'Host web1 web2',
  '  HostName %h.corp.example.com',
  '  User deploy',
  'Host odd',
  '  HostName odd%%name.example.com',
  'Host plain',
  '  HostName plain.example.com',
  'Host bare',
  '  Port 2222',
].join('\n')
assert.equal(resolveSshHostSettings(config, 'web1').hostName, 'web1.corp.example.com', '%h is the alias being resolved')
assert.equal(resolveSshHostSettings(config, 'web2').hostName, 'web2.corp.example.com')
assert.equal(resolveSshHostSettings(config, 'odd').hostName, 'odd%name.example.com', '%% is a literal percent sign')
assert.equal(resolveSshHostSettings(config, 'plain').hostName, 'plain.example.com')
assert.equal(resolveSshHostSettings(config, 'bare').hostName, 'bare')
assert.equal(resolveSshHostSettings(config, 'web1').values.hostname, '%h.corp.example.com', 'the raw directive value is kept')
console.log('ssh config HostName tokens: ok')
