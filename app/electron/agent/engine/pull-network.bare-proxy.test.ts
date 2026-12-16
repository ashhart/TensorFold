import assert from 'node:assert/strict'
import { pullFailure } from './pull-network'

const stalled = (env: NodeJS.ProcessEnv) => /through the proxy \(([^)]*)\)/.exec(pullFailure('', env, true))?.[1]
const failed = (env: NodeJS.ProcessEnv) => pullFailure('proxy connect refused', env)

assert.equal(stalled({ HTTPS_PROXY: 'proxy.corp.example:3128' }), 'http://proxy.corp.example:3128')
assert.equal(stalled({ https_proxy: 'proxy.corp.example' }), 'http://proxy.corp.example:80')
assert.equal(stalled({ ALL_PROXY: 'proxy-user:needle@proxy.corp.example:3128' }), 'http://proxy.corp.example:3128')
assert.ok(!failed({ HTTP_PROXY: 'proxy-user:needle@proxy.corp.example:3128' }).includes('proxy-user'), 'user name stays out')
assert.equal(stalled({ HTTPS_PROXY: 'socks5://proxy.corp.example' }), 'socks5://proxy.corp.example:1080')
assert.equal(stalled({ HTTPS_PROXY: 'https://proxy.corp.example' }), 'https://proxy.corp.example:443')
console.log('pull proxy without a scheme: ok')
