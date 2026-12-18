import assert from 'node:assert/strict'
import { installDefaultTrustedTypesPolicy } from './trusted-types'

const policy = (href: string) => {
  let rules: any
  installDefaultTrustedTypesPolicy({ location: { href }, trustedTypes: { createPolicy: (_name: string, value: any) => { rules = value } } })
  return rules
}

// A packaged window is a file: page whose origin serializes as "null", the same string every opaque URL reports.
const packaged = policy('file:///Applications/TensorFold Studio/dist/index.html')
for (const url of ['data:text/javascript,alert(1)', 'javascript:alert(1)', 'about:blank', 'https://evil.example/app.js']) {
  assert.throws(() => packaged.createScriptURL(url), /Cross-origin/, url)
}
assert.equal(packaged.createScriptURL('./assets/app.js'), 'file:///Applications/TensorFold%20Studio/dist/assets/app.js')
assert.equal(packaged.createScriptURL('blob:file:///4f2a'), 'blob:file:///4f2a')

const served = policy('http://127.0.0.1:5173/index.html')
for (const url of ['data:text/javascript,alert(1)', 'http://127.0.0.1:5174/app.js', 'file:///etc/app.js']) {
  assert.throws(() => served.createScriptURL(url), /Cross-origin/, url)
}
assert.equal(served.createScriptURL('/assets/app.js'), 'http://127.0.0.1:5173/assets/app.js')

console.log('trusted types opaque-origin script URL tests passed')
