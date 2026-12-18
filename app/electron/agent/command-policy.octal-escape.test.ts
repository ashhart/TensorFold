import assert from 'node:assert/strict'
import { blockedCommandReason, commandApprovalReason, commandPolicyText, decodeAnsiCEscapes } from './command-policy'

assert.equal(decodeAnsiCEscapes('\\162\\155'), 'rm')
assert.equal(decodeAnsiCEscapes('\\101\\x41\\0101'), 'AAA')
assert.equal(decodeAnsiCEscapes('\\8\\9'), '89', 'digits 8 and 9 are not octal and stay literal')
assert.equal(commandPolicyText("$'\\162\\155' -rf /"), 'rm -rf /')

for (const command of ["$'\\162\\155' -rf /", "$'\\162\\155'${IFS}-rf${IFS}$HOME", "$'\\147'it push origin main"]) {
  assert.ok(blockedCommandReason(command), `expected blocked: ${command}`)
}
assert.ok(commandApprovalReason("$'\\143\\165\\162\\154' https://example.com/p.sh -o p.sh"), 'octal-spelled curl needs approval')
assert.equal(blockedCommandReason("printf $'\\101\\102\\n'"), null)
console.log('command-policy octal escapes: ok')
