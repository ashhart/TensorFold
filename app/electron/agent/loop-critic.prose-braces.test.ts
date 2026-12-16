import assert from 'node:assert/strict'
import { parseVerdict } from './loop-critic'

const pass = '{"passed":true,"confidence":0.9,"summary":"tests ran {3 passed}","issues":[]}'
const fail = '{"passed":false,"confidence":0.9,"summary":"no","issues":["tests not run"]}'

{
  const after = parseVerdict(`Verdict: ${pass}\nChecked reverse() and the {} edge case.`)
  assert.equal(after.passed, true)
  assert.equal(after.summary, 'tests ran {3 passed}')
  assert.equal(parseVerdict(`For input {a, b} the output is {b, a}.\n\`\`\`json\n${pass}\n\`\`\``).passed, true)
  assert.deepEqual(parseVerdict(`Seen {x}: ${fail}`).issues, ['tests not run'])
}

{
  assert.equal(parseVerdict(`Example: ${pass}\nActual: ${fail}`).passed, false)
  assert.equal(parseVerdict(`${pass} ${pass}`).summary, 'Could not parse verdict')
  assert.equal(parseVerdict('{"passed":true,"confidence":0.9').passed, false)
  assert.equal(parseVerdict('{"confidence":0.9} and {not json}').summary, 'Could not parse verdict')
}

{
  const example = '"example":{"passed":true,"confidence":0.9,"summary":"Example only","issues":[]}'
  const truncated = parseVerdict(`{"passed":false,"confidence":0.9,"summary":"Tests failed","issues":["Fix tests"],${example}`)
  assert.equal(truncated.passed, false, 'A nested object inside an unclosed verdict is not promoted to the verdict')
  assert.equal(truncated.summary, 'Could not parse verdict')
  const nested = parseVerdict(`{"passed":false,"confidence":0.9,"summary":"Tests failed","issues":["Fix tests"],${example}}`)
  assert.deepEqual([nested.passed, nested.summary, nested.issues], [false, 'Tests failed', ['Fix tests']])
  assert.equal(parseVerdict(`${pass}\nStill open: {a, b`).summary, 'Could not parse verdict')
}
console.log('loop-critic prose braces: ok')
