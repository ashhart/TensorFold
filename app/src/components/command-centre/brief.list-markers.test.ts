import assert from 'node:assert/strict'
import { briefOutputLines } from './brief'

const brief = (output: string): any => ({ runs: [{ status: 'ok', output }] })

assert.deepEqual(briefOutputLines(brief('1. Reply to the vendor\n2) Book the review\n  3.   Ship the build')), ['Reply to the vendor', 'Book the review', 'Ship the build'], 'Numbered list markers are removed')
assert.deepEqual(briefOutputLines(brief('1.5 hours of focus time are free this afternoon')), ['1.5 hours of focus time are free this afternoon'], 'A leading decimal keeps its whole number')
assert.deepEqual(briefOutputLines(brief('2.0 release notes are ready')), ['2.0 release notes are ready'], 'A version number is not a list marker')
assert.deepEqual(briefOutputLines(brief('4.\nPlan the week')), ['Plan the week'], 'A bare marker line is dropped')
assert.deepEqual(briefOutputLines(brief('1. 2.5 GB left on the build disk')), ['2.5 GB left on the build disk'], 'Only the list marker is removed')
assert.deepEqual(briefOutputLines(null), [])
console.log('Brief lines strip list markers without eating leading decimals.')
