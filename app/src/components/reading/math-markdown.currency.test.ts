import assert from 'node:assert/strict'
import { remarkBoundedMath } from './math-markdown'

const split = (value: string) => {
  const tree: any = { type: 'root', children: [{ type: 'paragraph', children: [{ type: 'text', value }] }] }
  remarkBoundedMath()(tree, { toString: () => '' })
  const children = tree.children[0].children as { type: string; value: string }[]
  return { math: children.filter((node) => node.type === 'tfMath').map((node) => node.value), text: children.filter((node) => node.type === 'text').map((node) => node.value).join('') }
}

const mixed = split('If each costs $3 and you buy $n$ items, the total is $3n$.')
assert.deepEqual(mixed.math, ['n', '3n'], 'A formula right after a currency amount is still typeset')
assert.ok(!mixed.math.some((value) => value.includes('items')), 'The prose between two formulas is never typeset as math')
assert.equal(mixed.text, 'If each costs $3 and you buy  items, the total is .', 'The currency amount stays in the prose')

const single = split('Price $5 each, formula $x$')
assert.deepEqual(single.math, ['x'], 'A formula after a lone currency amount is typeset')
assert.equal(single.text, 'Price $5 each, formula ')

const display = split('Pay $4 now and see $$a+b$$ below')
assert.deepEqual(display.math, ['a+b'], 'A display formula after a currency amount is typeset')

for (const prose of ['Tickets cost $5 and $10 today.', 'From $5 to $10 and $20 later.', 'Costs $1 or $2 and $3 total.']) {
  const plain = split(prose)
  assert.deepEqual(plain.math, [], `Currency prose stays plain: ${prose}`)
  assert.equal(plain.text, prose)
}

const formulas = split('Formula $x^2$ and $3x$ and $$a=b$$')
assert.deepEqual(formulas.math, ['x^2', '3x', 'a=b'], 'Ordinary formulas are unchanged')
console.log('A currency amount no longer hides the inline formula that follows it.')
