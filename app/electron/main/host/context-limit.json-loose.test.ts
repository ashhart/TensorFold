import assert from 'node:assert/strict'
import { parseJsonLoose } from './context-limit'

const tickets = { epic: { title: 'Search', body: 'Add search', tags: ['ui'] }, subtickets: [{ title: 'Index {id} pages', body: 'Use "quotes" and }', priority: 'medium', effort: 'small', tags: [] }] }
const json = JSON.stringify(tickets)

// Ticket generation reads the model's reply with this; prose with a brace around the JSON must not lose it.
assert.deepEqual(parseJsonLoose(`${json}\nLet me know if you want {more} detail.`), tickets)
assert.deepEqual(parseJsonLoose(`Plan for {project}:\n${json}`), tickets)
assert.deepEqual(parseJsonLoose(`<think>The shape is {"epic":{"title":"..."}}; fill it in.</think>\n${json}`), tickets)
assert.deepEqual(parseJsonLoose(`Unbalanced { brace first. ${json}`), tickets)

// Clean replies, fenced replies and non-JSON read as before.
assert.deepEqual(parseJsonLoose(json), tickets)
assert.deepEqual(parseJsonLoose(`\`\`\`json\n${json}\n\`\`\``), tickets)
assert.deepEqual(parseJsonLoose('[1, 2]'), [1, 2])
assert.equal(parseJsonLoose('No JSON here.'), null)
assert.equal(parseJsonLoose('{not json}'), null)
assert.equal(parseJsonLoose(''), null)
console.log('PASS context-limit: parseJsonLoose finds the reply\'s object when the prose has braces')
