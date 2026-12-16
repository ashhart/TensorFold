import assert from 'node:assert/strict'
import { searchDeferredToolCatalog, type DeferredToolCatalog } from './tool-disclosure'

const tool = (name: string, title: string, description: string) => ({ name, title, description, serverName: 'srv', inputSchema: {} })
const catalog: DeferredToolCatalog = {
  tools: [
    tool('mcp__jp__calendar_list', 'カレンダー予定一覧', '今日のカレンダー予定を取得します'),
    tool('mcp__fr__forecast', 'Météo', 'Prévisions météo pour une ville'),
    tool('mcp__ru__weather', 'Погода', 'Прогноз погоды на неделю'),
    tool('mcp__hi__weather', 'मौसम', 'आज का मौसम'),
    tool('mcp__x__summarize', 'Summarize', 'Summary of docs'),
  ],
}
const names = (query: string) => searchDeferredToolCatalog(catalog, { query }).map((entry) => entry.name)

assert.deepEqual(names('カレンダー'), ['mcp__jp__calendar_list'])
assert.deepEqual(names('météo'), ['mcp__fr__forecast'])
assert.deepEqual(names('Погода'), ['mcp__ru__weather'])
assert.deepEqual(names('मौसम'), ['mcp__hi__weather'])
assert.deepEqual(names('résumé'), [])
assert.deepEqual(names('summary docs'), ['mcp__x__summarize'])
assert.deepEqual(names('calendar_list'), ['mcp__jp__calendar_list'])
console.log('tool-disclosure: tool_search terms keep letters of every script')
