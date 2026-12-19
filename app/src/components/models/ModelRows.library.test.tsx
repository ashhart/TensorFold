import { reviewedLanguageImport } from '../preferences/language-test-fixture'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import ts from 'typescript'
import { renderToStaticMarkup } from 'react-dom/server'
import * as format from '../../lib/engine-format'
import * as memoryFit from '../../lib/memory-fit'
let states: any[] = [], refs: any[] = [], cursor = 0, refCursor = 0
let calls: string[] = [], fail = false, hold: (() => void) | null = null, slow = false
const Button = (props: any) => React.createElement('button', props, props.children)
const jsx = { jsx: (type: any, props: any, key: any) => React.createElement(type, { ...props, ...(key == null ? {} : { key }) }), jsxs: (type: any, props: any, key: any) => React.createElement(type, { ...props, ...(key == null ? {} : { key }) }), Fragment: React.Fragment }
const badgeMod = { exports: {} as any }
const badgeImports: any = { 'react/jsx-runtime': jsx, clsx: (...values: any[]) => values.filter(Boolean).join(' '), '../../lib/engine-format': format, '../../lib/memory-fit': memoryFit }
new Function('require','module','exports',ts.transpileModule(readFileSync(path.join(__dirname,'MemoryFitBadge.tsx'),'utf8'),{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.CommonJS,jsx:ts.JsxEmit.ReactJSX,esModuleInterop:true}}).outputText)((id: string)=>{ assert.ok(id in badgeImports,id); return badgeImports[id] },badgeMod,badgeMod.exports)
const { MemoryFitBadge } = badgeMod.exports
const imports: any = { react: { useState(initial: any) { const index=cursor++; if (!(index in states)) states[index] = initial; return [states[index], (next: any) => { states[index] = typeof next === 'function' ? next(states[index]) : next }] }, useRef(initial: any) { const index=refCursor++; return refs[index] ??= { current: initial } }, useEffect() {} }, 'react/jsx-runtime': jsx, clsx: (...values: any[]) => values.filter(Boolean).join(' '), '../../lib/icons': { Icon: () => null }, '../ui': { Button }, '../../lib/engine': { formatBytes: (n: number) => `${n} bytes`, VERDICT_BADGES: {}, canDownload: () => true, pullPercent: () => null }, '../../lib/turn-stats-line': { repoDisplayName: (name: string) => name }, './download-display': { downloadEstimate: () => null, downloadStateLabel: () => '', isDownloadPending: () => false }, './MemoryFitBadge': { MemoryFitBadge }, '../../lib/memory-fit': memoryFit }
const loaded = { exports: {} as any }
new Function('require','module','exports',ts.transpileModule(readFileSync(path.join(__dirname,'ModelRows.tsx'),'utf8'),{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.CommonJS,jsx:ts.JsxEmit.ReactJSX,esModuleInterop:true}}).outputText)((id: string)=>{ const reviewed = reviewedLanguageImport(id, imports); if (reviewed.matched) return reviewed.value;  assert.ok(id in imports,id);return imports[id] },loaded,loaded.exports)
const props: any = { model:{repo:'fixture/Model',title:'Friendly model',source:'download',fitsMemory:true,weightsBytes:1024,memoryFloorBytes:2048},status:{state:'idle',model:null},hubCache:'/synthetic/cache',favorite:false,onFavorite:()=>calls.push('star'),onLoad:()=>calls.push('load'),onUnload:()=>calls.push('unload'),onTask:()=>calls.push('worker'),onChat:()=>calls.push('chat'),onSettings:()=>calls.push('details'),onDelete:async()=>{ calls.push('delete'); if(slow){slow=false;await new Promise<void>(resolve=>{hold=resolve})} if(fail)throw Error('Synthetic protected removal failed') } }
function render() {cursor=0;refCursor=0;return loaded.exports.InstalledRow(props)}
function all(node:any,predicate:any):any[]{if(!node||typeof node!=='object')return [];return [...(predicate(node)?[node]:[]),...React.Children.toArray(node.props?.children).flatMap(child=>all(child,predicate))]}
function button(node:any,label:string){const item=all(node,(entry:any)=>(entry.type==='button'||entry.type===Button)&&(entry.props['aria-label']===label||renderToStaticMarkup(entry).includes(label)))[0];assert.ok(item,label);return item}
async function settle(){for(let i=0;i<15;i++)await Promise.resolve();await new Promise<void>(resolve=>setImmediate(resolve))}
let node=render();assert.match(renderToStaticMarkup(node),/Fits this Mac/);button(node,'Add Friendly model to favourites').props.onClick();assert.deepEqual(calls,['star']);button(node,'Details for Friendly model').props.onClick();assert.equal(calls.at(-1),'details');button(node,'Use model').props.onClick();assert.equal(calls.at(-1),'load')
props.model.fitsMemory=false;node=render();assert.equal(button(node,'Use model').props.disabled,true);assert.match(renderToStaticMarkup(node),/Needs more memory/);assert.equal(button(node,'Details for Friendly model').props.disabled,false)
props.model.fitsMemory=true;props.locked=true;node=render();assert.equal(button(node,'Use model').props.disabled,true)
props.locked=false;props.status={state:'ready',model:props.model.repo};node=render();button(node,'Chat').props.onClick();assert.equal(calls.at(-1),'chat');button(node,'More actions for Friendly model').props.onClick();node=render();assert.equal(button(node,'Delete download').props.disabled,true);button(node,'New worker').props.onClick();assert.equal(calls.at(-1),'worker')
props.status={state:'idle',model:null};node=render();button(node,'More actions for Friendly model').props.onClick();node=render();button(node,'Delete download').props.onClick();node=render();button(node,'Cancel').props.onClick();assert.equal(calls.filter(x=>x==='delete').length,0)
node=render();button(node,'More actions for Friendly model').props.onClick();node=render();button(node,'Delete download').props.onClick();node=render();fail=true;button(node,'Delete').props.onClick();await settle();node=render();assert.match(renderToStaticMarkup(node),/Synthetic protected removal failed/);assert.ok(button(node,'Cancel'))
fail=false;slow=true;const action=button(node,'Delete').props.onClick;action();action();assert.equal(calls.filter(x=>x==='delete').length,2,'duplicate retry invokes removal only once');(hold as (()=>void)|null)?.();await settle();node=render();assert.doesNotMatch(renderToStaticMarkup(node),/Synthetic protected removal failed/)
props.model.source='library';button(node,'More actions for Friendly model').props.onClick();node=render();assert.doesNotMatch(renderToStaticMarkup(node),/Delete download/)
props.minimal=true;props.status={state:'ready',model:props.model.repo};node=render();assert.equal(button(node,'Running').props.disabled,true)
console.log('Model library rows: readable fit/size, favourites never select, details/one use action, runtime/memory guards, scoped menu, linked source safety and retained delete failures')
