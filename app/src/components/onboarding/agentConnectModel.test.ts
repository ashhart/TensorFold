import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import ts from 'typescript'
import clsx from 'clsx'
import { flowTextFor } from '../../lib/preferences/flow-catalogue'
import { find, harness, jsx, nodes, settle, text } from '../reading/reading-test-harness'
import * as agentConnectModel from './agentConnectModel'
import {
  AGENT_CONNECT_IDS,
  AGENT_CONNECT_STRINGS,
  buildAgentConnectModel,
  sanitizeApiKeyEnv,
  sanitizeBaseUrl,
  type AgentConnectItem,
} from './agentConnectModel'

function loadAgentConnectCard(reactMod: unknown, localeRef: { current: string }) {
  const Button = ({ variant: _v, size: _s, icon: _i, iconRight: _r, children, ...props }: Record<string, unknown>) =>
    React.createElement('button', props, children as React.ReactNode)
  const source = readFileSync(path.join(process.cwd(), 'src/components/onboarding/AgentConnectCard.tsx'), 'utf8')
  const compiled = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  }).outputText
  const mod = { exports: {} as Record<string, unknown> }
  const imports: Record<string, unknown> = {
    react: reactMod,
    'react/jsx-runtime': jsx,
    clsx: { default: clsx },
    '../../lib/icons': { Icon: () => null },
    '../../lib/preferences/useFlowText': { useFlowText: () => flowTextFor(localeRef.current) },
    '../ui': { Button },
    './agentConnectModel': agentConnectModel,
  }
  new Function('require', 'module', 'exports', compiled)((id: string) => {
    assert.ok(id in imports, `Unexpected AgentConnectCard import: ${id}`)
    return imports[id]
  }, mod, mod.exports)
  return mod.exports.AgentConnectCard as (props: Record<string, unknown>) => React.ReactElement
}

function splitPosix(cmd: string): string[] {
  const out: string[] = []
  let cur = ''
  let inSingle = false
  for (let i = 0; i < cmd.length; i++) {
    const ch = cmd[i]
    if (inSingle) {
      if (ch === "'") inSingle = false
      else cur += ch
    } else if (ch === "'") {
      inSingle = true
    } else if (ch === '\\' && i + 1 < cmd.length) {
      cur += cmd[++i]
    } else if (ch === ' ') {
      if (cur.length > 0) { out.push(cur); cur = '' }
    } else {
      cur += ch
    }
  }
  if (cur.length > 0) out.push(cur)
  return out
}

// Verify English and Spanish localization key and placeholder parity.
assert.deepEqual(Object.keys(AGENT_CONNECT_STRINGS.en).sort(), Object.keys(AGENT_CONNECT_STRINGS.es).sort())
for (const [key, en] of Object.entries(AGENT_CONNECT_STRINGS.en)) {
  const es = AGENT_CONNECT_STRINGS.es[key as keyof typeof AGENT_CONNECT_STRINGS.es]
  assert.ok(en.trim().length > 0 && es.trim().length > 0, `Empty localization entry: ${key}`)
  assert.deepEqual(
    [...en.matchAll(/\{([a-zA-Z0-9_]+)\}/g)].map((m) => m[1]).sort(),
    [...es.matchAll(/\{([a-zA-Z0-9_]+)\}/g)].map((m) => m[1]).sort(),
    `Placeholder mismatch for ${key}`,
  )
}

// Verify emitted CLI commands match zig/src/cli/setup_agents.zig parser contract.
{
  const setupZig = readFileSync(path.resolve(process.cwd(), '../zig/src/cli/setup_agents.zig'), 'utf8')
  const zigAgents = new Set(
    [...setupZig.matchAll(/\.([a-z_]+)\s*=>\s*"([a-z-]+)"/g)].map((m) => m[2]),
  )
  const zigFlags = new Set(
    [...setupZig.matchAll(/std\.mem\.eql\(u8,\s*flag,\s*"(--[a-z-]+)"\)/g)].map((m) => m[1]),
  )
  for (const slug of AGENT_CONNECT_IDS) {
    assert.ok(zigAgents.has(slug), `Agent not in setup_agents.zig: ${slug}`)
  }
  assert.ok(zigFlags.has('--url') && zigFlags.has('--model') && zigFlags.has('--apply'))
  assert.match(setupZig, /\.aider,\s*\.cline\s*=>\s*null/)

  const model = buildAgentConnectModel({ serverReady: true, locale: 'en', model: 'TensorFold/Qwen3.8-27B-MLX-4bit' })
  assert.deepEqual([...AGENT_CONNECT_IDS], ['claude-code', 'codex', 'cursor', 'opencode', 'continue', 'cline'])
  for (const agent of model.agents) {
    assert.ok(agent.previewSnippet.includes('TENSORFOLD_API_KEY'), `Missing env var reference for ${agent.id}`)
    assert.equal(agent.cliSupported, true)
    assert.ok(agent.cliCommand !== null)
    const tokens = splitPosix(agent.cliCommand)
    assert.equal(tokens[0], 'tensorfold')
    assert.equal(tokens[1], 'setup')
    assert.ok(zigAgents.has(tokens[2]), `Agent not in setup_agents.zig: ${tokens[2]}`)
    for (const token of tokens.slice(3)) {
      if (token.startsWith('--')) assert.ok(zigFlags.has(token), `Flag not in setup_agents.zig: ${token}`)
    }
    if (agent.id === 'cline') {
      assert.ok(!tokens.includes('--apply'), 'Unmanaged Cline agent must not emit --apply')
    } else {
      assert.ok(tokens.includes('--apply'), `Managed agent ${agent.id} emits --apply`)
    }
  }
}

// Verify custom model and URL quoting plus strict secret non-echo guarantees.
{
  const rawSecret = 'demo-credential-value-do-not-echo'
  const badUrl = `http://alice:${rawSecret}@127.0.0.1:9090/path?token=${rawSecret}#frag`
  assert.deepEqual(sanitizeBaseUrl(badUrl), { url: 'http://127.0.0.1:9090/path', sanitized: true })
  assert.deepEqual(sanitizeApiKeyEnv(rawSecret), { envVar: 'TENSORFOLD_API_KEY', rejected: true })
  assert.deepEqual(sanitizeBaseUrl('javascript:alert(1)'), { url: 'http://127.0.0.1:8080', sanitized: true })
  assert.deepEqual(sanitizeBaseUrl('http://127.0.0.1:9191/v1'), { url: 'http://127.0.0.1:9191', sanitized: false })
  const fromV1 = buildAgentConnectModel({ baseUrl: 'http://127.0.0.1:9191/v1', serverReady: true })
  assert.equal(fromV1.notices.length, 0)
  assert.ok(!JSON.stringify(fromV1).includes('/v1/v1'), 'Trailing /v1 must never duplicate into /v1/v1')

  const model = buildAgentConnectModel({
    baseUrl: badUrl,
    model: "custom'model$(id)",
    apiKeyEnv: rawSecret,
    serverReady: true,
    locale: 'en',
  })
  assert.ok(model.notices.length >= 2)
  const serialized = JSON.stringify(model)
  assert.ok(!serialized.includes(rawSecret), 'Raw credential value must never appear in model output')
  assert.ok(!serialized.includes('alice:'), 'URL userinfo must be stripped')
  const claude = model.agents.find((a) => a.id === 'claude-code')!
  assert.ok(claude.cliCommand?.includes("--model 'custom'\\''model$(id)'"))
  assert.ok(claude.previewSnippet.includes("ANTHROPIC_MODEL='custom'\\''model$(id)'"))
}

// Verify SSR rendering in EN and ES locales with accessible landmarks and controls.
{
  const localeRef = { current: 'en' }
  const CardEn = loadAgentConnectCard(React, localeRef)
  const htmlEn = renderToStaticMarkup(React.createElement(CardEn, { serverReady: true }))
  assert.match(htmlEn, /Connect Coding Agents/)
  assert.match(htmlEn, /tensorfold setup claude-code/)
  assert.match(htmlEn, /tensorfold setup codex/)
  assert.match(htmlEn, /tensorfold setup claude-code --apply/)
  assert.match(htmlEn, /tensorfold setup continue --apply/)
  assert.match(htmlEn, /tensorfold setup cline/)
  assert.match(htmlEn, /aria-live="polite"/)

  localeRef.current = 'es'
  const CardEs = loadAgentConnectCard(React, localeRef)
  const htmlEs = renderToStaticMarkup(React.createElement(CardEs, { serverReady: true }))
  assert.match(htmlEs, /Conectar agentes de código/)
  assert.match(htmlEs, /Copiar comando/)
}

// Verify interactive copy, config-change receipt invalidation, stale async guard, and keyboard nav.
async function runInteractiveChecks() {
  const localeRef = { current: 'en' }
  const h = harness()
  const Card = loadAgentConnectCard(h.hooks, localeRef)
  const copied: Array<{ command: string; id: string }> = []
  let currentModel = 'TensorFold/Qwen3.8-27B-MLX-4bit'
  let currentUrl = 'http://127.0.0.1:8080'
  const pending: { resolve: (() => void) | null } = { resolve: null }
  let failNextApply = false
  let blockNextApply = false

  const renderCard = () => {
    const tree = h.render(() =>
      Card({
        serverReady: true,
        baseUrl: currentUrl,
        model: currentModel,
        onCopyCommand: async (command: string, id: string) => {
          copied.push({ command, id })
          return true
        },
        onApplyAgent: async () => {
          if (failNextApply) throw new Error('config permission denied')
          if (blockNextApply) {
            await new Promise<void>((resolve) => { pending.resolve = resolve })
          }
        },
      }),
    )
    h.flush()
    return tree
  }

  let tree = renderCard()
  const copyContinue = find(tree, (n) => n.type === 'button' && n.props?.['data-testid'] === 'agent-copy-continue')
  assert.ok(copyContinue)
  await copyContinue.props.onClick()
  await settle()
  tree = renderCard()
  assert.equal(copied.length, 1)
  assert.equal(copied[0].id, 'continue')
  assert.ok(copied[0].command.startsWith('tensorfold setup continue ') && copied[0].command.includes('--apply'), 'Continue copy emits managed setup --apply command')
  const copyCline = find(tree, (n) => n.type === 'button' && n.props?.['data-testid'] === 'agent-copy-cline')
  assert.ok(copyCline)
  await copyCline.props.onClick()
  await settle()
  assert.equal(copied[1].id, 'cline')
  assert.ok(copied[1].command.startsWith('tensorfold setup cline ') && !copied[1].command.includes('--apply'), 'Cline copy omits --apply')

  const claudeBtn = find(tree, (n) => n.type === 'button' && n.props?.['data-testid'] === 'agent-select-claude-code')
  claudeBtn.props.onKeyDown({ key: 'ArrowDown', preventDefault() {} })
  tree = renderCard()
  const applyBtn = find(tree, (n) => n.props?.['data-testid'] === 'agent-apply-button')
  await applyBtn.props.onClick()
  await settle()
  tree = renderCard()
  assert.ok(text(tree).includes('Applied'), 'Codex should show Applied for submitted config')

  // Changing model or baseUrl must immediately invalidate the previous Applied receipt.
  currentModel = 'TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit'
  tree = renderCard()
  assert.ok(!text(tree).includes('Applied'), 'Applied status must clear when model changes')

  // Stale in-flight apply completion must not certify a newer configuration.
  blockNextApply = true
  const applySlow = find(tree, (n) => n.props?.['data-testid'] === 'agent-apply-button')
  const slowPromise = applySlow.props.onClick()
  tree = renderCard()
  currentUrl = 'http://127.0.0.1:9090'
  tree = renderCard()
  assert.ok(pending.resolve !== null)
  pending.resolve()
  await slowPromise
  await settle()
  tree = renderCard()
  assert.ok(!text(tree).includes('Applied'), 'Stale in-flight apply must not mark new URL as Applied')

  blockNextApply = false
  failNextApply = true
  const applyFail = find(tree, (n) => n.props?.['data-testid'] === 'agent-apply-button')
  await applyFail.props.onClick()
  await settle()
  tree = renderCard()
  const alertNode = nodes(tree).find((n) => n.props?.role === 'alert')
  assert.ok(alertNode && text(alertNode).includes('Diagnostic, original text: config permission denied'))

  h.cleanup()
}

runInteractiveChecks().then(() => {
  console.log('PASS agentConnectModel and AgentConnectCard (6 agents, CLI contract, EN/ES, secret safety, receipt invalidation)')
}).catch((err) => {
  console.error(err)
  process.exit(1)
})
