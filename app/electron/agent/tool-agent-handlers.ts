import { promises as fs } from 'node:fs'
import path from 'node:path'
import { randomUUID } from 'node:crypto'
import { blockedCommandReason, commandNetworkReason } from './command-policy'
import { commandOutputWithRedactionNotice, redactCommandStreams } from './command-output-redaction'
import { summarizeSandboxArtifactBundle, runSandboxedCommand, sandboxProfileForCommand, taskSandboxNetworkOverride } from './sandbox'
import { normalizeVisualizationSpec } from './tool-visualization'
import { SKIP_DIRS } from './tool-patch'
import { isRemote, shArg, workspaceBackend } from './tool-workspace'
import type { WorkspaceBackend } from './workspace-backend'
import type { SubAgentMessageKind } from './types'
import type { ToolContext, ToolResult } from './tools'

interface RemoteCommandSnapshot { root: string; prefix: string; tree: string }

async function captureRemoteCommandSnapshot(backend: WorkspaceBackend, cwd: string): Promise<RemoteCommandSnapshot | null> {
  const token = randomUUID().replace(/-/g, '')
  const script = [
    'set -eu',
    'root=$(git rev-parse --show-toplevel 2>/dev/null) || exit 3',
    'prefix=$(git rev-parse --show-prefix 2>/dev/null) || exit 3',
    'common=$(cd "$root" && git rev-parse --git-common-dir 2>/dev/null) || exit 3',
    'case "$common" in /*) ;; *) common="$root/$common" ;; esac',
    `idx="$common/vontra-command-index-${token}"`,
    'trap \'rm -f "$idx"\' EXIT HUP INT TERM',
    'if git rev-parse --verify --quiet HEAD >/dev/null; then GIT_INDEX_FILE="$idx" git read-tree HEAD; fi',
    'cd "$root"',
    'GIT_INDEX_FILE="$idx" git add -A -- .',
    'tree=$(GIT_INDEX_FILE="$idx" git write-tree)',
    'printf \'%s\\0%s\\0%s\\0\' "$root" "$prefix" "$tree"',
  ].join('; ')
  const result = await backend.exec(script, { cwd, timeoutMs: 25_000 })
  if (result.code !== 0) return null
  const fields = result.stdout.split('\0')
  const [root, prefix, tree] = fields
  if (!root || !/^[0-9a-f]{40,64}$/i.test(tree ?? '')) return null
  return { root, prefix: String(prefix ?? '').replace(/\\/g, '/').replace(/^\/+|\/+$/g, ''), tree }
}

async function remoteCommandChangedPaths(
  backend: WorkspaceBackend,
  cwd: string,
  before: RemoteCommandSnapshot | null,
): Promise<string[]> {
  if (!before) return []
  const after = await captureRemoteCommandSnapshot(backend, cwd)
  if (!after || after.root !== before.root) return []
  const diff = await backend.exec(
    `git diff --name-only -z --no-renames ${shArg(before.tree)} ${shArg(after.tree)} --`,
    { cwd: before.root, timeoutMs: 25_000 },
  )
  if (diff.code !== 0) return []
  const base = `/${before.prefix}`.replace(/\/+$/, '') || '/'
  return [...new Set(diff.stdout.split('\0').filter(Boolean).map((repoPath) =>
    path.posix.relative(base, `/${repoPath.replace(/^\/+/, '')}`) || '.',
  ))].sort()
}

export async function executeAgentTool(name: string, args: Record<string, any>, ctx: ToolContext): Promise<ToolResult | null> {
  switch (name) {
      case 'launch_subagent': {
        if (!ctx.launchSubAgent) return { ok: false, output: 'Sub-agent launcher is not available in this run.' }
        const task = String(args.task ?? '').trim()
        if (!task) return { ok: false, output: 'launch_subagent requires a task.' }
        const launched = await ctx.launchSubAgent({
          task,
          name: typeof args.name === 'string' ? args.name : null,
          model: typeof args.model === 'string' ? args.model : null,
          providerId: typeof args.providerId === 'string' ? args.providerId : null,
          accountId: typeof args.accountId === 'string' ? args.accountId : null,
          agent: typeof args.agent === 'string' ? args.agent : null,
          background: args.background === true,
        })
        return {
          ok: launched.agent.status !== 'failed' && launched.agent.status !== 'cancelled',
          output: launched.output,
          title: launched.agent.name,
          path: launched.agent.parent.label,
          meta: `sub-agent ${launched.agent.status}`,
          subAgent: launched.agent,
        }
      }

      case 'launch_subagents': {
        if (!ctx.launchSubAgent) return { ok: false, output: 'Sub-agent launcher is not available in this run.' }
        const launchSubAgent = ctx.launchSubAgent
        const rawTasks = Array.isArray(args.tasks) ? args.tasks : []
        const batchAgent = typeof args.agent === 'string' ? args.agent.trim() : ''
        const tasks = rawTasks
          // A plain-string task has no fields of its own, so it takes the batch agent preset too.
          .map((item) => typeof item === 'string'
            ? { task: item.trim(), name: '', model: '', providerId: '', accountId: '', agent: batchAgent, background: undefined as boolean | undefined }
            : {
              task: String(item?.task ?? '').trim(),
              name: String(item?.name ?? '').trim(),
              model: String(item?.model ?? '').trim(),
              providerId: String(item?.providerId ?? '').trim(),
              accountId: String(item?.accountId ?? '').trim(),
              agent: typeof item?.agent === 'string' ? item.agent.trim() : batchAgent,
              background: typeof item?.background === 'boolean' ? item.background : undefined,
            })
          .filter((item) => item.task)
          .slice(0, 3)
        if (!tasks.length) return { ok: false, output: 'launch_subagents requires at least one task.' }

        const results = await Promise.all(tasks.map(async (task, index) => {
          try {
            const launched = await launchSubAgent({
              task: task.task,
              name: task.name || null,
              model: task.model || null,
              providerId: task.providerId || null,
              accountId: task.accountId || null,
              agent: task.agent || null,
              background: task.background ?? (args.background === true),
            })
            const label = launched.agent.name || task.name || `Sub-agent ${index + 1}`
            return {
              ok: launched.agent.status !== 'failed' && launched.agent.status !== 'cancelled',
              output: `${index + 1}. ${label}: ${launched.output}`,
            }
          } catch (error: any) {
            return { ok: false, output: `${index + 1}. ${task.name || `Sub-agent ${index + 1}`}: failed: ${error?.message ?? error}` }
          }
        }))
        const omitted = rawTasks.length > tasks.length ? `\n\n${rawTasks.length - tasks.length} extra task(s) were not launched; batch limit is 3.` : ''
        return {
          ok: results.every((result) => result.ok),
          output: results.map((result) => result.output).join('\n') + omitted,
          title: 'Sub-agent batch',
          meta: `${tasks.length} launched${rawTasks.length > tasks.length ? ` · ${rawTasks.length - tasks.length} omitted` : ''}`,
        }
      }

      case 'subagent_status': {
        const ids = Array.isArray(args.agent_ids)
          ? new Set(args.agent_ids.map((value: unknown) => String(value)).filter(Boolean))
          : null
        const currentThreadId = ctx.currentThread?.id
        const agents = (ctx.listSubAgents?.() ?? [])
          .filter((agent) => (!!ctx.currentSubAgentId && agent.id === ctx.currentSubAgentId) || [agent.threadId, agent.parent?.threadId].filter(Boolean).every((id) => id === currentThreadId || ctx.threads?.some((thread) => thread.id === id)))
          .filter((agent) => ids?.size ? ids.has(agent.id) : !currentThreadId || agent.threadId === currentThreadId)
          .sort((a, b) => b.updatedAt - a.updatedAt)
          .slice(0, 30)
        if (!agents.length) return { ok: true, output: 'No matching sub-agents.', title: 'Sub-agent status', meta: '0 agents' }
        ctx.recordRecallSources?.([...new Set(agents.flatMap((agent) => [agent.threadId, agent.parent?.threadId]).filter((id): id is string => !!id))])
        ctx.assertRecallSourcesAllowed?.()
        const output = agents.map((agent, index) => {
          const unread = agent.messages.filter((message) =>
            (message.audience === 'parent' || message.audience === 'both') && message.readByParentAt === null,
          )
          const questions = unread.filter((message) => message.kind === 'question').length
          return [
          `${index + 1}. ${agent.name} [${agent.status}]`,
          `   id: ${agent.id}`,
          `   task: ${agent.task}`,
          unread.length ? `   attention: ${unread.length} unread${questions ? ` · ${questions} question${questions === 1 ? '' : 's'}` : ''}` : '',
          agent.result ? `   result: ${agent.result.slice(0, 3000)}` : '',
          agent.error ? `   error: ${agent.error.slice(0, 1000)}` : '',
          ].filter(Boolean).join('\n')
        }).join('\n\n')
        return { ok: true, output, title: 'Sub-agent status', meta: `${agents.length} agents` }
      }

      case 'subagent_send': {
        if (!ctx.sendSubAgentMessage) return { ok: false, output: 'Sub-agent mailbox is not available in this run.' }
        const agentId = String(args.agent_id ?? ctx.currentSubAgentId ?? '').trim()
        const text = String(args.text ?? '').trim()
        if (!agentId || !text) return { ok: false, output: 'subagent_send requires an agent id and message text.' }
        if (ctx.currentSubAgentId && agentId !== ctx.currentSubAgentId) {
          return { ok: false, output: 'A child sub-agent may only write to its own mailbox.' }
        }
        const kind = typeof args.kind === 'string' ? args.kind as SubAgentMessageKind : undefined
        const message = ctx.sendSubAgentMessage({
          agentId,
          text,
          kind,
          replyToId: typeof args.reply_to_id === 'string' ? args.reply_to_id : null,
        })
        return {
          ok: true,
          output: `Mailbox ${message.kind} sent. id=${message.id}`,
          title: 'Sub-agent message',
          path: agentId,
          meta: message.kind,
        }
      }

      case 'subagent_inbox': {
        if (!ctx.readSubAgentMessages) return { ok: false, output: 'Sub-agent mailbox is not available in this run.' }
        const agentId = String(args.agent_id ?? ctx.currentSubAgentId ?? '').trim()
        if (!agentId) return { ok: false, output: 'subagent_inbox requires an agent id.' }
        if (ctx.currentSubAgentId && agentId !== ctx.currentSubAgentId) {
          return { ok: false, output: 'A child sub-agent may only read its own mailbox.' }
        }
        const messages = ctx.readSubAgentMessages({
          agentId,
          unreadOnly: args.unread_only !== false,
          markRead: args.mark_read !== false,
        })
        const output = messages.length
          ? messages.map((message) => [
            `[${message.id}] ${message.kind} from ${message.sender}${message.replyToId ? ` (reply to ${message.replyToId})` : ''}`,
            message.text,
          ].join('\n')).join('\n\n')
          : 'No matching mailbox messages.'
        return { ok: true, output, title: 'Sub-agent inbox', path: agentId, meta: `${messages.length} messages` }
      }

      case 'visualize': {
        const visualization = normalizeVisualizationSpec(args)
        const counts = [
          visualization.nodes?.length ? `${visualization.nodes.length} nodes` : '',
          visualization.bars?.length ? `${visualization.bars.length} bars` : '',
          visualization.metrics?.length ? `${visualization.metrics.length} metrics` : '',
          visualization.events?.length ? `${visualization.events.length} events` : '',
        ].filter(Boolean).join(' · ')
        return {
          ok: true,
          output: `Rendered ${visualization.kind} visualization "${visualization.title}".`,
          title: visualization.title,
          visualization,
          meta: counts || visualization.kind,
        }
      }

      case 'run_command': {
        const command: string = args.command ?? ''
        const blocked = blockedCommandReason(command)
        if (blocked) return { ok: false, output: `Blocked by TensorFold safety policy: ${blocked}.`, command, meta: 'blocked' }
        const networkReason = ctx.networkCapabilityAllowed === false ? commandNetworkReason(command, isRemote(ctx)) : null
        if (networkReason) return { ok: false, output: `Blocked by ticket capability policy: ${networkReason}; add the network capability to run it.`, command, meta: 'blocked' }
        const profile = sandboxProfileForCommand(command)
        if (isRemote(ctx)) {
          const startedRemote = Date.now()
          const backend = workspaceBackend(ctx)
          const mutationBaseline = profile === 'read-only' ? null : await captureRemoteCommandSnapshot(backend, ctx.cwd).catch(() => null)
          const res = await backend.exec(command, { cwd: ctx.cwd, timeoutMs: 120_000, signal: ctx.signal })
          const changedPaths = await remoteCommandChangedPaths(backend, ctx.cwd, mutationBaseline).catch(() => [])
          const msRemote = Date.now() - startedRemote
          const streams = redactCommandStreams(res.stdout, res.stderr)
          const out = [streams.stdout, streams.stderr].filter(Boolean).join('\n').trim()
          return {
            ok: res.code === 0,
            output: commandOutputWithRedactionNotice(out || (res.code === 0 ? '(no output)' : `Exited with code ${res.code}`), streams.redactionCount),
            command,
            meta: `exit ${res.code} · ${msRemote}ms · ssh${streams.redactionCount ? ` · redacted=${streams.redactionCount}` : ''}`,
            changedPaths,
          }
        }
        const started = Date.now()
        const result = await runSandboxedCommand(command, {
          cwd: ctx.cwd,
          profile,
          // Only a command already classified as network-bearing can use the task
          // network toggle. Opaque build/interpreter profiles remain network-denied.
          allowNetwork: taskSandboxNetworkOverride(profile, ctx.allowSandboxNetwork),
          timeoutMs: 120_000,
          maxBuffer: 8 * 1024 * 1024,
          signal: ctx.signal,
        })
        const ms = Date.now() - started
        const out = [result.stdout, result.stderr].filter(Boolean).join('\n').trim()
        const redactionCount = result.redactionCount ?? 0
        // The artifact record rides as metadata for the UI; the model sees only the command output.
        return {
          ok: result.code === 0,
          output: commandOutputWithRedactionNotice(out || (result.code === 0 ? '(no output)' : `Exited with code ${result.code}`), redactionCount),
          command,
          meta: `exit ${result.code} · ${ms}ms · sandbox=${result.profile} · ${result.implementation}${result.artifacts ? ` · artifacts=${result.artifacts.id}` : ''}${redactionCount ? ` · redacted=${redactionCount}` : ''}`,
          sandboxArtifacts: result.artifacts,
          ...(result.artifacts ? { artifacts: summarizeSandboxArtifactBundle(result.artifacts) } : {}),
          changedPaths: [...new Set([
            ...(result.changedPaths ?? []),
            ...(result.artifacts?.diffs.map((entry) => entry.path) ?? []),
          ])],
        }
      }

      case 'repo_wiki': {
        const root = ctx.cwd
        const out: string[] = []
        try {
          const pkg = JSON.parse(await fs.readFile(path.join(root, 'package.json'), 'utf8'))
          out.push(`# ${pkg.name ?? path.basename(root)}`)
          if (pkg.description) out.push(`\n${pkg.description}`)
          const scripts = Object.entries(pkg.scripts ?? {})
          if (scripts.length) { out.push('\n## Scripts'); for (const [k, v] of scripts) out.push(`- \`npm run ${k}\`: ${v}`) }
          const deps = Object.keys(pkg.dependencies ?? {})
          if (deps.length) out.push(`\n## Key dependencies\n${deps.slice(0, 24).join(', ')}`)
        } catch { out.push(`# ${path.basename(root)}`) }

        const KNOWN = ['index.html', 'vite.config.ts', 'vite.config.js', 'tsconfig.json', 'next.config.js', 'src/main.tsx', 'src/main.ts', 'src/index.tsx', 'src/App.tsx', 'electron/main.ts', 'server.ts', 'Dockerfile', 'docker-compose.yml', 'AGENTS.md', 'CLAUDE.md', 'README.md']
        const present: string[] = []
        for (const f of KNOWN) { try { await fs.access(path.join(root, f)); present.push(f) } catch { /* absent */ } }
        if (present.length) out.push(`\n## Entry points & config\n${present.map((f) => `- ${f}`).join('\n')}`)

        out.push('\n## Structure')
        const tree: string[] = []
        const walk = async (dir: string, prefix: string, depth: number) => {
          if (depth > 2 || tree.length > 200) return
          let entries: any[] = []
          try { entries = await fs.readdir(dir, { withFileTypes: true }) } catch { return }
          const filtered = entries
            .filter((e) => !e.name.startsWith('.') && !SKIP_DIRS.has(e.name))
            .sort((a, b) => Number(b.isDirectory()) - Number(a.isDirectory()) || a.name.localeCompare(b.name))
          for (const e of filtered.slice(0, 40)) {
            tree.push(`${prefix}${e.name}${e.isDirectory() ? '/' : ''}`)
            if (e.isDirectory()) await walk(path.join(dir, e.name), prefix + '  ', depth + 1)
          }
        }
        await walk(root, '', 0)
        out.push(tree.join('\n'))
        return { ok: true, output: out.join('\n'), title: 'Repo map', meta: `${present.length} key files` }
      }

  }
  return null
}
