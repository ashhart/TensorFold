import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { assertMemoryContribution } from '../../shared/thread-memory-policy'
import { computeDiff, diffStat } from './diff'
import { listSkills, viewSkill, renderSkillView } from './skill-access'
import { blockedReadReason, blockedWriteReason } from './command-policy'
import { commandOutputWithRedactionNotice } from './command-output-redaction'
import { redactSecretValues } from './secret-detection'
import { SECRET_MASK } from './security'
import { checkEditedSyntax, isGatedCodePath, syntaxGateMessage } from './edit-syntax-gate'
import { rel } from './tool-paths'
import { collectFiles, combinedDiff, DEFAULT_GLOB_RESULTS, MAX_GLOB_RESULTS, parseApplyPatchText, patchSummary, replaceLiteral, replacementHunksFromArgs, SKIP_DIRS, stagePatchOperations, stageReplacementHunks, validateRelativePattern, writeAppliedChanges } from './tool-patch'
import { assertFetchableUrl, fetchText, parseNewsRss, stripHtml } from './tool-web'
import { executeParallelWebTool } from './tool-parallel-search'
import { executeKeenableWebTool } from './tool-keenable-search'
import { isManagedOutputRef } from './context-governance'
import { boundedRegexSearch } from './bounded-regex-search'
import { workspaceContentSha256 } from './atomic-file-write'
import { isRemote, relWorkspace, resolveWorkspacePath, shArg, workspaceBackend } from './tool-workspace'
import { inspectFailure } from './workspace-backend'
import type { ToolContext, ToolResult } from './tools'

const READ_FILE_MAX_CHARS = 48_000

function isHomeFolder(folder: string): boolean {
  const home = path.resolve(os.homedir())
  const target = path.resolve(folder)
  return target === home
}

export async function executeWorkspaceTool(name: string, args: Record<string, any>, ctx: ToolContext): Promise<ToolResult | null> {
  switch (name) {
      // App-control (#42). These don't touch the workspace — they describe an
      // action the renderer applies (creates + navigation immediately; settings
      // via a confirm chip). The model gets a short acknowledgement back.
      case 'create_project': {
        const projectName = String(args.name ?? '').trim()
        if (!projectName) return { ok: false, output: 'A project name is required.' }
        const folder = args.folder ? String(args.folder).trim() : undefined
        if (folder) {
          if (!folder.startsWith('/')) return { ok: false, output: 'Project folder must be an absolute path (starting with "/"), or omitted.' }
          // The folder must exist and must not be the user's home directory — a
          // project writes AGENTS.md/CLAUDE.md into its cwd, so never let the model
          // point that at $HOME or a nonexistent path. Full validation (home-folder
          // guard incl. symlink resolution) runs again server-side on projects:create.
          try {
            const stat = await fs.stat(folder)
            if (!stat.isDirectory()) return { ok: false, output: `Project folder is not a directory: ${folder}` }
          } catch {
            return { ok: false, output: `Project folder does not exist: ${folder}` }
          }
          if (isHomeFolder(folder)) return { ok: false, output: 'Refusing to use your home folder as a project workspace. Pick a project subfolder instead.' }
        }
        return { ok: true, title: 'Create project', meta: projectName, output: `Creating project “${projectName}”${folder ? ` in ${folder}` : ''}.`, appAction: { kind: 'create_project', payload: { name: projectName, folder } } }
      }
      case 'create_room': {
        const roomName = String(args.name ?? '').trim() || 'New room'
        return { ok: true, title: 'Create room', meta: roomName, output: `Creating room “${roomName}”.`, appAction: { kind: 'create_room', payload: { name: roomName, projectId: args.projectId ? String(args.projectId) : undefined } } }
      }
      case 'create_kanban_ticket': {
        const ticketTitle = String(args.title ?? '').trim()
        if (!ticketTitle) return { ok: false, output: 'A ticket title is required.' }
        const TYPES = ['epic', 'task', 'subticket', 'bug'], PRIORITIES = ['low', 'medium', 'high', 'urgent']
        const type = args.type != null ? String(args.type) : undefined
        const priority = args.priority != null ? String(args.priority) : undefined
        if (type && !TYPES.includes(type)) return { ok: false, output: `Invalid ticket type "${type}". Use one of: ${TYPES.join(', ')}.` }
        if (priority && !PRIORITIES.includes(priority)) return { ok: false, output: `Invalid priority "${priority}". Use one of: ${PRIORITIES.join(', ')}.` }
        return { ok: true, title: 'Add kanban ticket', meta: ticketTitle, output: `Adding ticket “${ticketTitle}” to the board.`, appAction: { kind: 'create_kanban', payload: { title: ticketTitle, body: args.body ? String(args.body) : '', type, priority, projectId: args.projectId ? String(args.projectId) : undefined } } }
      }
      case 'open_view': {
        const VIEWS = ['home', 'projects', 'settings', 'plugins', 'automations', 'commandCentre', 'assistant']
        const view = String(args.view ?? '').trim()
        if (!VIEWS.includes(view)) return { ok: false, output: `Unknown view "${view}". Use one of: ${VIEWS.join(', ')}.` }
        return { ok: true, title: 'Open', meta: view, output: `Opening ${view}.`, appAction: { kind: 'open_view', payload: { view } } }
      }
      case 'change_setting': {
        const SETTING_VALUES: Record<string, string[]> = { theme: ['system', 'light', 'dark'], approvalMode: ['suggest', 'auto', 'readonly'], reasoningEffort: ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max', 'ultrathink', 'ultracode', 'dynamic', '512'] }
        const key = String(args.key ?? '').trim()
        const value = args.value != null ? String(args.value).trim() : ''
        if (!SETTING_VALUES[key]) return { ok: false, output: `Unknown setting "${key}". Use one of: ${Object.keys(SETTING_VALUES).join(', ')}.` }
        if (!SETTING_VALUES[key].includes(value)) return { ok: false, output: `Invalid value "${value}" for ${key}. Use one of: ${SETTING_VALUES[key].join(', ')}.` }
        return { ok: true, title: 'Change setting', meta: key, output: `Proposed: set ${key} to ${value}. Waiting for you to confirm.`, appAction: { kind: 'change_setting', payload: { key, value }, state: 'pending' } }
      }
      case 'suggest_skill': {
        // Propose (never create) a reusable Skill or Command. The user reviews + accepts.
        const kind = String(args.kind ?? 'skill').trim() === 'command' ? 'command' : 'skill'
        const name = String(args.name ?? '').trim()
        const body = String(args.body ?? '').trim()
        if (!name || !body) return { ok: false, output: 'suggest_skill needs a name and a body.' }
        assertMemoryContribution(ctx.currentThread ?? {}, ctx.memoryPolicy)
        if (!ctx.fileSuggestion) return { ok: true, title: 'Suggest', meta: name, output: 'Suggestions are unavailable here.' }
        ctx.fileSuggestion({
          kind,
          name,
          body,
          description: args.description != null ? String(args.description) : '',
          argHint: args.argHint != null ? String(args.argHint) : undefined,
          rationale: args.rationale != null ? String(args.rationale) : '',
        })
        return { ok: true, title: kind === 'command' ? 'Suggest command' : 'Suggest skill', meta: name, output: `Filed a ${kind} suggestion "${name}". The user can review and save it from Skills & Commands — nothing was created.` }
      }
      case 'skills_list': {
        const list = listSkills(ctx.skills)
        if (!list.length) return { ok: true, title: 'Skills', output: 'No saved skills.' }
        return { ok: true, title: 'Skills', meta: `${list.length}`, output: list.map((s) => `- ${s.name}: ${s.description || '(no description)'}`).join('\n') }
      }
      case 'skill_view': {
        const skill = viewSkill(ctx.skills, String(args.name ?? ''))
        if (!skill) return { ok: false, output: `No enabled skill named "${args.name}". Use skills_list to see available skills.` }
        return { ok: true, title: 'Skill', meta: skill.name, output: renderSkillView(skill) }
      }
      case 'list_dir': {
        const dir = resolveWorkspacePath(ctx, args.path)
        const entries = await workspaceBackend(ctx).readdir(dir)
        const sorted = entries
          .filter((e) => !e.name.startsWith('.'))
          .sort((a, b) => Number(b.isDirectory) - Number(a.isDirectory) || a.name.localeCompare(b.name))
        const list = sorted.map((e) => (e.isDirectory ? `${e.name}/` : e.name)).join('\n')
        return { ok: true, output: list || '(empty)', title: relWorkspace(ctx, dir), path: relWorkspace(ctx, dir), meta: `${sorted.length} items` }
      }

      case 'save_artifact': {
        if (!ctx.registerArtifact || !ctx.currentThread) return { ok: false, output: 'Artifact registration is not available in this run context.', meta: 'unavailable' }
        const title = String(args.title ?? '').trim()
        if (!title) return { ok: false, output: 'save_artifact requires a title.', meta: 'invalid' }
        const hasPath = typeof args.path === 'string' && args.path.trim().length > 0
        const hasContent = typeof args.content === 'string' && args.content.length > 0
        if (!hasPath && !hasContent) return { ok: false, output: 'Provide the path of an existing file OR inline content.', meta: 'invalid' }
        if (hasPath && hasContent) return { ok: false, output: 'Provide a path OR content, not both.', meta: 'invalid' }
        if (hasPath && (ctx.workspace?.kind === 'ssh' || ctx.backend?.kind === 'ssh')) {
          return {
            ok: false,
            output: 'Path-backed artifacts from SSH workspaces cannot be previewed or exported safely yet. Save bounded inline content, or copy the output into a managed local artifact first.',
            meta: 'remote_unsupported',
          }
        }
        let filePath: string | null = null
        let sizeBytes: number | null = null
        if (hasPath) {
          // Same confinement as read_file: the path must resolve inside the workspace,
          // and the file must actually exist (an artifact is evidence, not a promise). Use
          // metadata for the size: reading the entire file merely to register it defeats the
          // bounded preview/export path and lets a huge artifact exhaust local or SSH memory.
          filePath = resolveWorkspacePath(ctx, args.path)
          try {
            const info = await workspaceBackend(ctx).stat(filePath)
            if (!info.isFile || !Number.isSafeInteger(info.size) || info.size < 0) throw new Error('not a regular file')
            sizeBytes = info.size
          } catch (err) {
            return inspectFailure(args.path, err)
          }
        }
        const artifact = ctx.registerArtifact({
          title,
          kind: typeof args.kind === 'string' ? args.kind : null,
          path: filePath,
          inlineText: hasContent ? redactSecretValues(String(args.content), SECRET_MASK).text : null,
          sizeBytes,
          provenance: {
            threadId: ctx.currentThread.id,
            tool: 'save_artifact',
            workspace: ctx.workspace ?? { kind: 'local', path: ctx.cwd },
            sourceRef: typeof args.source_ref === 'string' && args.source_ref.trim() ? args.source_ref.trim() : null,
          },
        })
        return { ok: true, output: `Registered artifact "${artifact.title}" (${artifact.kind}).`, title: `Artifact: ${artifact.title}`, meta: artifact.kind }
      }

      case 'read_file': {
        const requestedPath = String(args.path ?? '')
        const managed = isManagedOutputRef(requestedPath)
        if (!managed) {
          const readBlock = blockedReadReason(requestedPath)
          if (readBlock) return { ok: false, output: `Blocked by TensorFold safety policy: ${readBlock}.`, meta: 'blocked' }
        }
        const file = managed ? requestedPath : resolveWorkspacePath(ctx, requestedPath)
        const offsetValue = Number(args.offset ?? 1)
        const limitValue = Number(args.limit ?? 2000)
        const offset = Math.max(1, Number.isFinite(offsetValue) ? Math.trunc(offsetValue) : 1)
        const limit = Math.max(1, Number.isFinite(limitValue) ? Math.trunc(limitValue) : 2000)
        const backend = managed ? null : workspaceBackend(ctx)
        if (backend?.readFileRange) {
          const range = await backend.readFileRange(file, { offset, limit, maxChars: READ_FILE_MAX_CHARS, signal: ctx.signal })
          const note = !range.bounded ? '' : range.longLine
            ? `\n[read_file bounded by TensorFold: line ${offset} alone is longer than the output limit; showing its first ${READ_FILE_MAX_CHARS.toLocaleString()} chars. Use the search tool to find what you need inside it.]`
            : `\n[read_file bounded by TensorFold: showing ${range.lines} lines within the output limit. Continue with offset=${range.nextOffset}, or use a smaller limit.]`
          const redacted = redactSecretValues(range.text + note, SECRET_MASK)
          const count = redacted.hits.length
          const label = relWorkspace(ctx, file)
          return {
            ok: true, output: commandOutputWithRedactionNotice(redacted.text, count), title: label, path: label,
            meta: `${range.totalLines ?? `at least ${offset + range.lines - 1}`} lines${range.bounded ? ' · bounded' : ''}${count ? ` · redacted=${count}` : ''}`,
          }
        }
        const raw = managed ? await ctx.readManagedOutput?.(requestedPath) : await backend!.readFile(file, { signal: ctx.signal })
        if (raw == null) return { ok: false, output: 'Managed output was not found or is no longer available.', title: requestedPath, path: requestedPath, meta: 'missing' }
        const allLines = raw.split('\n')
        const slice = allLines.slice(offset - 1, offset - 1 + limit)
        const numbered = slice.map((l, i) => `${String(offset + i).padStart(5)}\t${l}`).join('\n')
        // Char bound (VST-016): the line limit alone cannot bound a file with enormous lines
        // (minified bundles, single-line JSON). Cut at the last whole line under the budget —
        // or mid-line when even ONE line exceeds it — and say exactly how to continue.
        if (numbered.length > READ_FILE_MAX_CHARS) {
          const cutAt = numbered.lastIndexOf('\n', READ_FILE_MAX_CHARS)
          const kept = cutAt > 0 ? numbered.slice(0, cutAt) : numbered.slice(0, READ_FILE_MAX_CHARS)
          const shownLines = cutAt > 0 ? kept.split('\n').length : 1
          const note = cutAt > 0
            ? `[read_file bounded by TensorFold: this range is ${numbered.length.toLocaleString()} chars; showing ${shownLines} of the ${slice.length} lines requested (file has ${allLines.length} lines). Continue with offset=${offset + shownLines}, or use a smaller limit.]`
            : `[read_file bounded by TensorFold: line ${offset} alone is ${numbered.length.toLocaleString()}+ chars (file has ${allLines.length} lines); showing its first ${READ_FILE_MAX_CHARS.toLocaleString()} chars. Use the search tool to find what you need inside it.]`
          const label = managed ? requestedPath : relWorkspace(ctx, file)
          const redactedBounded = redactSecretValues(`${kept}\n${note}`, SECRET_MASK)
          const boundedCount = managed ? 0 : redactedBounded.hits.length
          return {
            ok: true,
            output: commandOutputWithRedactionNotice(redactedBounded.text, boundedCount),
            title: label,
            path: label,
            meta: `${allLines.length} lines · bounded${boundedCount ? ` · redacted=${boundedCount}` : ''}`,
          }
        }
        const label = managed ? requestedPath : relWorkspace(ctx, file)
        const redacted = redactSecretValues(numbered, SECRET_MASK)
        const count = managed ? 0 : redacted.hits.length
        return {
          ok: true,
          output: commandOutputWithRedactionNotice(redacted.text, count),
          title: label,
          path: label,
          meta: `${allLines.length} lines${count ? ` · redacted=${count}` : ''}`,
        }
      }

      case 'write_file': {
        const backend = workspaceBackend(ctx)
        const file = resolveWorkspacePath(ctx, args.path)
        const writeBlock = blockedWriteReason(relWorkspace(ctx, file))
        if (writeBlock) return { ok: false, output: `Blocked by TensorFold safety policy: ${writeBlock}.`, meta: 'blocked' }
        let before = ''
        let existed = false
        try {
          before = await backend.readFile(file, { signal: ctx.signal })
          existed = true
        } catch (error) {
          // A read failure for an existing path is not proof that the path is new.
          // Fail closed instead of replacing a permission error or raced entry.
          if (await backend.exists(file)) throw error
        }
        const newContent = args.content ?? ''
        // Syntax gate: never overwrite an EXISTING code file with something that no longer
        // parses (hand the error back so the model self-corrects). A brand-new file is only
        // flagged, not blocked — scaffolding can legitimately be written in pieces. Fail-open.
        let gateNote = ''
        if (isGatedCodePath(file) && newContent) {
          const syn = await checkEditedSyntax(file, newContent)
          if (!syn.ok) {
            if (existed) return { ok: false, output: syntaxGateMessage(relWorkspace(ctx, file), syn.error || 'parse error'), title: relWorkspace(ctx, file), path: relWorkspace(ctx, file) }
            gateNote = `\n⚠ Heads up: this new file may have a syntax error — ${syn.error}`
          }
        }
        await backend.writeFile(file, newContent, existed
          ? { expectedSha256: workspaceContentSha256(before) }
          : { ifExists: 'error' })
        const diff = computeDiff(before, newContent)
        const { added, removed } = diffStat(diff)
        return {
          ok: true,
          output: `${existed ? `Updated ${relWorkspace(ctx, file)}` : `Created ${relWorkspace(ctx, file)}`}${gateNote}`,
          title: relWorkspace(ctx, file),
          path: relWorkspace(ctx, file),
          diff,
          changedPaths: [relWorkspace(ctx, file)],
          meta: `+${added} −${removed}`,
        }
      }

      case 'edit_file': {
        const backend = workspaceBackend(ctx)
        const file = resolveWorkspacePath(ctx, args.path)
        const writeBlock = blockedWriteReason(relWorkspace(ctx, file))
        if (writeBlock) return { ok: false, output: `Blocked by TensorFold safety policy: ${writeBlock}.`, meta: 'blocked' }
        const before = await backend.readFile(file, { signal: ctx.signal })
        const oldS = args.old_string ?? ''
        const count = oldS ? before.split(oldS).length - 1 : 0
        if (count === 0) return { ok: false, output: `String not found in ${relWorkspace(ctx, file)}.`, title: relWorkspace(ctx, file), path: relWorkspace(ctx, file) }
        if (count > 1) return { ok: false, output: `String is not unique (${count} matches) in ${relWorkspace(ctx, file)}.`, title: relWorkspace(ctx, file), path: relWorkspace(ctx, file) }
        const after = replaceLiteral(before, oldS, args.new_string ?? '')
        // Syntax gate: edit_file always modifies an existing file, so a broken result is a
        // mistake — block and report it rather than persisting unparseable code.
        if (isGatedCodePath(file)) {
          const syn = await checkEditedSyntax(file, after)
          if (!syn.ok) return { ok: false, output: syntaxGateMessage(relWorkspace(ctx, file), syn.error || 'parse error'), title: relWorkspace(ctx, file), path: relWorkspace(ctx, file) }
        }
        await backend.writeFile(file, after, { expectedSha256: workspaceContentSha256(before) })
        const diff = computeDiff(before, after)
        const { added, removed } = diffStat(diff)
        return { ok: true, output: `Edited ${relWorkspace(ctx, file)}`, title: relWorkspace(ctx, file), path: relWorkspace(ctx, file), diff, changedPaths: [relWorkspace(ctx, file)], meta: `+${added} −${removed}` }
      }

      case 'apply_patch': {
        const changes = typeof args.patch === 'string' && args.patch.trim()
          ? await stagePatchOperations(ctx.cwd, parseApplyPatchText(args.patch))
          : await stageReplacementHunks(ctx.cwd, replacementHunksFromArgs(args))
        // Syntax gate (all-or-nothing): if any hunk would leave an EXISTING code file
        // unparseable, write NONE of them and report — so a multi-file patch can't half-apply
        // a broken edit. New files added by the patch (no prior content) are not blocked.
        for (const ch of changes) {
          // A move with hunks rewrites the file too; only a plain rename keeps the old text unchecked.
          if (ch.kind === 'delete' || (ch.kind === 'move' && ch.after === ch.before) || !ch.before) continue
          if (!isGatedCodePath(ch.finalPath) || !ch.after) continue
          const syn = await checkEditedSyntax(ch.finalPath, ch.after)
          if (!syn.ok) return { ok: false, output: syntaxGateMessage(ch.finalPath, syn.error || 'parse error'), title: ch.finalPath, path: ch.finalPath }
        }
        await writeAppliedChanges(ctx.cwd, changes)
        const diff = combinedDiff(changes)
        const { added, removed } = diffStat(diff)
        const onePath = changes.length === 1 ? changes[0].finalPath : undefined
        return {
          ok: true,
          output: patchSummary(changes),
          title: changes.length === 1 ? onePath : 'Patch',
          path: onePath,
          diff,
          changedPaths: [...new Set(changes.flatMap((change) => [change.filePath, change.finalPath]).filter(Boolean))],
          meta: `${changes.length} file${changes.length === 1 ? '' : 's'} · +${added} −${removed}`,
        }
      }

      case 'web_search': {
        if (args.provider === 'parallel') return await executeParallelWebTool(name, args, ctx)
        if (args.provider === 'keenable') return await executeKeenableWebTool(name, args, ctx)
        if (args.provider != null && args.provider !== 'google_news') return { ok: false, output: 'Unknown web search provider.' }
        const query = String(args.query ?? '').trim()
        if (!query) return { ok: false, output: 'Search query is required.', title: 'Web search' }
        const rawLimit = Number(args.limit ?? 5)
        const limit = Math.max(1, Math.min(8, Number.isFinite(rawLimit) ? Math.floor(rawLimit) : 5))
        const url = new URL('https://news.google.com/rss/search')
        url.searchParams.set('q', query)
        url.searchParams.set('hl', 'en-US')
        url.searchParams.set('gl', 'US')
        url.searchParams.set('ceid', 'US:en')
        const fetched = await fetchText(url, 10_000)
        if (fetched.status < 200 || fetched.status >= 300) {
          return { ok: false, output: `Search failed: HTTP ${fetched.status} ${fetched.statusText}`.trim(), title: query, meta: 'web' }
        }
        const results = parseNewsRss(fetched.text, limit)
        const output = results.map((result, index) => [
          `${index + 1}. ${result.title}`,
          `   ${result.url}`,
          result.snippet ? `   ${result.snippet}` : '',
        ].filter(Boolean).join('\n')).join('\n\n')
        return { ok: true, output: output || 'No web results found.', title: query, meta: `${results.length} results` }
      }

      case 'web_fetch': {
        if (args.provider === 'parallel') return await executeParallelWebTool(name, args, ctx)
        if (args.provider === 'keenable') return await executeKeenableWebTool(name, args, ctx)
        if (args.provider != null && args.provider !== 'direct') return { ok: false, output: 'Unknown web fetch provider.' }
        // assertFetchableUrl validates the host string AND DNS-resolves it, so a
        // public name that resolves to an internal/metadata IP is rejected before
        // we fetch. fetchText also re-checks every redirect hop.
        const url = await assertFetchableUrl(String(args.url ?? ''))
        const fetched = await fetchText(url, 10_000)
        const rawMax = Number(args.max_chars ?? 6000)
        const maxChars = Math.max(500, Math.min(12_000, Number.isFinite(rawMax) ? Math.floor(rawMax) : 6000))
        const body = fetched.contentType.includes('html') ? stripHtml(fetched.text) : fetched.text.replace(/\s+/g, ' ').trim()
        const title = fetched.contentType.includes('html')
          ? stripHtml(/<title[^>]*>([\s\S]*?)<\/title>/i.exec(fetched.text)?.[1] ?? url.hostname)
          : url.hostname
        const output = [
          `URL: ${url.href}`,
          `Status: ${fetched.status} ${fetched.statusText}`.trim(),
          `Content-Type: ${fetched.contentType || 'unknown'}`,
          '',
          body.slice(0, maxChars) || '(no readable text)',
        ].join('\n')
        return { ok: fetched.status >= 200 && fetched.status < 300, output, title, path: url.href, meta: 'web' }
      }

      case 'search': {
        const query: string = args.query ?? ''
        const base = resolveWorkspacePath(ctx, args.path)
        if (isRemote(ctx)) {
          const backend = workspaceBackend(ctx)
          // `cwd` is consumed by a remote shell, so lexical containment is not enough:
          // an in-root path may be a symlink to another tenant or `/etc`. Require the SSH
          // host's canonical proof before grep starts walking it.
          if (!backend.assertContained) throw new Error('Remote backend cannot verify workspace containment.')
          await backend.assertContained(base)
          const excludes = [...SKIP_DIRS].map((d) => `--exclude-dir=${shArg(d)}`).join(' ')
          const cmd = `grep -rInE -- ${shArg(query)} ${excludes} . 2>/dev/null | head -n 100`
          const res = await backend.exec(cmd, { cwd: base })
          // Drop hits from credential files: grep dumps line contents, so without this the
          // remote path would surface in-repo .env/credentials that read_file blocks (the
          // local walk already filters these; mirror it here).
          const hits = res.stdout.split('\n').filter(Boolean)
            .map((l) => l.replace(/^\.\//, ''))
            .filter((l) => !blockedReadReason(l.split(':', 1)[0]))
          return { ok: true, output: hits.length ? hits.join('\n') : 'No matches.', title: `"${query}"`, meta: `${hits.length} matches` }
        }
        const hits = (await boundedRegexSearch(base, query, SKIP_DIRS))
          .map((line) => line.replace(/^\.\//, ''))
          .filter((line) => !blockedReadReason(line.split(':', 1)[0]))
          .slice(0, 100)
          .map((line) => {
            const match = /^([^:]+):(\d+):(.*)$/.exec(line)
            return match ? `${rel(ctx.cwd, path.join(base, match[1]))}:${match[2]}: ${match[3].trim().slice(0, 200)}` : line.slice(0, 240)
          })
        return { ok: true, output: hits.length ? hits.join('\n') : 'No matches.', title: `"${query}"`, meta: `${hits.length} matches` }
      }

      case 'glob': {
        const pattern = validateRelativePattern(String(args.pattern ?? ''))
        const base = resolveWorkspacePath(ctx, args.path)
        const rawMax = Number(args.max_results ?? DEFAULT_GLOB_RESULTS)
        const max = Math.max(1, Math.min(MAX_GLOB_RESULTS, Number.isFinite(rawMax) ? Math.floor(rawMax) : DEFAULT_GLOB_RESULTS))
        if (isRemote(ctx)) {
          const backend = workspaceBackend(ctx)
          // `find` has the same remote-cwd symlink boundary as grep above.
          if (!backend.assertContained) throw new Error('Remote backend cannot verify workspace containment.')
          await backend.assertContained(base)
          const namePart = pattern.split('/').pop() || pattern
          const cmd = `find . -type f -name ${shArg(namePart)} -not -path '*/.*' -not -path '*/node_modules/*' -not -path '*/dist/*' 2>/dev/null | sed 's|^\\./||' | head -n ${max}`
          const res = await backend.exec(cmd, { cwd: base })
          const remoteHits = res.stdout.split('\n').filter(Boolean).filter((p) => !blockedReadReason(p))
          return {
            ok: true,
            output: remoteHits.length ? remoteHits.join('\n') : 'No matches.',
            title: pattern,
            path: args.path ? relWorkspace(ctx, base) : undefined,
            meta: `${remoteHits.length}${remoteHits.length >= max ? '+' : ''} files`,
          }
        }
        const hits = await collectFiles(ctx.cwd, base, pattern, max)
        return {
          ok: true,
          output: hits.length ? hits.join('\n') : 'No matches.',
          title: pattern,
          path: args.path ? rel(ctx.cwd, base) : undefined,
          meta: `${hits.length}${hits.length >= max ? '+' : ''} files`,
        }
      }

  }
  return null
}
