import { constants, promises as fs } from 'node:fs'
import path from 'node:path'
import type { EngineInstalledModel, EngineEvent, EngineModelGenerationSettings, EngineModelLibrarySnapshot, Readiness } from '../types'
import { FAMILY_TITLES, SUGGESTED_MODELS, drafterFor } from './catalog'
import { parseInfoOutput, parseModelsOutput, runEngineCli, type ModelInfo } from './cli'
import { isLocalModelId, type ModelLibrary } from './library'
import type { ModelRevisions } from './model-revisions'
import { assertRepoId, hasCachedSnapshot, repoCacheDir, repoCachedBytes, type EngineBinary } from './paths'
import type { EnginePreferenceStore } from './preferences'
import type { LearningCopies } from './learning-copy'
import type { EngineSupervisor } from './supervisor'

// What the engine can load: cached/downloaded checkpoints and linked library checkpoints, the
// argument each one is launched with, its drafter companion, and whether it fits this Mac.

export interface InstalledModelsDeps {
  binary: () => EngineBinary | null
  requireBinary: () => EngineBinary
  env: () => NodeJS.ProcessEnv
  hub: () => string
  library: ModelLibrary
  revisions: ModelRevisions
  preferences: EnginePreferenceStore
  learningCopies: LearningCopies
  modelSettings: (repo: string) => EngineModelGenerationSettings | null
  memoryLimitFor: EngineSupervisor['memoryLimitFor']
  // Whether a download for this repo is queued or running.
  isPulling: (repo: string) => boolean
  emit: (event: EngineEvent) => void
  onInstalled?: (repos: string[]) => void
}

export class InstalledModels {
  private cache: EngineInstalledModel[] | null = null
  private readonly localRepos = new Map<string, string>()

  constructor(private readonly deps: InstalledModelsDeps) {}

  invalidate(): void {
    this.cache = null
  }

  // The canonical repo a library checkpoint resolved to, once it has been resolved.
  canonical(id: string): string | undefined {
    return this.localRepos.get(id)
  }

  async info(repo: string, settings = this.deps.modelSettings(repo)): Promise<ModelInfo> {
    const binary = this.deps.requireBinary()
    const argument = await this.argument(repo)
    const env = this.deps.env()
    const result = await runEngineCli(binary, ['info', argument], env)
    if (result.code !== 0) throw new Error((result.stdout || result.stderr).trim().split(/\r?\n/)[0] || `tensorfold-native info ${repo} failed.`)
    const info = parseInfoOutput(result.stdout)
    if (info.qwen27StartupFits === undefined) return info

    const drafter = settings?.speculativeDecoding === 'off' ? null : drafterFor(this.canonical(repo) ?? repo)
    const drafterBytes = drafter ? await this.cachedBytes(drafter) : null
    const limit = this.deps.memoryLimitFor(info.modelType)
    if (info.memoryFloorBytes + (drafterBytes ?? 0) <= limit) return info

    // Price the fallback with the same stream count and context that serve will use.
    const args = ['info', argument, '--parallel', '1']
    if (settings) args.push('--context', String(settings.contextTokens))
    try {
      const single = await runEngineCli(binary, args, env)
      if (single.code !== 0) return info
      const quote = parseInfoOutput(single.stdout)
      if (quote.qwen27StartupFits && quote.memoryFloorBytes + (drafterBytes ?? 0) <= limit) return { ...quote, serveParallel: 1 }
    } catch {
      // Keep the original estimate if the runtime cannot price the fallback.
    }
    return info
  }

  async argument(repo: string): Promise<string> {
    assertRepoId(repo)
    if (isLocalModelId(repo)) {
      const local = await this.deps.library.resolve(repo)
      if (local.repo && (this.deps.isPulling(local.repo) || this.deps.isPulling(this.requiredDrafter(repo, local.repo) ?? ''))) throw new Error('Wait for the model download to finish before loading it.')
      if (local.repo) this.localRepos.set(repo, local.repo)
      return local.path
    }
    if (this.deps.isPulling(repo)) throw new Error('Wait for the model download to finish before loading it.')
    if (repo === this.deps.preferences.get().learningModel) {
      const owned = await this.deps.learningCopies.existing(repo)
      if (!owned) throw new Error('The private Living Weights model is missing; preserve its profile before repairing it.')
      return owned
    }
    const selected = await this.deps.revisions.selected(repo)
    if (selected) return selected
    if (!await hasCachedSnapshot(this.deps.hub(), repo)) {
      const local = await this.localDrafter(repo)
      if (local) return local.path
    }
    return repo
  }

  async cachedBytes(repo: string): Promise<number | null> {
    try {
      const selected = await this.deps.revisions.selected(repo)
      if (selected) return this.deps.revisions.snapshotBytes(selected)
      if (await hasCachedSnapshot(this.deps.hub(), repo)) return repoCachedBytes(this.deps.hub(), repo)
      return (await this.localDrafter(repo))?.weightsBytes ?? null
    } catch { return null }
  }

  // Drafter-only checkpoints (config.json carries dflash_config, as the library scanner reads it) are
  // companions, not chat models: 1.2.10 lists them but they get no row. Any unreadable or malformed
  // config counts as "not known to be a drafter", so the row stays exactly as before.
  async isDrafterOnly(repo: string): Promise<boolean> {
    try {
      // Cache containment, as library.ts and model-revisions.ts do it: only the real folders under the
      // hub root count, so a symlinked or escaping cache folder simply reads as "not known".
      const hub = await fs.realpath(this.deps.hub())
      const root = repoCacheDir(hub, repo)
      if (await fs.realpath(root) !== root) return false
      const candidate = await this.deps.revisions.selected(repo) ?? await this.unpinnedSnapshot(root)
      // Canonical, then contained: macOS hands out /var/... whose realpath is /private/var/..., so the
      // real folder is compared by prefix against the canonical root instead of by string equality.
      const directory = await this.canonicalInside(root, candidate)
      if (!directory) return false
      const raw = await this.readCacheFile(path.join(directory, 'config.json'), path.join(root, 'blobs'), 128 * 1024)
      if (raw == null) return false
      const config: any = JSON.parse(raw)
      return !!config && typeof config === 'object' && !!config.dflash_config
    } catch { return false }
  }

  // The engine's own resolution (zig/src/cli/hub.zig cachedSnapshot): refs/main's revision when that
  // snapshot is on disk, else the newest non-symlink snapshot holding a config.json, so a pruned ref or
  // a checkpoint another HF client downloaded still resolves. A missing ref is no ref, not an abort.
  async unpinnedSnapshot(root: string): Promise<string | null> {
    // Every intermediate folder must be the real folder under the repo root, not a link elsewhere. The
    // root is canonicalised first so a prefix such as macOS /var (-> /private/var) still contains them.
    const canonical = await fs.realpath(root).catch(() => null)
    if (!canonical) return null
    // Only snapshots is required: a cache another client left without a refs folder is still a cache,
    // and no ref simply means the newest validated snapshot wins.
    const refs = await this.canonicalInside(canonical, path.join(canonical, 'refs'))
    const snapshots = await this.canonicalInside(canonical, path.join(canonical, 'snapshots'))
    if (!snapshots) return null
    // No blob root: an HF ref is a plain file, so a link there is refused.
    const ref = refs ? await this.readCacheFile(path.join(refs, 'main'), null, 256).catch(() => null) : null
    if (ref) {
      const revision = ref.trim()
      if (/^[0-9a-fA-F]{40}$/.test(revision)) {
        const named = await this.snapshotDir(snapshots, revision)
        if (named) return named
      }
    }
    let newest: string | null = null
    let newestMtime = -1
    for (const name of await fs.readdir(snapshots).catch(() => [])) {
      const candidate = await this.snapshotDir(snapshots, name)
      if (!candidate) continue
      const stat = await fs.stat(candidate).catch(() => null)
      if (!stat || stat.mtimeMs <= newestMtime) continue
      const config = await fs.stat(path.join(candidate, 'config.json')).catch(() => null)
      if (!config || !config.isFile()) continue
      newestMtime = stat.mtimeMs
      newest = candidate
    }
    return newest
  }

  // One snapshot entry, as the engine's rule reads it: a real folder (not a link) inside the canonical
  // snapshots dir, so its returned path can be handed straight to the config read.
  private async snapshotDir(snapshots: string, name: string): Promise<string | null> {
    const candidate = path.join(snapshots, name)
    const stat = await fs.lstat(candidate).catch(() => null)
    if (!stat || stat.isSymbolicLink() || !stat.isDirectory()) return null
    return this.canonicalInside(snapshots, candidate)
  }

  // The real path a cache entry resolves to, kept only while it stays under its canonical parent.
  private async canonicalInside(parent: string, candidate: string | null): Promise<string | null> {
    if (!candidate) return null
    const real = await fs.realpath(candidate).catch(() => null)
    return real && real.startsWith(parent + path.sep) ? real : null
  }

  // One bounded read from an open handle, no symlink hop past the folder's own blobs (library.ts's json()).
  private async readCacheFile(file: string, blobRoot: string | null, maxBytes: number): Promise<string | null> {
    const link = await fs.lstat(file)
    let actual = file
    if (link.isSymbolicLink()) {
      // Hugging Face stores a snapshot's config.json as a link into this repo's own blobs folder.
      if (blobRoot === null) return null
      // Both sides are canonical, so a hub reached through a symlinked prefix still matches.
      const blobs = await fs.realpath(blobRoot).catch(() => null)
      // The blob root itself must be this repo's real folder (library.ts's check): a blobs link that
      // points at another folder is not this repo's cache, even if the file lands inside its target.
      if (!blobs || blobs !== blobRoot) return null
      actual = await fs.realpath(file).catch(() => null) ?? ''
      if (!actual || path.dirname(actual) !== blobs || actual.endsWith('.incomplete') || actual.endsWith('.ranges')) return null
    } else if (!link.isFile()) return null
    const handle = await fs.open(actual, constants.O_RDONLY | constants.O_NOFOLLOW)
    try {
      const stat = await handle.stat()
      if (!stat.isFile() || stat.size > maxBytes) return null
      const data = Buffer.alloc(stat.size)
      if ((await handle.read(data, 0, data.length, 0)).bytesRead !== data.length) return null
      return data.toString('utf8')
    } finally { await handle.close() }
  }

  requiredDrafter(model: string, canonical = this.localRepos.get(model) ?? model): string | null {
    return this.deps.modelSettings(model)?.speculativeDecoding === 'off' ? null : drafterFor(canonical)
  }

  private async localDrafter(repo: string) {
    // Resolve only a known companion identity, never an arbitrary repo against a nearby folder.
    if (!SUGGESTED_MODELS.some((model) => drafterFor(model.repo) === repo)) return null
    const entries = (await this.deps.library.snapshot()).models.filter((model) => model.repo === repo && model.drafterOnly && model.complete)
    if (entries.length !== 1) return null
    return this.deps.library.resolve(entries[0].id, true)
  }

  async list(refresh = false): Promise<EngineInstalledModel[]> {
    if (this.cache && !refresh) return this.cache
    if (!this.deps.binary()) return []
    const listed = await runEngineCli(this.deps.requireBinary(), ['models'], this.deps.env())
    const selected = await this.deps.revisions.read()
    const models = new Map(parseModelsOutput(listed.stdout).map((model) => [model.repo, model]))
    for (const repo of Object.keys(selected)) if (!models.has(repo)) models.set(repo, { repo, family: '', modelType: '' })
    const out: EngineInstalledModel[] = []
    for (const model of models.values()) {
      if (await this.isDrafterOnly(model.repo)) continue // Companion checkpoint: the model it drafts for carries the row.
      const drafter = this.requiredDrafter(model.repo)
      const drafterBytes = drafter ? await this.cachedBytes(drafter) : null
      const entry: EngineInstalledModel = { ...model, source: selected[model.repo] ? 'download' : 'cache', format: null, contextTokens: null, weightsBytes: null, memoryFloorBytes: null, fitsMemory: null, drafter, drafterInstalled: drafter ? drafterBytes != null : null }
      try {
        const info = await this.info(model.repo)
        entry.family = info.family
        entry.modelType = info.modelType
        entry.format = info.format
        entry.contextTokens = info.contextTokens
        entry.weightsBytes = info.weightsBytes
        entry.memoryFloorBytes = info.memoryFloorBytes + (drafterBytes ?? 0)
        entry.fitsMemory = entry.memoryFloorBytes <= this.deps.memoryLimitFor(info.modelType)
      } catch {
        if (selected[model.repo]) continue // Never present a different legacy ref as the selected model.
        /* Legacy listed but unreadable: keep the row without sizes. */
      }
      out.push(entry)
    }
    for (const local of (await this.deps.library.snapshot()).models.filter((model) => model.loadable)) {
      try {
        const checked = await this.deps.library.resolve(local.id)
        const drafter = checked.repo ? this.requiredDrafter(local.id, checked.repo) : null
        const drafterBytes = drafter ? await this.cachedBytes(drafter) : null
        const memoryFloorBytes = checked.memoryFloorBytes == null ? null : checked.memoryFloorBytes + (drafterBytes ?? 0)
        if (checked.repo) this.localRepos.set(local.id, checked.repo)
        out.push({ repo: local.id, source: 'library', title: local.title, localPath: checked.path, family: FAMILY_TITLES[checked.modelType!] ?? checked.modelType!, modelType: checked.modelType!, format: checked.format, contextTokens: null, weightsBytes: checked.weightsBytes, memoryFloorBytes, fitsMemory: memoryFloorBytes == null ? null : memoryFloorBytes <= this.deps.memoryLimitFor(checked.modelType), drafter, drafterInstalled: drafter ? drafterBytes != null : null })
      } catch { /* Moved or changed checkpoints are unavailable until scanned again. */ }
    }
    this.cache = out
    this.deps.emit({ kind: 'installed', installed: out })
    this.deps.onInstalled?.(out.map((m) => m.repo))
    return out
  }

  async readiness(model: string | null): Promise<Readiness> {
    if (!this.deps.binary()) return { ready: false, reason: 'needs-endpoint', message: 'The TensorFold engine is missing from this build.' }
    const installed = await this.list().catch(() => [])
    if (!installed.length) return { ready: false, reason: 'needs-model', message: 'Download a model for the built-in TensorFold engine in Models.' }
    const entry = model ? installed.find((m) => m.repo === model) : installed[0]
    if (!entry) return { ready: false, reason: 'needs-model', message: `${model} is not downloaded. Open Models to get it.` }
    if (entry.source === 'library') {
      try { await this.deps.library.resolve(entry.repo) } catch (error) { return { ready: false, reason: 'needs-model', message: (error as Error).message } }
      if (entry.drafter && await this.cachedBytes(entry.drafter) == null) return { ready: false, reason: 'needs-model', message: `${entry.repo} needs its drafter ${entry.drafter}. Scan the companion checkpoint again in Models.` }
    }
    if (entry.fitsMemory === false) return { ready: false, reason: 'needs-model', message: `${entry.repo} needs more memory than this Mac allows. Pick a smaller model in Models.` }
    if (entry.drafter && entry.drafterInstalled === false) return { ready: false, reason: 'needs-model', message: `${entry.repo} needs its drafter ${entry.drafter}. Download the model again in Models.` }
    return { ready: true, reason: 'ok', message: '' }
  }

  async librarySnapshot(): Promise<EngineModelLibrarySnapshot> {
    const snapshot = await this.deps.library.snapshot()
    for (const model of snapshot.models) {
      const drafter = model.repo ? this.requiredDrafter(model.id, model.repo) : null
      if (!drafter || !model.loadable) continue
      const bytes = await this.cachedBytes(drafter)
      if (bytes == null) { model.loadable = false; model.reason = `This checkpoint needs its drafter ${drafter}. Download the full model in Models or scan the companion checkpoint too.` }
      else if (model.memoryFloorBytes != null) {
        model.memoryFloorBytes += bytes
        model.fitsMemory = model.memoryFloorBytes <= this.deps.memoryLimitFor(model.modelType)
        if (!model.fitsMemory) { model.loadable = false; model.reason = 'This model and its drafter need more model memory than the current hardware allows.' }
      }
    }
    return snapshot
  }

  // After the library's folders or scan results change: relist, then answer with the fresh library.
  async libraryChanged(): Promise<EngineModelLibrarySnapshot> {
    this.cache = null
    await this.list(true)
    return this.librarySnapshot()
  }
}
