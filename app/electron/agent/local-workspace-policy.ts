import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import type { WorkspaceLocation } from './types'

export interface RemoteWorkspaceScope { confineToHome?: boolean }

function deny(message: string): never {
  throw Object.assign(new Error(message), { code: 403 })
}

// App data folders (state, settings, credentials) a paired device must never use as a workspace.
const protectedRoots = new Set<string>()

/** Register an app data folder (VONTRA_HOME, Electron userData) that paired devices may not open or contain. */
export function registerPairedProtectedRoot(root: string | null | undefined): void {
  if (root && path.isAbsolute(root)) protectedRoots.add(path.resolve(root))
}

async function canonicalProtectedRoots(home: string): Promise<string[]> {
  const roots = new Set([path.join(home, '.vontra'), ...protectedRoots])
  if (process.env.VONTRA_HOME?.trim() && path.isAbsolute(process.env.VONTRA_HOME.trim())) roots.add(path.resolve(process.env.VONTRA_HOME.trim()))
  const out: string[] = []
  for (const root of roots) out.push(await fs.realpath(root).catch(() => root))
  return out
}

const within = (child: string, parent: string) => child === parent || child.startsWith(parent + path.sep)

export async function canonicalHomeDirectory(target: string, home = os.homedir(), allowHome = true): Promise<string> {
  if (!target || !path.isAbsolute(target)) deny('Paired workspaces require an absolute directory inside the home folder.')
  const [canonical, canonicalHome] = await Promise.all([fs.realpath(target), fs.realpath(home)])
  if (canonical === path.parse(canonical).root || (canonical !== canonicalHome && !canonical.startsWith(canonicalHome + path.sep))) {
    deny('Directory access is limited to the home folder for paired devices.')
  }
  if (!allowHome && canonical === canonicalHome) deny('Choose a project directory below the home folder.')
  // Hidden folders under home hold app data, keys and tool config; paired devices stay out of all of them.
  if (path.relative(canonicalHome, canonical).split(path.sep).some((segment) => segment.startsWith('.'))) {
    deny('Paired devices cannot use hidden folders.')
  }
  for (const root of await canonicalProtectedRoots(canonicalHome)) {
    if (within(canonical, root) || (!allowHome && within(root, canonical))) deny('Paired devices cannot use app data folders.')
  }
  if (!(await fs.stat(canonical)).isDirectory()) deny('Workspace path is not a directory.')
  return canonical
}

/** Produce one authoritative local path, rejecting ambiguous cwd/workspace bindings. */
export async function resolvePairedWorkspace(cwd: string, workspace?: WorkspaceLocation | null, home = os.homedir()): Promise<string> {
  if (workspace && workspace.kind !== 'local') deny('Paired sessions are limited to local home workspaces.')
  const canonical = await canonicalHomeDirectory(cwd, home, false)
  if (workspace) {
    const effective = await canonicalHomeDirectory(workspace.path, home, false)
    if (effective !== canonical) deny('Project cwd and local workspace path must identify the same directory.')
  }
  return canonical
}
