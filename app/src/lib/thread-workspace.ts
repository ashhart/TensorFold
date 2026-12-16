import type { Project, Thread, WorkspaceLocation } from './types'
import { projectedProjectHostId } from './store/shared/proxy-state'

export function effectiveThreadWorkspace(
  thread: Pick<Thread, 'projectId' | 'workspace'>,
  project: Pick<Project, 'id' | 'workspace'> | null | undefined,
): WorkspaceLocation | null {
  if (thread.workspace) return thread.workspace
  return project && thread.projectId === project.id ? project.workspace ?? null : null
}

export function effectiveThreadCwd(
  thread: Pick<Thread, 'cwd' | 'projectId' | 'workspace'>,
  project: Pick<Project, 'id' | 'cwd' | 'workspace'> | null | undefined,
): string {
  const workspace = effectiveThreadWorkspace(thread, project)
  if (workspace?.kind === 'ssh') return workspace.path
  return thread.cwd || workspace?.path || (project && thread.projectId === project.id ? project.cwd : '') || ''
}

export function threadOrchestratorHostId(
  thread: Pick<Thread, 'projectId' | 'orchestratorHostId'>,
  project: Pick<Project, 'id' | 'executionTarget' | 'orchestratorId'> | null | undefined,
): string | null {
  if (thread.orchestratorHostId) return thread.orchestratorHostId
  if (project && thread.projectId === project.id) return projectedProjectHostId(project)
  return null
}

export function threadUsesLocalWorkspaceTools(
  thread: Pick<Thread, 'projectId' | 'orchestratorHostId'>,
  project: Pick<Project, 'id' | 'executionTarget' | 'orchestratorId'> | null | undefined,
): boolean {
  return threadOrchestratorHostId(thread, project) === null
}
