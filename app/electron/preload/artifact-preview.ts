import type { ArtifactPreviewApi } from '../../shared/artifact-preview'

export function artifactPreviewPreload(invoke: (channel: string, ...args: unknown[]) => Promise<any>): ArtifactPreviewApi {
  return {
    createArtifactPreview: (input) => invoke('artifactPreview:create', input),
    releaseArtifactPreview: (token) => invoke('artifactPreview:release', token),
  }
}
