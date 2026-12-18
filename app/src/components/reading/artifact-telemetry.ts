import { createContext, useContext } from 'react'
import type { ArtifactPreviewTelemetry } from '../../lib/artifact-preview'

export const ArtifactTelemetryContext = createContext<ArtifactPreviewTelemetry | null>(null)

export function useArtifactTelemetry(): ArtifactPreviewTelemetry | null {
  try {
    return useContext(ArtifactTelemetryContext)
  } catch {
    return null
  }
}
