import React from 'react'

export interface RenderErrorBoundaryProps {
  children?: React.ReactNode
  fallbackText?: string
  resetKey?: string | number
  fullPage?: boolean
}

interface RenderErrorBoundaryState {
  failed: boolean
  resetKey?: string | number
}

// Isolate transcript and root render errors so a bad block cannot blank the window.
export class RenderErrorBoundary extends React.Component<RenderErrorBoundaryProps, RenderErrorBoundaryState> {
  state: RenderErrorBoundaryState = { failed: false, resetKey: this.props.resetKey }

  static getDerivedStateFromError(): Partial<RenderErrorBoundaryState> {
    return { failed: true }
  }

  static getDerivedStateFromProps(
    props: RenderErrorBoundaryProps,
    state: RenderErrorBoundaryState,
  ): Partial<RenderErrorBoundaryState> | null {
    if (props.resetKey !== state.resetKey) return { failed: false, resetKey: props.resetKey }
    return null
  }

  componentDidCatch(): void {
    // Failure state is surfaced in the fallback UI without crashing sibling rows.
  }

  render(): React.ReactNode {
    if (!this.state.failed) return this.props.children
    if (this.props.fullPage) {
      return (
        <div role="alert" className="flex h-full min-h-[240px] flex-col items-center justify-center gap-3 p-6 text-center text-ink">
          <div className="text-[15px] font-medium">This view could not be rendered.</div>
          <button
            type="button"
            onClick={() => this.setState({ failed: false })}
            className="rounded-lg border border-line bg-card px-3 py-1.5 text-[13px] font-medium text-ink-2 hover:bg-ink-5 hover:text-ink"
          >
            Retry
          </button>
        </div>
      )
    }
    return (
      <div role="alert" className="rounded-lg border border-line bg-card-2 px-3 py-2 text-[13px] text-ink-2">
        <div>This message block could not be rendered.</div>
        {this.props.fallbackText ? (
          <pre className="mt-1.5 max-h-48 overflow-auto whitespace-pre-wrap break-words font-mono text-[12px] text-ink-3">{this.props.fallbackText}</pre>
        ) : null}
      </div>
    )
  }
}
