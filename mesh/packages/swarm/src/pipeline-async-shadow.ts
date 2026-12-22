import type { ShadowHopHandle } from './pipeline-hop.js';
import { SwarmPipelineError } from './pipeline-types.js';

export class AsyncShadowTracker {
  readonly inFlightPeers = new Set<string>();
  private readonly maxInFlight: number;
  private readonly onFatal?: () => void;
  private readonly tasks = new Set<Promise<void>>();
  private readonly handles = new Set<ShadowHopHandle>();
  private fatalError: Error | null = null;

  constructor(maxInFlight: number, onFatal?: () => void) {
    this.maxInFlight = maxInFlight;
    this.onFatal = onFatal;
  }

  canSchedule(): boolean {
    return this.tasks.size < this.maxInFlight && this.fatalError === null;
  }

  track(handle: ShadowHopHandle, run: () => Promise<void>): void {
    const peerId = handle.hop.peer.peerId;
    this.inFlightPeers.add(peerId);
    this.handles.add(handle);
    let task!: Promise<void>;
    task = (async (): Promise<void> => {
      try {
        await run();
      } catch (err) {
        if (this.fatalError === null) {
          this.fatalError = err instanceof Error ? err : new SwarmPipelineError('ShadowVerificationFailed', 'Async shadow check failed');
          this.abortAll();
          this.onFatal?.();
        }
      } finally {
        this.handles.delete(handle);
        this.inFlightPeers.delete(peerId);
        this.tasks.delete(task);
      }
    })();
    this.tasks.add(task);
  }

  abortAll(): void {
    for (const h of this.handles) h.abort();
  }

  async drain(): Promise<void> {
    while (this.tasks.size > 0) {
      await Promise.allSettled(Array.from(this.tasks));
    }
  }

  throwIfFailed(): void {
    if (this.fatalError !== null) throw this.fatalError;
  }
}
