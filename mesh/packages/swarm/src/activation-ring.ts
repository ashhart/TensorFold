import { zeroize } from '@tensorfold/core';

export const DEFAULT_ACTIVATION_RING_MAX_FRAMES = 64;
export const DEFAULT_ACTIVATION_RING_MAX_BYTES = 8 * 1024 * 1024;

export interface ActivationRingOptions {
  readonly maxFrames?: number;
  readonly maxBytes?: number;
}

export interface ActivationRingEntry {
  readonly stageIndex: number;
  readonly waveIndex: number;
  readonly posOffset: number;
  readonly seqLen: number;
  readonly frame: Uint8Array;
}

export interface ActivationRingPushMeta {
  readonly stageIndex: number;
  readonly waveIndex: number;
  readonly posOffset: number;
  readonly seqLen: number;
}

export class ActivationRingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ActivationRingError';
  }
}

export class ActivationRing {
  readonly maxFrames: number;
  readonly maxBytes: number;
  private readonly entries: ActivationRingEntry[] = [];
  private readonly truncatedStages = new Set<number>();
  private bytesUsed = 0;
  private evictedCount = 0;
  private rejectedCount = 0;
  private zeroizedFlag = false;

  constructor(options: ActivationRingOptions = {}) {
    const maxFrames = options.maxFrames ?? DEFAULT_ACTIVATION_RING_MAX_FRAMES;
    const maxBytes = options.maxBytes ?? DEFAULT_ACTIVATION_RING_MAX_BYTES;
    if (!Number.isSafeInteger(maxFrames) || maxFrames < 1) {
      throw new ActivationRingError('maxFrames must be a positive safe integer');
    }
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) {
      throw new ActivationRingError('maxBytes must be a positive safe integer');
    }
    this.maxFrames = maxFrames;
    this.maxBytes = maxBytes;
  }

  get frameCount(): number {
    return this.entries.length;
  }

  get totalBytes(): number {
    return this.bytesUsed;
  }

  get evictedFrames(): number {
    return this.evictedCount;
  }

  get rejectedFrames(): number {
    return this.rejectedCount;
  }

  get truncated(): boolean {
    return this.evictedCount > 0 || this.rejectedCount > 0;
  }

  get oldestPosition(): number | null {
    if (this.zeroizedFlag || this.entries.length === 0) return null;
    let minPos = this.entries[0]!.posOffset;
    for (let i = 1; i < this.entries.length; i++) {
      if (this.entries[i]!.posOffset < minPos) minPos = this.entries[i]!.posOffset;
    }
    return minPos;
  }

  get isZeroized(): boolean {
    return this.zeroizedFlag;
  }

  isStageTruncated(stageIndex: number): boolean {
    return this.truncatedStages.has(stageIndex);
  }

  push(meta: ActivationRingPushMeta, encodedFrame: Uint8Array): boolean {
    if (this.zeroizedFlag) {
      throw new ActivationRingError('Cannot push into a zeroized ActivationRing');
    }
    if (!(encodedFrame instanceof Uint8Array) || encodedFrame.byteLength === 0) {
      throw new ActivationRingError('encodedFrame must be a non-empty Uint8Array');
    }
    if (!Number.isSafeInteger(meta.stageIndex) || meta.stageIndex < 0) {
      throw new ActivationRingError('stageIndex must be a non-negative integer');
    }
    if (!Number.isSafeInteger(meta.waveIndex) || meta.waveIndex < 0) {
      throw new ActivationRingError('waveIndex must be a non-negative integer');
    }
    if (!Number.isSafeInteger(meta.posOffset) || meta.posOffset < 0 || !Number.isSafeInteger(meta.seqLen) || meta.seqLen < 1) {
      throw new ActivationRingError('Invalid posOffset or seqLen');
    }
    if (encodedFrame.byteLength > this.maxBytes) {
      this.rejectedCount += 1;
      this.truncatedStages.add(meta.stageIndex);
      return false;
    }

    while (
      this.entries.length >= this.maxFrames ||
      this.bytesUsed + encodedFrame.byteLength > this.maxBytes
    ) {
      const oldest = this.entries.shift();
      if (!oldest) break;
      this.bytesUsed -= oldest.frame.byteLength;
      zeroize(oldest.frame);
      this.evictedCount += 1;
      this.truncatedStages.add(oldest.stageIndex);
    }

    const ownedCopy = new Uint8Array(encodedFrame.byteLength);
    ownedCopy.set(encodedFrame);
    this.entries.push({
      stageIndex: meta.stageIndex,
      waveIndex: meta.waveIndex,
      posOffset: meta.posOffset,
      seqLen: meta.seqLen,
      frame: ownedCopy,
    });
    this.bytesUsed += ownedCopy.byteLength;
    return true;
  }

  getReplayFrames(
    stageIndex: number,
    afterWaveIndex: number,
    currentWaveIndex: number,
    currentPosOffset: number,
  ): readonly ActivationRingEntry[] | null {
    if (this.zeroizedFlag) return null;
    if (!Number.isSafeInteger(currentWaveIndex) || currentWaveIndex < 0 || !Number.isSafeInteger(afterWaveIndex) || afterWaveIndex < -1) {
      return null;
    }
    if (currentWaveIndex === 0 || afterWaveIndex >= currentWaveIndex - 1) return [];
    if (afterWaveIndex === -1 && this.truncatedStages.has(stageIndex)) return null;

    const neededStart = afterWaveIndex + 1;
    const neededCount = currentWaveIndex - neededStart;
    const slice = this.entries.filter(
      (e) => e.stageIndex === stageIndex && e.waveIndex >= neededStart && e.waveIndex < currentWaveIndex,
    );
    if (slice.length !== neededCount) return null;
    if (afterWaveIndex === -1 && (slice[0]!.waveIndex !== 0 || slice[0]!.posOffset !== 0)) {
      return null;
    }
    for (let i = 0; i < slice.length; i++) {
      const entry = slice[i]!;
      if (entry.waveIndex !== neededStart + i) return null;
      if (i > 0) {
        const prev = slice[i - 1]!;
        if (entry.posOffset !== prev.posOffset + prev.seqLen) return null;
      }
    }
    const last = slice[slice.length - 1]!;
    if (last.posOffset + last.seqLen !== currentPosOffset) return null;
    return slice;
  }

  peekStageFrames(stageIndex: number): readonly ActivationRingEntry[] {
    if (this.zeroizedFlag) return [];
    return this.entries.filter((e) => e.stageIndex === stageIndex);
  }

  peekAllFrames(): readonly ActivationRingEntry[] {
    if (this.zeroizedFlag) return [];
    return [...this.entries];
  }

  zeroize(): void {
    for (const entry of this.entries) {
      zeroize(entry.frame);
    }
    this.entries.length = 0;
    this.bytesUsed = 0;
    this.zeroizedFlag = true;
  }
}
