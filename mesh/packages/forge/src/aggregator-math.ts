import { createHash } from 'node:crypto';
import { ForgeError, secureZero } from './types.js';

export const FORGE_CHECKPOINT_DOMAIN = 'antseed-forge-checkpoint-v1\n';
export const DEFAULT_COSINE_THRESHOLD = 0.0;
export const DEFAULT_NORM_RATIO_LIMIT = 4.0;
export const DEFAULT_MIN_NORM_RATIO = 0.05;

export type ByzantineAggregationMode = 'trimmed_mean' | 'krum_median';

export interface RobustGradientEntry {
  readonly workerAnonId: string;
  readonly delta: Float32Array;
}

export interface RobustAggregateOptions {
  readonly mode: ByzantineAggregationMode;
  readonly maxByzantineFraction: number;
  readonly cosineThreshold?: number;
  readonly normRatioLimit?: number;
  readonly minNormRatio?: number;
}

export interface RobustAggregateResult {
  readonly aggregate: Float32Array;
  readonly aggregateL2Norm: number;
  readonly acceptedWorkers: readonly string[];
  readonly rejectedByzantineWorkers: readonly string[];
  readonly roundAborted: boolean;
}

export function l2Norm(vec: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i]!;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

export function allFiniteF32(vec: Float32Array): boolean {
  for (let i = 0; i < vec.length; i++) if (!Number.isFinite(vec[i]!)) return false;
  return true;
}

export function computeCheckpointSha256(roundIndex: number, weights: Float32Array): string {
  if (!Number.isSafeInteger(roundIndex) || roundIndex < 0 || roundIndex > 0xffffffff) {
    throw new ForgeError('InvalidInput', 'roundIndex must be a u32 integer');
  }
  const roundBuf = new Uint8Array(4);
  new DataView(roundBuf.buffer).setUint32(0, roundIndex, false);
  const weightBytes = new Uint8Array(weights.length * 4);
  const view = new DataView(weightBytes.buffer);
  try {
    for (let i = 0; i < weights.length; i++) view.setFloat32(i * 4, weights[i]!, true);
    return createHash('sha256')
      .update(FORGE_CHECKPOINT_DOMAIN, 'utf8')
      .update(roundBuf)
      .update(weightBytes)
      .digest('hex');
  } finally {
    secureZero(weightBytes);
  }
}

interface WorkerClassification {
  readonly honestIdx: number[];
  readonly acceptedWorkers: string[];
  readonly rejectedByzantineWorkers: string[];
  readonly aborted: boolean;
}

function classifyAgainstRobust(
  entries: readonly RobustGradientEntry[],
  robust: Float32Array,
  robustNorm: number,
  d: number,
  cosineThreshold: number,
  minNormRatio: number,
  normRatioLimit: number,
): WorkerClassification {
  if (!Number.isFinite(robustNorm) || robustNorm <= 0) {
    return { honestIdx: [], acceptedWorkers: [], rejectedByzantineWorkers: [], aborted: true };
  }
  const honestIdx: number[] = [];
  const acceptedWorkers: string[] = [];
  const rejectedByzantineWorkers: string[] = [];
  for (let i = 0; i < entries.length; i++) {
    const g = entries[i]!.delta;
    let dot = 0, wSq = 0;
    for (let j = 0; j < d; j++) {
      const gv = g[j]!;
      dot += gv * robust[j]!;
      wSq += gv * gv;
    }
    const workerNorm = Math.sqrt(wSq);
    const cosine = workerNorm > 0 ? dot / (workerNorm * robustNorm) : Number.NaN;
    const normRatio = workerNorm / robustNorm;
    if (
      workerNorm === 0
      || !Number.isFinite(cosine)
      || !Number.isFinite(normRatio)
      || cosine <= cosineThreshold
      || normRatio < minNormRatio
      || normRatio > normRatioLimit
    ) {
      rejectedByzantineWorkers.push(entries[i]!.workerAnonId);
    } else {
      honestIdx.push(i);
      acceptedWorkers.push(entries[i]!.workerAnonId);
    }
  }
  return {
    honestIdx,
    acceptedWorkers,
    rejectedByzantineWorkers,
    aborted: honestIdx.length === 0,
  };
}

function writeCoordinateMedian(
  entries: readonly RobustGradientEntry[],
  indices: readonly number[],
  d: number,
  out: Float32Array,
): void {
  const k = indices.length;
  const col = new Float64Array(k);
  const mid = k >> 1;
  try {
    for (let j = 0; j < d; j++) {
      for (let idx = 0; idx < k; idx++) col[idx] = entries[indices[idx]!]!.delta[j]!;
      col.sort();
      out[j] = k % 2 === 1 ? col[mid]! : 0.5 * (col[mid - 1]! + col[mid]!);
    }
  } finally {
    secureZero(col);
  }
}

export function aggregateRobustGradient(
  entries: readonly RobustGradientEntry[],
  options: RobustAggregateOptions,
): RobustAggregateResult {
  const n = entries.length;
  if (n < 1) throw new ForgeError('InvalidInput', 'Cannot aggregate zero gradients');
  const d = entries[0]!.delta.length;
  if (d < 1) throw new ForgeError('InvalidInput', 'Gradient dimension must be >= 1');
  for (const e of entries) {
    if (!(e.delta instanceof Float32Array) || e.delta.length !== d || !allFiniteF32(e.delta)) {
      throw new ForgeError('NonFiniteNumber', `Invalid or non-finite delta from ${e.workerAnonId}`);
    }
  }
  const maxFrac = options.maxByzantineFraction;
  if (!Number.isFinite(maxFrac) || maxFrac < 0 || maxFrac >= 0.5) {
    throw new ForgeError('InvalidInput', 'maxByzantineFraction must be in [0, 0.5)');
  }
  const cosineThreshold = options.cosineThreshold ?? DEFAULT_COSINE_THRESHOLD;
  const normRatioLimit = options.normRatioLimit ?? DEFAULT_NORM_RATIO_LIMIT;
  const minNormRatio = options.minNormRatio ?? DEFAULT_MIN_NORM_RATIO;
  if (!Number.isFinite(cosineThreshold) || cosineThreshold < -1 || cosineThreshold >= 1) {
    throw new ForgeError('InvalidInput', 'cosineThreshold must be in [-1, 1)');
  }
  if (!Number.isFinite(normRatioLimit) || normRatioLimit <= 1) {
    throw new ForgeError('InvalidInput', 'normRatioLimit must be > 1');
  }
  if (!Number.isFinite(minNormRatio) || minNormRatio <= 0 || minNormRatio >= 1) {
    throw new ForgeError('InvalidInput', 'minNormRatio must be in (0, 1)');
  }
  const f = Math.min(Math.floor(n * maxFrac), Math.floor((n - 1) / 2));

  if (options.mode === 'trimmed_mean') {
    const col = new Float64Array(n);
    const robust = new Float32Array(d);
    const aggregate = new Float32Array(d);
    let honestCol: Float64Array | undefined;
    try {
      const kept = n - 2 * f;
      for (let j = 0; j < d; j++) {
        for (let i = 0; i < n; i++) col[i] = entries[i]!.delta[j]!;
        col.sort();
        let sum = 0;
        for (let i = f; i < n - f; i++) sum += col[i]!;
        robust[j] = sum / kept;
      }
      const robustNorm = l2Norm(robust);
      const cls = classifyAgainstRobust(entries, robust, robustNorm, d, cosineThreshold, minNormRatio, normRatioLimit);
      if (cls.aborted) {
        return {
          aggregate,
          aggregateL2Norm: 0,
          acceptedWorkers: [],
          rejectedByzantineWorkers: cls.rejectedByzantineWorkers,
          roundAborted: true,
        };
      }
      const k = cls.honestIdx.length;
      const trimH = Math.min(Math.floor(k * maxFrac), Math.floor((k - 1) / 2));
      const keptH = k - 2 * trimH;
      honestCol = new Float64Array(k);
      for (let j = 0; j < d; j++) {
        for (let idx = 0; idx < k; idx++) honestCol[idx] = entries[cls.honestIdx[idx]!]!.delta[j]!;
        honestCol.sort();
        let sum = 0;
        for (let idx = trimH; idx < k - trimH; idx++) sum += honestCol[idx]!;
        aggregate[j] = sum / keptH;
      }
      const aggNorm = l2Norm(aggregate);
      if (!Number.isFinite(aggNorm) || aggNorm <= 0) {
        secureZero(aggregate);
        return {
          aggregate,
          aggregateL2Norm: 0,
          acceptedWorkers: [],
          rejectedByzantineWorkers: [],
          roundAborted: true,
        };
      }
      return {
        aggregate,
        aggregateL2Norm: aggNorm,
        acceptedWorkers: cls.acceptedWorkers,
        rejectedByzantineWorkers: cls.rejectedByzantineWorkers,
        roundAborted: false,
      };
    } finally {
      secureZero(col);
      secureZero(robust);
      if (honestCol) secureZero(honestCol);
    }
  }

  // Multi-Krum robust reference (enforcing n >= 2f + 3), then cosine/norm classification and coordinate-wise median.
  const dist = new Float64Array(n * n);
  const neighbors = new Float64Array(Math.max(1, n - 1));
  const scores = new Float64Array(n);
  const robust = new Float32Array(d);
  const aggregate = new Float32Array(d);
  try {
    for (let i = 0; i < n; i++) {
      const gi = entries[i]!.delta;
      for (let k = i + 1; k < n; k++) {
        const gk = entries[k]!.delta;
        let sq = 0;
        for (let j = 0; j < d; j++) {
          const diff = gi[j]! - gk[j]!;
          sq += diff * diff;
        }
        dist[i * n + k] = sq;
        dist[k * n + i] = sq;
      }
    }
    const effectiveF = n >= 5 ? Math.min(f, Math.floor((n - 3) / 2)) : 0;
    const m = n <= 1 ? 0 : Math.min(n - 1, Math.max(1, n - effectiveF - 2));
    for (let i = 0; i < n; i++) {
      let ptr = 0;
      for (let k = 0; k < n; k++) if (k !== i) neighbors[ptr++] = dist[i * n + k]!;
      neighbors.sort();
      let score = 0;
      for (let t = 0; t < m; t++) score += neighbors[t]!;
      scores[i] = score;
    }
    const order = Array.from({ length: n }, (_, i) => i).sort((a, b) =>
      scores[a]! !== scores[b]! ? scores[a]! - scores[b]! : a - b,
    );
    const keepCount = Math.max(1, n - effectiveF);
    const topIdx = order.slice(0, keepCount);
    writeCoordinateMedian(entries, topIdx, d, robust);
    const robustNorm = l2Norm(robust);
    const cls = classifyAgainstRobust(entries, robust, robustNorm, d, cosineThreshold, minNormRatio, normRatioLimit);
    if (cls.aborted) {
      return {
        aggregate,
        aggregateL2Norm: 0,
        acceptedWorkers: [],
        rejectedByzantineWorkers: cls.rejectedByzantineWorkers,
        roundAborted: true,
      };
    }
    writeCoordinateMedian(entries, cls.honestIdx, d, aggregate);
    const aggNorm = l2Norm(aggregate);
    if (!Number.isFinite(aggNorm) || aggNorm <= 0) {
      secureZero(aggregate);
      return {
        aggregate,
        aggregateL2Norm: 0,
        acceptedWorkers: [],
        rejectedByzantineWorkers: [],
        roundAborted: true,
      };
    }
    return {
      aggregate,
      aggregateL2Norm: aggNorm,
      acceptedWorkers: cls.acceptedWorkers,
      rejectedByzantineWorkers: cls.rejectedByzantineWorkers,
      roundAborted: false,
    };
  } finally {
    secureZero(dist);
    secureZero(neighbors);
    secureZero(scores);
    secureZero(robust);
  }
}
