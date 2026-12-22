import { timingSafeEqual } from 'node:crypto';
import { isLowerHex, type LookupFn } from '@tensorfold/core';
import { FORGE_DEFAULT_SEGMENT_BYTES, ForgeError, secureZero } from './types.js';
import { computeMerkleRoot } from './merkle.js';
import { fetchOriginSegmentRange, raceWithAbort, verifySegmentBytes } from './segment-http.js';

export {
  buildMerkleTree,
  computeMerkleRoot,
  hashSegmentBytes,
  verifyMerkleProof,
  type MerkleProof,
  type MerkleProofStep,
  type MerkleTree,
} from './merkle.js';

const DEFAULT_FETCH_TIMEOUT_MS = 15_000;
const DEFAULT_MAX_CACHE_BYTES = 256 * 1024 * 1024;

export type PeerSegmentFetcher = (
  segmentIndex: number,
  expectedLeafHash: string,
  expectedByteLength: number,
  signal?: AbortSignal,
) => Promise<Uint8Array | null | undefined>;

export interface FetchByteRangeSpec {
  readonly totalBytes: number;
  readonly offset: number;
  readonly length: number;
  readonly expectedLeafHashes: readonly string[];
  readonly expectedMerkleRoot?: string;
  readonly peerFetchers: readonly PeerSegmentFetcher[];
  readonly originUrl?: string;
  readonly timeoutMs?: number;
  readonly signal?: AbortSignal;
}

export interface MerkleSegmentStoreOptions {
  readonly segmentBytes?: number;
  readonly maxCacheBytes?: number;
  readonly zeroizeOnEvict?: boolean;
  readonly allowPrivateAddresses?: boolean;
  readonly lookup?: LookupFn;
  readonly timeoutMs?: number;
  readonly fetchImpl?: typeof globalThis.fetch;
}

export class MerkleSegmentStore {
  readonly segmentBytes: number;
  readonly maxCacheBytes: number;
  private readonly zeroizeOnEvict: boolean;
  private readonly allowPrivateAddresses: boolean;
  private readonly lookup?: LookupFn;
  private readonly defaultTimeoutMs: number;
  private readonly fetchImpl?: typeof globalThis.fetch;
  private readonly cache = new Map<string, Uint8Array>();
  private currentCacheBytes = 0;

  constructor(options: MerkleSegmentStoreOptions = {}) {
    const seg = options.segmentBytes ?? FORGE_DEFAULT_SEGMENT_BYTES;
    const cap = options.maxCacheBytes ?? DEFAULT_MAX_CACHE_BYTES;
    const timeout = options.timeoutMs ?? DEFAULT_FETCH_TIMEOUT_MS;
    if (!Number.isSafeInteger(seg) || seg < 1) throw new ForgeError('InvalidRange', 'segmentBytes must be >= 1');
    if (!Number.isSafeInteger(cap) || cap < 0) throw new ForgeError('InvalidRange', 'maxCacheBytes must be >= 0');
    if (!Number.isFinite(timeout) || timeout <= 0) throw new ForgeError('Timeout', 'timeoutMs must be finite > 0');
    this.segmentBytes = seg;
    this.maxCacheBytes = cap;
    this.zeroizeOnEvict = options.zeroizeOnEvict ?? true;
    this.allowPrivateAddresses = options.allowPrivateAddresses ?? false;
    this.lookup = options.lookup;
    this.defaultTimeoutMs = timeout;
    this.fetchImpl = options.fetchImpl;
  }

  get cacheBytes(): number { return this.currentCacheBytes; }
  get cachedSegmentCount(): number { return this.cache.size; }
  has(leafHash: string): boolean { return this.cache.has(leafHash); }

  clear(): void {
    if (this.zeroizeOnEvict) for (const buf of this.cache.values()) secureZero(buf);
    this.cache.clear();
    this.currentCacheBytes = 0;
  }

  private getCached(leafHash: string, expectedLen: number): Uint8Array | undefined {
    const hit = this.cache.get(leafHash);
    if (!hit || hit.byteLength !== expectedLen) return undefined;
    this.cache.delete(leafHash);
    this.cache.set(leafHash, hit);
    return hit;
  }

  private putCached(leafHash: string, verifiedCopy: Uint8Array): void {
    if (this.maxCacheBytes === 0 || verifiedCopy.byteLength > this.maxCacheBytes) return;
    const existing = this.cache.get(leafHash);
    if (existing) {
      this.cache.delete(leafHash);
      this.currentCacheBytes -= existing.byteLength;
      if (this.zeroizeOnEvict) secureZero(existing);
    }
    while (this.currentCacheBytes + verifiedCopy.byteLength > this.maxCacheBytes && this.cache.size > 0) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey === undefined) break;
      const evicted = this.cache.get(oldestKey)!;
      this.cache.delete(oldestKey);
      this.currentCacheBytes -= evicted.byteLength;
      if (this.zeroizeOnEvict) secureZero(evicted);
    }
    this.cache.set(leafHash, verifiedCopy);
    this.currentCacheBytes += verifiedCopy.byteLength;
  }

  async fetchByteRange(spec: FetchByteRangeSpec): Promise<Uint8Array> {
    const { totalBytes, offset, length, expectedLeafHashes, peerFetchers, originUrl } = spec;
    if (!Number.isSafeInteger(totalBytes) || totalBytes < 1) throw new ForgeError('InvalidRange', 'Invalid totalBytes');
    if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(length) || length < 1 || offset + length > totalBytes) {
      throw new ForgeError('InvalidRange', 'Requested byte range out of bounds');
    }
    const expectedSegments = Math.ceil(totalBytes / this.segmentBytes);
    if (!Array.isArray(expectedLeafHashes) || expectedLeafHashes.length !== expectedSegments) {
      throw new ForgeError('InvalidMerkleTree', `expectedLeafHashes length must equal ${expectedSegments}`);
    }
    for (const h of expectedLeafHashes) {
      if (!isLowerHex(h, 64)) throw new ForgeError('InvalidMerkleTree', 'Invalid leaf hash');
    }
    if (spec.expectedMerkleRoot !== undefined) {
      if (!isLowerHex(spec.expectedMerkleRoot, 64)) throw new ForgeError('InvalidMerkleTree', 'Invalid merkle root');
      const root = computeMerkleRoot(expectedLeafHashes);
      if (!timingSafeEqual(Buffer.from(root, 'hex'), Buffer.from(spec.expectedMerkleRoot, 'hex'))) {
        throw new ForgeError('SegmentVerificationFailed', 'expectedLeafHashes do not match expectedMerkleRoot');
      }
    }
    const timeoutMs = spec.timeoutMs ?? this.defaultTimeoutMs;
    if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) throw new ForgeError('Timeout', 'Invalid timeoutMs');
    if (spec.signal?.aborted) throw new ForgeError('Timeout', 'Segment fetch aborted');

    const controller = new AbortController();
    const onExternalAbort = (): void => controller.abort();
    if (spec.signal) {
      spec.signal.addEventListener('abort', onExternalAbort, { once: true });
    }
    const deadlineAt = Date.now() + timeoutMs;
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    const firstSeg = Math.floor(offset / this.segmentBytes);
    const lastSeg = Math.floor((offset + length - 1) / this.segmentBytes);
    const result = new Uint8Array(length);
    let outPos = 0;

    try {
      for (let segIdx = firstSeg; segIdx <= lastSeg; segIdx++) {
        if (controller.signal.aborted) {
          throw new ForgeError('Timeout', 'Segment fetch aborted or timed out');
        }
        const segStart = segIdx * this.segmentBytes;
        const segEndExcl = Math.min(totalBytes, segStart + this.segmentBytes);
        const expectedSegLen = segEndExcl - segStart;
        const leafHash = expectedLeafHashes[segIdx]!;

        let segmentBuf = this.getCached(leafHash, expectedSegLen);
        let transientOwned = false;
        if (!segmentBuf) {
          for (const fetcher of peerFetchers) {
            if (controller.signal.aborted) {
              throw new ForgeError('Timeout', 'Segment fetch aborted or timed out');
            }
            try {
              const candidate = await raceWithAbort(
                Promise.resolve(fetcher(segIdx, leafHash, expectedSegLen, controller.signal)),
                controller.signal,
              );
              if (candidate && verifySegmentBytes(candidate, leafHash, expectedSegLen)) {
                const owned = candidate.slice();
                if (this.maxCacheBytes >= expectedSegLen) this.putCached(leafHash, owned);
                else transientOwned = true;
                segmentBuf = owned;
                break;
              }
            } catch (err) {
              if (controller.signal.aborted || (err instanceof ForgeError && err.code === 'Timeout')) {
                throw new ForgeError('Timeout', 'Segment fetch aborted or timed out');
              }
              /* fall through to next peer or origin */
            }
          }
        }
        if (!segmentBuf && originUrl !== undefined) {
          const remainingMs = deadlineAt - Date.now();
          if (controller.signal.aborted || remainingMs <= 0) {
            throw new ForgeError('Timeout', 'Segment fetch timed out before origin fallback');
          }
          const fetched = await fetchOriginSegmentRange({
            originUrl,
            start: segStart,
            endInclusive: segEndExcl - 1,
            totalBytes,
            expectedHashHex: leafHash,
            timeoutMs: remainingMs,
            allowPrivateAddresses: this.allowPrivateAddresses,
            lookup: this.lookup,
            fetchImpl: this.fetchImpl,
            signal: controller.signal,
          });
          if (this.maxCacheBytes >= expectedSegLen) this.putCached(leafHash, fetched);
          else transientOwned = true;
          segmentBuf = fetched;
        }
        if (!segmentBuf) {
          throw new ForgeError('SegmentFetchFailed', `Unable to obtain verified segment ${segIdx}`);
        }
        try {
          const sliceStart = Math.max(offset, segStart) - segStart;
          const sliceEnd = Math.min(offset + length, segEndExcl) - segStart;
          result.set(segmentBuf.subarray(sliceStart, sliceEnd), outPos);
          outPos += sliceEnd - sliceStart;
        } finally {
          if (transientOwned && this.zeroizeOnEvict) secureZero(segmentBuf);
        }
      }
      return result;
    } catch (err) {
      secureZero(result);
      throw err;
    } finally {
      clearTimeout(timer);
      if (spec.signal) spec.signal.removeEventListener('abort', onExternalAbort);
    }
  }
}
