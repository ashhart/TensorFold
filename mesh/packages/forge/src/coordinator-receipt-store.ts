import type {
  ForgeLeaseReceiptRecord,
  ForgeReceiptStore,
  ForgeReceiptStoreCapacity,
} from './coordinator-types.js';
import { ForgeError } from './types.js';

export interface InMemoryForgeReceiptStoreOptions {
  readonly maxNonAttestedReceipts?: number;
  readonly maxProtectedAttestedReceipts?: number;
  readonly maxPendingReceipts?: number;
  readonly overflowStore?: ForgeReceiptStore;
}

export const DEFAULT_MAX_NON_ATTESTED_RECEIPTS = 16_384;
export const DEFAULT_MAX_PROTECTED_ATTESTED_RECEIPTS = 262_144;
export const DEFAULT_MAX_PENDING_RECEIPTS = 262_144;

export function isValidAttestationObject(raw: unknown): raw is Record<string, unknown> {
  return raw !== null && typeof raw === 'object' && !Array.isArray(raw);
}

export function cloneAttestation(raw: unknown): unknown {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return raw;
  const src = raw as Record<string, unknown>;
  const cloned: Record<string, unknown> = { ...src };
  if (Array.isArray(src.evmSignatures)) {
    cloned.evmSignatures = [...src.evmSignatures];
  }
  if (Array.isArray(src.evmSigners)) {
    cloned.evmSigners = [...src.evmSigners];
  }
  if (Array.isArray(src.verifierAttestations)) {
    cloned.verifierAttestations = src.verifierAttestations.map((entry) =>
      entry && typeof entry === 'object' && !Array.isArray(entry)
        ? { ...(entry as Record<string, unknown>) }
        : entry,
    );
  }
  return cloned;
}

export function extractAttestationExpiryUnix(attestation: unknown): number | undefined {
  if (!attestation || typeof attestation !== 'object' || Array.isArray(attestation)) return undefined;
  const expiry = (attestation as Record<string, unknown>).expiry;
  return typeof expiry === 'number' && Number.isSafeInteger(expiry) && expiry >= 1 ? expiry : undefined;
}

export function cloneLeaseReceipt(rec: ForgeLeaseReceiptRecord): ForgeLeaseReceiptRecord {
  const attestation = cloneAttestation(rec.attestation);
  return {
    leaseId: rec.leaseId,
    jobHash: rec.jobHash,
    slotIndex: rec.slotIndex,
    roundIndex: rec.roundIndex,
    workerAnonId: rec.workerAnonId,
    status: rec.status,
    payoutReady: rec.payoutReady,
    ...(attestation !== undefined ? { attestation } : {}),
    ...(rec.reason !== undefined ? { reason: rec.reason } : {}),
    ...(rec.expiresAtUnix !== undefined ? { expiresAtUnix: rec.expiresAtUnix } : {}),
  };
}

export class InMemoryForgeReceiptStore implements ForgeReceiptStore {
  private readonly maxNonAttested: number;
  private readonly maxProtected: number;
  private readonly maxPending: number;
  private readonly overflowStore?: ForgeReceiptStore;
  private readonly attestedReceipts = new Map<string, ForgeLeaseReceiptRecord>();
  private readonly pendingReceipts = new Map<string, ForgeLeaseReceiptRecord>();
  private readonly ephemeralReceipts = new Map<string, ForgeLeaseReceiptRecord>();

  constructor(options: InMemoryForgeReceiptStoreOptions = {}) {
    const maxNonAttested = options.maxNonAttestedReceipts ?? DEFAULT_MAX_NON_ATTESTED_RECEIPTS;
    const maxProtected = options.maxProtectedAttestedReceipts ?? DEFAULT_MAX_PROTECTED_ATTESTED_RECEIPTS;
    const maxPending = options.maxPendingReceipts ?? DEFAULT_MAX_PENDING_RECEIPTS;
    if (!Number.isSafeInteger(maxNonAttested) || maxNonAttested < 1) {
      throw new ForgeError('InvalidInput', 'maxNonAttestedReceipts must be a positive safe integer');
    }
    if (!Number.isSafeInteger(maxProtected) || maxProtected < 1) {
      throw new ForgeError('InvalidInput', 'maxProtectedAttestedReceipts must be a positive safe integer');
    }
    if (!Number.isSafeInteger(maxPending) || maxPending < 1) {
      throw new ForgeError('InvalidInput', 'maxPendingReceipts must be a positive safe integer');
    }
    this.maxNonAttested = maxNonAttested;
    this.maxProtected = maxProtected;
    this.maxPending = maxPending;
    this.overflowStore = options.overflowStore;
  }

  get size(): number {
    return (
      this.attestedReceipts.size +
      this.pendingReceipts.size +
      this.ephemeralReceipts.size +
      (this.overflowStore?.size ?? 0)
    );
  }

  getProtectedCapacity(nowUnix: number = Math.floor(Date.now() / 1000)): ForgeReceiptStoreCapacity | undefined {
    this.sweepExpiredProtected(nowUnix);
    if (this.overflowStore !== undefined) {
      if (typeof this.overflowStore.getProtectedCapacity !== 'function') return undefined;
      const overflowCap = this.overflowStore.getProtectedCapacity(nowUnix);
      if (overflowCap === undefined) return undefined;
      const used = this.attestedReceipts.size + overflowCap.used;
      const max = this.maxProtected + overflowCap.max;
      return { used, max, available: Math.max(0, max - used) };
    }
    return {
      used: this.attestedReceipts.size,
      max: this.maxProtected,
      available: Math.max(0, this.maxProtected - this.attestedReceipts.size),
    };
  }

  get(leaseId: string): ForgeLeaseReceiptRecord | undefined {
    return (
      this.attestedReceipts.get(leaseId) ??
      this.pendingReceipts.get(leaseId) ??
      this.ephemeralReceipts.get(leaseId) ??
      this.overflowStore?.get(leaseId)
    );
  }

  set(leaseId: string, record: ForgeLeaseReceiptRecord, nowUnix?: number): void {
    const now = nowUnix ?? Math.floor(Date.now() / 1000);
    const isExpired = record.expiresAtUnix !== undefined && now > record.expiresAtUnix;

    if (record.status === 'attested' && !isExpired) {
      if (this.attestedReceipts.has(leaseId)) {
        this.overflowStore?.delete(leaseId);
        this.pendingReceipts.delete(leaseId);
        this.ephemeralReceipts.delete(leaseId);
        this.attestedReceipts.delete(leaseId);
        this.attestedReceipts.set(leaseId, record);
        return;
      }

      if (this.overflowStore !== undefined) {
        const prevOverflow = this.overflowStore.get(leaseId);
        this.overflowStore.delete(leaseId);
        if (this.attestedReceipts.size >= this.maxProtected) {
          this.sweepExpiredProtected(now);
        }
        if (this.attestedReceipts.size >= this.maxProtected) {
          const oldestEntry = this.attestedReceipts.entries().next().value;
          if (oldestEntry !== undefined) {
            const [oldestId, oldestRec] = oldestEntry;
            try {
              this.overflowStore.set(oldestId, oldestRec, now);
            } catch (err) {
              if (prevOverflow !== undefined) {
                try {
                  this.overflowStore.set(leaseId, prevOverflow, now);
                } catch {
                  // Best-effort restoration of prior overflow record after spill failure.
                }
              }
              throw err;
            }
            this.attestedReceipts.delete(oldestId);
          }
        }
      } else {
        if (this.attestedReceipts.size >= this.maxProtected) {
          this.sweepExpiredProtected(now);
        }
        if (this.attestedReceipts.size >= this.maxProtected) {
          throw new ForgeError(
            'CapacityExceeded',
            `Protected receipt store reached maxProtectedAttestedReceipts (${this.maxProtected}) with unexpired receipts`,
          );
        }
      }

      this.pendingReceipts.delete(leaseId);
      this.ephemeralReceipts.delete(leaseId);
      this.attestedReceipts.set(leaseId, record);
      return;
    }

    if (record.status === 'pending' && !isExpired) {
      this.overflowStore?.delete(leaseId);
      if (!this.pendingReceipts.has(leaseId) && this.pendingReceipts.size >= this.maxPending) {
        this.sweepExpiredPending(now);
      }
      if (!this.pendingReceipts.has(leaseId) && this.pendingReceipts.size >= this.maxPending) {
        const oldest = this.pendingReceipts.keys().next().value;
        if (oldest !== undefined) this.pendingReceipts.delete(oldest);
      }
      this.attestedReceipts.delete(leaseId);
      this.ephemeralReceipts.delete(leaseId);
      this.pendingReceipts.delete(leaseId);
      this.pendingReceipts.set(leaseId, record);
      return;
    }

    this.overflowStore?.delete(leaseId);
    if (!this.ephemeralReceipts.has(leaseId) && this.ephemeralReceipts.size >= this.maxNonAttested) {
      const oldest = this.ephemeralReceipts.keys().next().value;
      if (oldest !== undefined) this.ephemeralReceipts.delete(oldest);
    }
    this.attestedReceipts.delete(leaseId);
    this.pendingReceipts.delete(leaseId);
    this.ephemeralReceipts.delete(leaseId);
    this.ephemeralReceipts.set(leaseId, record);
  }

  delete(leaseId: string): boolean {
    const d = this.overflowStore?.delete(leaseId) ?? false;
    const a = this.attestedReceipts.delete(leaseId);
    const b = this.pendingReceipts.delete(leaseId);
    const c = this.ephemeralReceipts.delete(leaseId);
    return a || b || c || d;
  }

  *entries(): IterableIterator<[string, ForgeLeaseReceiptRecord]> {
    yield* this.attestedReceipts.entries();
    yield* this.pendingReceipts.entries();
    yield* this.ephemeralReceipts.entries();
    if (this.overflowStore?.entries) {
      yield* this.overflowStore.entries();
    }
  }

  clear(): void {
    this.attestedReceipts.clear();
    this.pendingReceipts.clear();
    this.ephemeralReceipts.clear();
  }

  sweepExpiredProtected(nowUnix: number = Math.floor(Date.now() / 1000)): number {
    let evicted = 0;
    for (const [id, rec] of this.attestedReceipts) {
      if (rec.expiresAtUnix !== undefined && nowUnix > rec.expiresAtUnix) {
        this.attestedReceipts.delete(id);
        evicted++;
      }
    }
    return evicted;
  }

  sweepExpiredPending(nowUnix: number = Math.floor(Date.now() / 1000)): number {
    let evicted = 0;
    for (const [id, rec] of this.pendingReceipts) {
      if (rec.expiresAtUnix !== undefined && nowUnix > rec.expiresAtUnix) {
        this.pendingReceipts.delete(id);
        evicted++;
      }
    }
    return evicted;
  }
}
