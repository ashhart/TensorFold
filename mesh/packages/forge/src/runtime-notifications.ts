import { sanitizeErrorMessage } from '@tensorfold/core';
import type { ForgeJobManifest } from './manifest.js';
import type { ForgeBackendKind } from './types.js';

export interface ForgeAttestedSlotMetadata {
  readonly leaseId: string;
  readonly jobHash: string;
  readonly slotIndex: number;
  readonly roundIndex: number;
  readonly workloadKind: ForgeJobManifest['workloadKind'];
  readonly workerAnonId: string;
  readonly backend: ForgeBackendKind;
  readonly artifactSha256Hex: string;
  readonly metrics: Readonly<Record<string, number>>;
  readonly verifiedAtMs: number;
  readonly payoutReady: boolean;
}

export type ForgeNotificationEvent =
  | {
      readonly kind: 'slot_attested';
      readonly jobHash: string;
      readonly leaseId: string;
      readonly slotIndex: number;
      readonly roundIndex: number;
      readonly workerAnonId: string;
    }
  | {
      readonly kind: 'round_completed';
      readonly jobHash: string;
      readonly roundIndex: number;
      readonly checkpointSha256: string;
    };

export interface ForgeNotificationRetryResult {
  readonly dispatched: number;
  readonly succeeded: number;
  readonly pending: number;
  readonly remaining: number;
}

export interface ForgeNotificationAsyncRetryResult {
  readonly dispatched: number;
  readonly succeeded: number;
  readonly failed: number;
  readonly remaining: number;
}

export interface PendingNotificationTask {
  readonly event: ForgeNotificationEvent;
  readonly run: () => unknown;
  readonly cleanup?: () => void;
  readonly onError?: (error: Error, event: ForgeNotificationEvent) => void | Promise<void>;
}

export interface PostCommitNotifyHandle {
  readonly notify: () => void;
  readonly discard: () => void;
}

interface NotificationDispatchResult {
  readonly status: 'succeeded' | 'failed' | 'pending';
  readonly promise?: Promise<boolean>;
}

function runCleanupQuietly(cleanup?: () => void): void {
  if (!cleanup) return;
  try {
    cleanup();
  } catch {
    // Cleanup errors must never propagate or trigger unhandled rejections.
  }
}

function reportNotificationError(task: PendingNotificationTask, err: unknown): void {
  if (!task.onError) return;
  const error = err instanceof Error ? err : new Error(sanitizeErrorMessage(err));
  try {
    const res = task.onError(error, task.event);
    const thenFn =
      res !== null && (typeof res === 'object' || typeof res === 'function')
        ? (res as PromiseLike<unknown>).then
        : undefined;
    if (typeof thenFn === 'function') {
      Promise.resolve(res).catch(() => {
        // Async notification error hooks must never trigger unhandled rejections.
      });
    }
  } catch {
    // Notification error hooks must never throw or abort commit/retry loops.
  }
}

export class ForgeNotificationDispatcher {
  private readonly maxFailedNotifications: number;
  private readonly failedNotifications: PendingNotificationTask[] = [];
  private readonly inFlightNotifications = new Set<PendingNotificationTask>();
  private readonly unfiredPostCommitCleanups = new Set<() => void>();
  private destroyed = false;

  constructor(maxFailedNotifications: number) {
    this.maxFailedNotifications = maxFailedNotifications;
  }

  getPendingCount(): number {
    return this.failedNotifications.length + this.inFlightNotifications.size;
  }

  private enqueueFailed(task: PendingNotificationTask): void {
    if (this.destroyed) {
      runCleanupQuietly(task.cleanup);
      return;
    }
    if (this.failedNotifications.length >= this.maxFailedNotifications) {
      const evicted = this.failedNotifications.shift();
      runCleanupQuietly(evicted?.cleanup);
    }
    this.failedNotifications.push(task);
  }

  private dispatch(task: PendingNotificationTask): NotificationDispatchResult {
    try {
      const res = task.run();
      const thenFn =
        res !== null && (typeof res === 'object' || typeof res === 'function')
          ? (res as PromiseLike<unknown>).then
          : undefined;
      if (typeof thenFn === 'function') {
        if (!this.destroyed) this.inFlightNotifications.add(task);
        const promise = Promise.resolve(res).then(
          () => {
            this.inFlightNotifications.delete(task);
            runCleanupQuietly(task.cleanup);
            return true;
          },
          (err: unknown) => {
            this.inFlightNotifications.delete(task);
            if (this.destroyed) {
              runCleanupQuietly(task.cleanup);
            } else {
              this.enqueueFailed(task);
            }
            reportNotificationError(task, err);
            return false;
          },
        );
        return { status: 'pending', promise };
      }
      runCleanupQuietly(task.cleanup);
      return { status: 'succeeded' };
    } catch (err) {
      if (this.destroyed) {
        runCleanupQuietly(task.cleanup);
      } else {
        this.enqueueFailed(task);
      }
      reportNotificationError(task, err);
      return { status: 'failed' };
    }
  }

  buildPostCommitHandle(tasks: readonly PendingNotificationTask[]): PostCommitNotifyHandle {
    let settled = false;
    const hasCleanup = tasks.some((t) => t.cleanup !== undefined);
    const cleanupAll = (): void => {
      for (const task of tasks) runCleanupQuietly(task.cleanup);
    };
    if (hasCleanup) {
      this.unfiredPostCommitCleanups.add(cleanupAll);
    }
    return {
      notify: () => {
        if (settled) return;
        settled = true;
        if (hasCleanup) this.unfiredPostCommitCleanups.delete(cleanupAll);
        if (this.destroyed) {
          cleanupAll();
          return;
        }
        for (let i = 0; i < tasks.length; i++) {
          if (this.destroyed) {
            for (let j = i; j < tasks.length; j++) {
              runCleanupQuietly(tasks[j]!.cleanup);
            }
            break;
          }
          this.dispatch(tasks[i]!);
        }
      },
      discard: () => {
        if (settled) return;
        settled = true;
        if (hasCleanup) this.unfiredPostCommitCleanups.delete(cleanupAll);
        cleanupAll();
      },
    };
  }

  retryFailed(): ForgeNotificationRetryResult {
    if (this.destroyed) return { dispatched: 0, succeeded: 0, pending: 0, remaining: 0 };
    const batch = this.failedNotifications.splice(0, this.failedNotifications.length);
    let dispatched = 0;
    let succeeded = 0;
    let pending = 0;
    for (let i = 0; i < batch.length; i++) {
      if (this.destroyed) {
        for (let j = i; j < batch.length; j++) {
          runCleanupQuietly(batch[j]!.cleanup);
        }
        break;
      }
      dispatched++;
      const res = this.dispatch(batch[i]!);
      if (res.status === 'succeeded') succeeded++;
      else if (res.status === 'pending') pending++;
    }
    return {
      dispatched,
      succeeded,
      pending,
      remaining: this.failedNotifications.length + this.inFlightNotifications.size,
    };
  }

  async retryFailedAsync(): Promise<ForgeNotificationAsyncRetryResult> {
    if (this.destroyed) return { dispatched: 0, succeeded: 0, failed: 0, remaining: 0 };
    const batch = this.failedNotifications.splice(0, this.failedNotifications.length);
    let dispatched = 0;
    let succeeded = 0;
    let failed = 0;
    const pendingPromises: Promise<boolean>[] = [];
    for (let i = 0; i < batch.length; i++) {
      if (this.destroyed) {
        for (let j = i; j < batch.length; j++) {
          runCleanupQuietly(batch[j]!.cleanup);
        }
        break;
      }
      dispatched++;
      const res = this.dispatch(batch[i]!);
      if (res.status === 'succeeded') succeeded++;
      else if (res.status === 'failed') failed++;
      else if (res.promise) pendingPromises.push(res.promise);
    }
    if (pendingPromises.length > 0) {
      const outcomes = await Promise.all(pendingPromises);
      for (const ok of outcomes) {
        if (ok) succeeded++;
        else failed++;
      }
    }
    return {
      dispatched,
      succeeded,
      failed,
      remaining: this.failedNotifications.length + this.inFlightNotifications.size,
    };
  }

  destroy(): void {
    this.destroyed = true;
    for (const task of this.failedNotifications.splice(0, this.failedNotifications.length)) {
      runCleanupQuietly(task.cleanup);
    }
    for (const task of this.inFlightNotifications) {
      runCleanupQuietly(task.cleanup);
    }
    this.inFlightNotifications.clear();
    for (const cleanup of this.unfiredPostCommitCleanups) {
      runCleanupQuietly(cleanup);
    }
    this.unfiredPostCommitCleanups.clear();
  }
}
