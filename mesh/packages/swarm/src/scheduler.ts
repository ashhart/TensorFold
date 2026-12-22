import type { SwarmStageState } from './placement.js';
import {
  ComputeWindowError,
  DEFAULT_DRAIN_LEAD_SECONDS,
  SchedulerError,
  expandRuleIntervals,
  validateAndParseRule,
  type ComputeWindowMode,
  type ComputeWindowRule,
  type ComputeWindowTimezone,
  type SchedulerErrorCode,
} from './scheduler-tz.js';

export {
  ComputeWindowError,
  DEFAULT_DRAIN_LEAD_SECONDS,
  SchedulerError,
  type ComputeWindowMode,
  type ComputeWindowRule,
  type ComputeWindowTimezone,
  type SchedulerErrorCode,
};

export const TRANSITION_HORIZON_MS = (7 * 86_400 + 7_200) * 1000;

export interface ComputeWindowEvaluation {
  readonly mode: ComputeWindowMode;
  readonly stageState: SwarmStageState;
  readonly secondsUntilTransition: number | null;
  readonly reason: string;
}

export interface EvaluateComputeWindowsOptions {
  readonly defaultMode?: ComputeWindowMode;
}

const CAPACITY_RANK: Record<ComputeWindowMode, number> = {
  paused: 0,
  eco: 1,
  full: 2,
};

interface RawScheduleState {
  readonly mode: ComputeWindowMode;
  readonly matched: boolean;
  readonly drainLeadSeconds: number | null;
}

export function evaluateComputeWindows(
  windows: readonly ComputeWindowRule[],
  nowDate: Date = new Date(),
  options: EvaluateComputeWindowsOptions = {},
): ComputeWindowEvaluation {
  if (!Array.isArray(windows)) throw new SchedulerError('InvalidRule', 'windows must be an array');
  if (!(nowDate instanceof Date) || !Number.isFinite(nowDate.getTime())) {
    throw new SchedulerError('InvalidDate', 'nowDate must be a valid Date');
  }
  const defaultMode: ComputeWindowMode = options.defaultMode ?? 'paused';
  if (defaultMode !== 'full' && defaultMode !== 'eco' && defaultMode !== 'paused') {
    throw new SchedulerError('InvalidMode', `Invalid defaultMode: ${String(defaultMode)}`);
  }

  const parsed = windows.map(validateAndParseRule);
  const expanded = parsed.map((rule) => expandRuleIntervals(rule, nowDate));
  const nowMs = nowDate.getTime();

  const rawStateAt = (instantMs: number): RawScheduleState => {
    let winMode: ComputeWindowMode | null = null;
    let winLead: number | null = null;
    for (let i = 0; i < parsed.length; i++) {
      const active = expanded[i]!.some((iv) => instantMs >= iv.startMs && instantMs < iv.endMs);
      if (!active) continue;
      const rule = parsed[i]!;
      if (winMode === null || CAPACITY_RANK[rule.mode] < CAPACITY_RANK[winMode]) {
        winMode = rule.mode;
        winLead = rule.drainLeadSeconds;
      } else if (rule.mode === winMode) {
        winLead = winLead === null ? rule.drainLeadSeconds : Math.max(winLead, rule.drainLeadSeconds);
      }
    }
    return winMode !== null
      ? { mode: winMode, matched: true, drainLeadSeconds: winLead }
      : { mode: defaultMode, matched: false, drainLeadSeconds: null };
  };

  const current = rawStateAt(nowMs);
  const horizonEndMs = nowMs + TRANSITION_HORIZON_MS;
  const boundarySet = new Set<number>();
  for (const list of expanded) {
    for (const iv of list) {
      if (iv.startMs > nowMs && iv.startMs <= horizonEndMs) boundarySet.add(iv.startMs);
      if (iv.endMs > nowMs && iv.endMs <= horizonEndMs) boundarySet.add(iv.endMs);
    }
  }
  const boundaries = Array.from(boundarySet).sort((a, b) => a - b);

  let nextChangeMs: number | null = null;
  for (const b of boundaries) {
    if (rawStateAt(b).mode !== current.mode) {
      nextChangeMs = b;
      break;
    }
  }

  if (current.mode === 'paused') {
    return {
      mode: 'paused',
      stageState: 'paused',
      secondsUntilTransition: nextChangeMs === null ? null : (nextChangeMs - nowMs) / 1000,
      reason: current.matched ? 'paused_by_window' : 'outside_compute_windows',
    };
  }

  if (nextChangeMs === null) {
    return {
      mode: current.mode,
      stageState: 'active',
      secondsUntilTransition: null,
      reason: current.matched ? `active_window_${current.mode}` : `default_${current.mode}`,
    };
  }

  const maxScheduleLead = parsed.reduce((max, r) => Math.max(max, r.drainLeadSeconds), 0);
  const drainScanLimit = nextChangeMs + maxScheduleLead * 1000;
  let drainingTarget: ComputeWindowMode | null = null;
  let earliestDrainStartMs: number | null = null;
  let previousState = current;

  for (const b of boundaries) {
    if (b > drainScanLimit) break;
    const candidate = rawStateAt(b);
    if (candidate.mode !== previousState.mode) {
      if (CAPACITY_RANK[candidate.mode] < CAPACITY_RANK[current.mode]) {
        const effectiveLead = Math.max(
          current.drainLeadSeconds ?? 0,
          previousState.drainLeadSeconds ?? 0,
          candidate.drainLeadSeconds ?? 0,
        );
        if (effectiveLead > 0) {
          const secs = (b - nowMs) / 1000;
          if (secs <= effectiveLead) {
            drainingTarget ??= candidate.mode;
          } else {
            const drainStartMs = b - effectiveLead * 1000;
            earliestDrainStartMs =
              earliestDrainStartMs === null ? drainStartMs : Math.min(earliestDrainStartMs, drainStartMs);
          }
        }
      }
      if (candidate.mode === 'paused') {
        previousState = candidate;
        break;
      }
    }
    previousState = candidate;
  }

  if (drainingTarget !== null) {
    return {
      mode: current.mode,
      stageState: 'draining',
      secondsUntilTransition: (nextChangeMs - nowMs) / 1000,
      reason: `stage_draining_before_${drainingTarget}`,
    };
  }

  const nextTransitionMs =
    earliestDrainStartMs !== null && earliestDrainStartMs < nextChangeMs
      ? earliestDrainStartMs
      : nextChangeMs;
  return {
    mode: current.mode,
    stageState: 'active',
    secondsUntilTransition: (nextTransitionMs - nowMs) / 1000,
    reason: current.matched ? `active_window_${current.mode}` : `default_${current.mode}`,
  };
}

export class ComputeWindowScheduler {
  readonly windows: readonly ComputeWindowRule[];
  readonly defaultMode: ComputeWindowMode;

  constructor(windows: readonly ComputeWindowRule[], options: EvaluateComputeWindowsOptions = {}) {
    if (!Array.isArray(windows)) throw new SchedulerError('InvalidRule', 'windows must be an array');
    const defaultMode: ComputeWindowMode = options.defaultMode ?? 'paused';
    if (defaultMode !== 'full' && defaultMode !== 'eco' && defaultMode !== 'paused') {
      throw new SchedulerError('InvalidMode', `Invalid defaultMode: ${String(defaultMode)}`);
    }
    windows.forEach(validateAndParseRule);
    this.windows = windows.map((w) => ({ ...w, days: [...w.days] }));
    this.defaultMode = defaultMode;
  }

  evaluate(nowDate: Date = new Date()): ComputeWindowEvaluation {
    return evaluateComputeWindows(this.windows, nowDate, { defaultMode: this.defaultMode });
  }

  currentStageState(nowDate: Date = new Date()): SwarmStageState {
    return this.evaluate(nowDate).stageState;
  }
}
