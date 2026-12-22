import { lstatSync } from 'node:fs';
import { evaluateComputeWindows, type ComputeWindowMode, type ComputeWindowRule } from '@tensorfold/swarm';
import { ForgeError } from './types.js';

export const STAGE_ACTIVE = 'STAGE_ACTIVE' as const;
export const STAGE_DRAINING = 'STAGE_DRAINING' as const;
export const STAGE_PAUSED = 'STAGE_PAUSED' as const;

export type ForgeStageState = typeof STAGE_ACTIVE | typeof STAGE_DRAINING | typeof STAGE_PAUSED;
export type ForgePreemptionMode = 'full' | 'eco' | 'resting' | 'paused';
export type ThermalState = 'nominal' | 'fair' | 'serious' | 'critical';
export type ForgePreemptionReason =
  | 'pause_file' | 'inference_active' | 'thermal_pressure' | 'low_battery'
  | 'process_conflict' | 'memory_headroom' | 'gpu_busy' | 'duty_cycle_cap' | 'probe_error' | string;

export const DEFAULT_BLOCKED_PROCESSES: readonly string[] = [
  'blender', 'final cut pro', 'davinci resolve', 'resolve', 'adobe premiere pro',
  'premiere pro', 'after effects', 'cinema 4d', 'maya', 'houdini', 'unreal editor',
  'unity', 'obs', 'obs studio', 'logic pro', 'ableton live', 'xcode',
  'ollama', 'lm studio', 'lmstudio', 'llama-server', 'mlx_lm', 'vllm',
  'comfyui', 'stable-diffusion', 'diffusionbee', 'steam',
] as const;

export interface ForgeLocalSignals {
  readonly activeInferenceCount: number;
  readonly totalMemMib: number;
  readonly activeMemMib: number;
  readonly jobBudgetMib: number;
  readonly gpuUtilPct: number;
  readonly thermalState: ThermalState;
  readonly onBattery: boolean;
  readonly batteryPct: number;
  readonly activeSecondsInHour: number;
}

export interface ForgePreemptionGateOptions {
  readonly windows?: readonly ComputeWindowRule[];
  readonly defaultWindowMode?: ComputeWindowMode;
  readonly headroomMib?: number;
  readonly ecoMemFraction?: number;
  readonly maxIdleGpuPct?: number;
  readonly minBatteryPct?: number;
  readonly maxActiveSecondsPerHour?: number;
  readonly pauseFilePath?: string;
  readonly blockedProcesses?: readonly string[];
  readonly extraBlockedProcesses?: readonly string[];
  readonly onError?: 'pause';
  readonly listRunningProcesses?: () => readonly string[];
  readonly readSignals?: () => Partial<ForgeLocalSignals>;
  readonly checkPauseFile?: (filePath: string) => boolean;
  readonly initialSignals?: Partial<ForgeLocalSignals>;
}

export interface PreemptionDecision {
  readonly stageState: ForgeStageState;
  readonly mode: ForgePreemptionMode;
  readonly allowClaim: boolean;
  readonly shouldAbortActive: boolean;
  readonly reason: ForgePreemptionReason;
  readonly effectiveMemBudgetMib: number;
  readonly secondsUntilTransition: number | null;
}

const DEFAULT_SIGNALS: ForgeLocalSignals = {
  activeInferenceCount: 0, totalMemMib: 65_536, activeMemMib: 0, jobBudgetMib: 0,
  gpuUtilPct: 0, thermalState: 'nominal', onBattery: false, batteryPct: 100, activeSecondsInHour: 0,
};

function normalizeProcessName(raw: string): string {
  return raw.trim().replace(/^.*[/\\]/, '').toLowerCase().replace(/\.(?:exe|app)$/i, '');
}

function assertFiniteNum(val: number, min: number, max: number, field: string): number {
  if (typeof val !== 'number' || !Number.isFinite(val) || val < min || val > max) {
    throw new ForgeError('InvalidPreemptionConfig', `${field} must be finite in [${min}, ${max}]`);
  }
  return val;
}

function isThermalState(state: unknown): state is ThermalState {
  return state === 'nominal' || state === 'fair' || state === 'serious' || state === 'critical';
}

function defaultCheckPauseFile(filePath: string): boolean {
  try {
    lstatSync(filePath);
    return true;
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') return false;
    throw err;
  }
}

function isPlainSignalPatch(value: unknown): value is Partial<ForgeLocalSignals> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function mergeSignals(base: ForgeLocalSignals, patch?: Partial<ForgeLocalSignals>): ForgeLocalSignals {
  if (!patch) return base;
  const next: Record<string, unknown> = { ...base };
  for (const k of Object.keys(base) as (keyof ForgeLocalSignals)[]) {
    if (patch[k] !== undefined) next[k] = patch[k];
  }
  return next as unknown as ForgeLocalSignals;
}

export class ForgePreemptionGate {
  private readonly windows: readonly ComputeWindowRule[];
  private readonly defaultWindowMode: ComputeWindowMode;
  private readonly headroomMib: number;
  private readonly ecoMemFraction: number;
  private readonly maxIdleGpuPct: number;
  private readonly minBatteryPct: number;
  private readonly maxActiveSecondsPerHour: number;
  private readonly pauseFilePath?: string;
  private readonly blockedProcesses: ReadonlySet<string>;
  private readonly listRunningProcesses?: () => readonly string[];
  private readonly readSignals?: () => Partial<ForgeLocalSignals>;
  private readonly checkPauseFile: (filePath: string) => boolean;
  private signals: ForgeLocalSignals;
  private lastDecision: PreemptionDecision | null = null;

  constructor(options: ForgePreemptionGateOptions = {}) {
    if (options.onError !== undefined && options.onError !== 'pause') {
      throw new ForgeError('InvalidPreemptionConfig', 'onError must fail closed with "pause"');
    }
    this.windows = options.windows ?? [];
    this.defaultWindowMode = options.defaultWindowMode ?? 'full';
    this.headroomMib = assertFiniteNum(options.headroomMib ?? 4096, 0, 16_777_216, 'headroomMib');
    this.ecoMemFraction = assertFiniteNum(options.ecoMemFraction ?? 0.5, 0.05, 1, 'ecoMemFraction');
    this.maxIdleGpuPct = assertFiniteNum(options.maxIdleGpuPct ?? 25, 0, 100, 'maxIdleGpuPct');
    this.minBatteryPct = assertFiniteNum(options.minBatteryPct ?? 50, 0, 100, 'minBatteryPct');
    this.maxActiveSecondsPerHour = assertFiniteNum(options.maxActiveSecondsPerHour ?? 2700, 1, 3600, 'maxActiveSecondsPerHour');
    try {
      evaluateComputeWindows(this.windows, new Date(0), { defaultMode: this.defaultWindowMode });
    } catch {
      throw new ForgeError('InvalidPreemptionConfig', 'Invalid compute window configuration');
    }
    if (options.pauseFilePath !== undefined && (typeof options.pauseFilePath !== 'string' || options.pauseFilePath.length === 0 || options.pauseFilePath.includes('\0'))) {
      throw new ForgeError('InvalidPreemptionConfig', 'pauseFilePath must be a non-empty string without null bytes');
    }
    this.pauseFilePath = options.pauseFilePath;
    const combined = [...(options.blockedProcesses ?? DEFAULT_BLOCKED_PROCESSES), ...(options.extraBlockedProcesses ?? [])];
    this.blockedProcesses = new Set(combined.map(normalizeProcessName).filter((n) => n.length > 0));
    this.listRunningProcesses = options.listRunningProcesses;
    this.readSignals = options.readSignals;
    this.checkPauseFile = options.checkPauseFile ?? defaultCheckPauseFile;
    this.signals = mergeSignals(DEFAULT_SIGNALS, options.initialSignals);
  }

  updateSignals(partial: Partial<ForgeLocalSignals>): void {
    this.signals = mergeSignals(this.signals, partial);
  }

  getLastDecision(): PreemptionDecision | null {
    return this.lastDecision;
  }

  shouldYield(nowDate: Date = new Date()): boolean {
    return this.evaluate(nowDate).shouldAbortActive;
  }

  private paused(
    reason: ForgePreemptionReason,
    mode: 'paused' | 'resting' = 'paused',
    secondsUntilTransition: number | null = null,
  ): PreemptionDecision {
    const decision: PreemptionDecision = {
      stageState: STAGE_PAUSED, mode, allowClaim: false, shouldAbortActive: true,
      reason, effectiveMemBudgetMib: 0, secondsUntilTransition,
    };
    this.lastDecision = decision;
    return decision;
  }

  evaluate(nowDate: Date = new Date(), overrideSignals?: Partial<ForgeLocalSignals>): PreemptionDecision {
    try {
      if (this.pauseFilePath !== undefined && this.checkPauseFile(this.pauseFilePath)) {
        return this.paused('pause_file');
      }
      let polled: Partial<ForgeLocalSignals> | undefined;
      if (this.readSignals) {
        const rawPolled: unknown = this.readSignals();
        if (!isPlainSignalPatch(rawPolled)) return this.paused('probe_error');
        polled = rawPolled;
      }
      if (overrideSignals !== undefined && !isPlainSignalPatch(overrideSignals)) {
        return this.paused('probe_error');
      }
      const sig = mergeSignals(mergeSignals(this.signals, polled), overrideSignals);
      if (
        !Number.isFinite(sig.activeInferenceCount) || sig.activeInferenceCount < 0 ||
        !Number.isFinite(sig.totalMemMib) || sig.totalMemMib <= 0 ||
        !Number.isFinite(sig.activeMemMib) || sig.activeMemMib < 0 ||
        !Number.isFinite(sig.jobBudgetMib) || sig.jobBudgetMib < 0 ||
        !Number.isFinite(sig.gpuUtilPct) || sig.gpuUtilPct < 0 || sig.gpuUtilPct > 100 ||
        typeof sig.onBattery !== 'boolean' || !isThermalState(sig.thermalState) ||
        !Number.isFinite(sig.batteryPct) || sig.batteryPct < 0 || sig.batteryPct > 100 ||
        !Number.isFinite(sig.activeSecondsInHour) || sig.activeSecondsInHour < 0
      ) {
        return this.paused('probe_error');
      }
      if (sig.activeInferenceCount > 0) return this.paused('inference_active');
      if (sig.thermalState === 'serious' || sig.thermalState === 'critical') return this.paused('thermal_pressure');
      if (sig.onBattery && sig.batteryPct < this.minBatteryPct) return this.paused('low_battery');
      if (this.listRunningProcesses) {
        const procs = this.listRunningProcesses();
        if (!Array.isArray(procs)) return this.paused('probe_error');
        for (const p of procs) {
          if (typeof p !== 'string') return this.paused('probe_error');
          if (this.blockedProcesses.has(normalizeProcessName(p))) return this.paused('process_conflict');
        }
      }
      if (sig.activeMemMib + sig.jobBudgetMib + this.headroomMib > sig.totalMemMib) {
        return this.paused('memory_headroom');
      }
      if (sig.gpuUtilPct >= this.maxIdleGpuPct) return this.paused('gpu_busy');
      if (sig.activeSecondsInHour >= this.maxActiveSecondsPerHour) return this.paused('duty_cycle_cap', 'resting');

      const win = evaluateComputeWindows(this.windows, nowDate, { defaultMode: this.defaultWindowMode });
      if (
        !win ||
        (win.stageState !== 'active' && win.stageState !== 'draining' && win.stageState !== 'paused') ||
        (win.mode !== 'full' && win.mode !== 'eco' && win.mode !== 'paused')
      ) {
        return this.paused('probe_error');
      }
      if (win.stageState === 'paused') return this.paused(win.reason, 'paused', win.secondsUntilTransition);

      const availableMib = Math.floor(sig.totalMemMib - sig.activeMemMib - this.headroomMib);
      if (availableMib <= 0) {
        return this.paused('memory_headroom');
      }
      const effectiveMemBudgetMib = win.mode === 'eco' ? Math.floor(availableMib * this.ecoMemFraction) : availableMib;
      if (effectiveMemBudgetMib <= 0 || sig.jobBudgetMib > effectiveMemBudgetMib) {
        return this.paused('memory_headroom');
      }
      const stageState: ForgeStageState = win.stageState === 'draining' ? STAGE_DRAINING : STAGE_ACTIVE;
      const decision: PreemptionDecision = {
        stageState, mode: win.mode, allowClaim: stageState === STAGE_ACTIVE, shouldAbortActive: false,
        reason: win.reason, effectiveMemBudgetMib, secondsUntilTransition: win.secondsUntilTransition,
      };
      this.lastDecision = decision;
      return decision;
    } catch {
      return this.paused('probe_error');
    }
  }
}
