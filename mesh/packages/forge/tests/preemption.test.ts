import * as assert from 'node:assert/strict';
import { chmodSync, mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import type { ComputeWindowRule } from '@tensorfold/swarm';
import {
  ForgeError,
  ForgePreemptionGate,
  STAGE_ACTIVE,
  STAGE_DRAINING,
  STAGE_PAUSED,
} from '../src/index.js';

const NIGHT_WINDOW: ComputeWindowRule = {
  days: [0, 1, 2, 3, 4, 5, 6],
  start: '22:00',
  end: '06:00',
  mode: 'full',
  timezone: 'UTC',
  drainLeadSeconds: 120,
};

const ECO_DAY_WINDOW: ComputeWindowRule = {
  days: [0, 1, 2, 3, 4, 5, 6],
  start: '06:00',
  end: '22:00',
  mode: 'eco',
  timezone: 'UTC',
  drainLeadSeconds: 120,
};

describe('ForgePreemptionGate compute windows and real-time yield signals', () => {
  it('composes compute windows for STAGE_ACTIVE (full/eco), STAGE_DRAINING, and STAGE_PAUSED', () => {
    const gate = new ForgePreemptionGate({
      windows: [NIGHT_WINDOW],
      defaultWindowMode: 'paused',
      headroomMib: 4096,
      ecoMemFraction: 0.5,
      initialSignals: { totalMemMib: 65_536, activeMemMib: 16_384, jobBudgetMib: 8192 },
    });

    // 23:00 UTC -> active full window
    const active = gate.evaluate(new Date('2026-01-10T23:00:00Z'));
    assert.equal(active.stageState, STAGE_ACTIVE);
    assert.equal(active.mode, 'full');
    assert.equal(active.allowClaim, true);
    assert.equal(active.shouldAbortActive, false);
    assert.equal(active.effectiveMemBudgetMib, 65_536 - 16_384 - 4096);
    assert.equal(gate.shouldYield(new Date('2026-01-10T23:00:00Z')), false);

    // 05:59 UTC (60s before 06:00 paused transition, within 120s drain lead) -> STAGE_DRAINING
    const draining = gate.evaluate(new Date('2026-01-10T05:59:00Z'));
    assert.equal(draining.stageState, STAGE_DRAINING);
    assert.equal(draining.allowClaim, false);
    assert.equal(draining.shouldAbortActive, false);
    assert.equal(gate.shouldYield(new Date('2026-01-10T05:59:00Z')), false);

    // 12:00 UTC -> outside window -> paused
    const paused = gate.evaluate(new Date('2026-01-10T12:00:00Z'));
    assert.equal(paused.stageState, STAGE_PAUSED);
    assert.equal(paused.mode, 'paused');
    assert.equal(paused.allowClaim, false);
    assert.equal(paused.shouldAbortActive, true);
    assert.equal(paused.effectiveMemBudgetMib, 0);
    assert.equal(gate.shouldYield(new Date('2026-01-10T12:00:00Z')), true);

    // Eco window scales effectiveMemBudgetMib by ecoMemFraction
    const ecoGate = new ForgePreemptionGate({
      windows: [ECO_DAY_WINDOW],
      defaultWindowMode: 'paused',
      headroomMib: 4096,
      ecoMemFraction: 0.5,
      initialSignals: { totalMemMib: 65_536, activeMemMib: 16_384, jobBudgetMib: 8192 },
    });
    const eco = ecoGate.evaluate(new Date('2026-01-10T12:00:00Z'));
    assert.equal(eco.stageState, STAGE_ACTIVE);
    assert.equal(eco.mode, 'eco');
    assert.equal(eco.effectiveMemBudgetMib, Math.floor((65_536 - 16_384 - 4096) * 0.5));
  });

  it('pauses immediately on inference, memory headroom, process conflicts, GPU busy, thermal, battery, and duty-cycle cap', () => {
    const now = new Date('2026-01-10T23:00:00Z');
    let procs: string[] = ['node', 'zsh'];
    const gate = new ForgePreemptionGate({
      windows: [NIGHT_WINDOW],
      headroomMib: 4096,
      maxIdleGpuPct: 25,
      minBatteryPct: 50,
      maxActiveSecondsPerHour: 1800,
      extraBlockedProcesses: ['custom-renderer'],
      listRunningProcesses: () => procs,
      initialSignals: { totalMemMib: 32_768, activeMemMib: 8192, jobBudgetMib: 8192 },
    });

    assert.equal(gate.evaluate(now).stageState, STAGE_ACTIVE);

    const inf = gate.evaluate(now, { activeInferenceCount: 1 });
    assert.equal(inf.stageState, STAGE_PAUSED);
    assert.equal(inf.reason, 'inference_active');
    assert.equal(inf.shouldAbortActive, true);

    const mem = gate.evaluate(now, { activeMemMib: 21_000, jobBudgetMib: 8192 });
    assert.equal(mem.stageState, STAGE_PAUSED);
    assert.equal(mem.reason, 'memory_headroom');

    procs = ['/Applications/Blender.app'];
    const procHit = gate.evaluate(now);
    assert.equal(procHit.stageState, STAGE_PAUSED);
    assert.equal(procHit.reason, 'process_conflict');

    procs = ['custom-renderer.exe'];
    assert.equal(gate.evaluate(now).reason, 'process_conflict');
    procs = ['node'];

    const gpu = gate.evaluate(now, { gpuUtilPct: 25 });
    assert.equal(gpu.stageState, STAGE_PAUSED);
    assert.equal(gpu.reason, 'gpu_busy');

    const thermal = gate.evaluate(now, { thermalState: 'serious' });
    assert.equal(thermal.stageState, STAGE_PAUSED);
    assert.equal(thermal.reason, 'thermal_pressure');

    const batt = gate.evaluate(now, { onBattery: true, batteryPct: 49 });
    assert.equal(batt.stageState, STAGE_PAUSED);
    assert.equal(batt.reason, 'low_battery');
    assert.equal(gate.evaluate(now, { onBattery: false, batteryPct: 20 }).stageState, STAGE_ACTIVE);

    const duty = gate.evaluate(now, { activeSecondsInHour: 1800 });
    assert.equal(duty.stageState, STAGE_PAUSED);
    assert.equal(duty.mode, 'resting');
    assert.equal(duty.reason, 'duty_cycle_cap');
    assert.equal(duty.allowClaim, false);
    assert.equal(duty.shouldAbortActive, true);
  });

  it('honors sentinel pause file and fails closed on probe errors', () => {
    const dir = mkdtempSync(join(tmpdir(), 'forge-preempt-'));
    const pauseFile = join(dir, 'PAUSE');
    try {
      const gate = new ForgePreemptionGate({ pauseFilePath: pauseFile });
      assert.equal(gate.evaluate().stageState, STAGE_ACTIVE);
      writeFileSync(pauseFile, '1', 'utf8');
      const paused = gate.evaluate();
      assert.equal(paused.stageState, STAGE_PAUSED);
      assert.equal(paused.reason, 'pause_file');
      assert.equal(gate.shouldYield(), true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }

    const throwingProcGate = new ForgePreemptionGate({
      listRunningProcesses: () => { throw new Error('ps failed'); },
    });
    const errDec = throwingProcGate.evaluate();
    assert.equal(errDec.stageState, STAGE_PAUSED);
    assert.equal(errDec.reason, 'probe_error');
    assert.equal(throwingProcGate.shouldYield(), true);

    const nanSigGate = new ForgePreemptionGate({
      readSignals: () => ({ gpuUtilPct: Number.NaN }),
    });
    assert.equal(nanSigGate.evaluate().reason, 'probe_error');

    assert.throws(
      () => new ForgePreemptionGate({ headroomMib: Number.NaN }),
      (e: unknown) => e instanceof ForgeError && e.code === 'InvalidPreemptionConfig',
    );
  });

  it('enforces eco memory budget before shouldAbortActive, rejects 0 available MiB, and fails closed on null signals and non-ENOENT pause errors', () => {
    // Eco mode budget: available = 65536 - 16384 - 4096 = 45056, eco (50%) = 22528.
    // jobBudgetMib = 30000 fits full mode (<= 45056) but exceeds eco budget (> 22528) -> MUST pause & abort!
    const ecoGate = new ForgePreemptionGate({
      windows: [ECO_DAY_WINDOW],
      defaultWindowMode: 'paused',
      headroomMib: 4096,
      ecoMemFraction: 0.5,
      initialSignals: { totalMemMib: 65_536, activeMemMib: 16_384, jobBudgetMib: 30_000 },
    });
    const ecoPaused = ecoGate.evaluate(new Date('2026-01-10T12:00:00Z'));
    assert.equal(ecoPaused.stageState, STAGE_PAUSED);
    assert.equal(ecoPaused.shouldAbortActive, true);
    assert.equal(ecoPaused.reason, 'memory_headroom');

    // availableMib === 0 (even with jobBudgetMib === 0) MUST fail closed to memory_headroom!
    const zeroAvailGate = new ForgePreemptionGate({
      headroomMib: 4096,
      initialSignals: { totalMemMib: 16_384, activeMemMib: 12_288, jobBudgetMib: 0 },
    });
    const zeroDec = zeroAvailGate.evaluate();
    assert.equal(zeroDec.stageState, STAGE_PAUSED);
    assert.equal(zeroDec.allowClaim, false);
    assert.equal(zeroDec.reason, 'memory_headroom');

    // readSignals returning null MUST fail closed to probe_error!
    const nullSigGate = new ForgePreemptionGate({
      readSignals: () => null as unknown as Record<string, never>,
    });
    const nullDec = nullSigGate.evaluate();
    assert.equal(nullDec.stageState, STAGE_PAUSED);
    assert.equal(nullDec.reason, 'probe_error');

    // Dangling symlink pause file MUST trigger pause_file (lstatSync sees symlink), and EACCES MUST fail closed to probe_error!
    const dir = mkdtempSync(join(tmpdir(), 'forge-preempt-sec-'));
    const lockedDir = join(dir, 'locked');
    try {
      const danglingLink = join(dir, 'PAUSE_LINK');
      symlinkSync(join(dir, 'nonexistent-target'), danglingLink);
      const linkGate = new ForgePreemptionGate({ pauseFilePath: danglingLink });
      assert.equal(linkGate.evaluate().reason, 'pause_file');

      writeFileSync(join(dir, 'not-a-dir'), 'x', 'utf8');
      // ENOTDIR on pause file lookup (non-ENOENT error) fails closed to probe_error
      const enotdirGate = new ForgePreemptionGate({ pauseFilePath: join(dir, 'not-a-dir', 'PAUSE') });
      const enotdirDec = enotdirGate.evaluate();
      assert.equal(enotdirDec.stageState, STAGE_PAUSED);
      assert.equal(enotdirDec.reason, 'probe_error');

      // EACCES on unreadable parent directory also fails closed to probe_error (when non-root)
      mkdirSync(lockedDir, { mode: 0o000 });
      chmodSync(lockedDir, 0o000);
      try {
        if (typeof process.getuid === 'function' && process.getuid() !== 0) {
          const eaccesGate = new ForgePreemptionGate({ pauseFilePath: join(lockedDir, 'PAUSE') });
          const eaccesDec = eaccesGate.evaluate();
          assert.equal(eaccesDec.stageState, STAGE_PAUSED);
          assert.equal(eaccesDec.reason, 'probe_error');
        }
      } finally {
        chmodSync(lockedDir, 0o700);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
