import { test } from 'node:test';
import * as assert from 'node:assert/strict';
import {
  ComputeWindowError,
  ComputeWindowScheduler,
  SchedulerError,
  evaluateComputeWindows,
  type ComputeWindowRule,
} from '../src/index.js';

// 2026-06-15 is Monday (day 1), 2026-06-16 is Tuesday (day 2)
function utc(iso: string): Date {
  return new Date(iso);
}

test('same-day UTC compute window with exact 2-minute STAGE_DRAINING lead (T-121s, T-120s, T+0s)', () => {
  const rules: ComputeWindowRule[] = [
    { days: [1], start: '09:00', end: '17:00', mode: 'full', timezone: 'utc' },
  ];

  const before = evaluateComputeWindows(rules, utc('2026-06-15T08:59:00Z'));
  assert.equal(before.mode, 'paused');
  assert.equal(before.stageState, 'paused');
  assert.equal(before.secondsUntilTransition, 60);

  // T-121s before 17:00:00 -> still active, 1s until drain starts
  const tMinus121 = evaluateComputeWindows(rules, utc('2026-06-15T16:57:59Z'));
  assert.equal(tMinus121.mode, 'full');
  assert.equal(tMinus121.stageState, 'active');
  assert.equal(tMinus121.secondsUntilTransition, 1);

  // T-120s before 17:00:00 -> exact start of STAGE_DRAINING!
  const tMinus120 = evaluateComputeWindows(rules, utc('2026-06-15T16:58:00Z'));
  assert.equal(tMinus120.mode, 'full');
  assert.equal(tMinus120.stageState, 'draining');
  assert.equal(tMinus120.secondsUntilTransition, 120);

  // T-1s -> still draining
  const tMinus1 = evaluateComputeWindows(rules, utc('2026-06-15T16:59:59Z'));
  assert.equal(tMinus1.mode, 'full');
  assert.equal(tMinus1.stageState, 'draining');
  assert.equal(tMinus1.secondsUntilTransition, 1);

  // T+0s -> paused
  const tZero = evaluateComputeWindows(rules, utc('2026-06-15T17:00:00Z'));
  assert.equal(tZero.mode, 'paused');
  assert.equal(tZero.stageState, 'paused');
});

test('overnight compute window spans midnight into next morning with STAGE_DRAINING lead', () => {
  const rules: ComputeWindowRule[] = [
    { days: [1], start: '22:00', end: '06:00', mode: 'full', timezone: 'utc' },
  ];

  // Monday 23:30 UTC -> active
  const monNight = evaluateComputeWindows(rules, utc('2026-06-15T23:30:00Z'));
  assert.equal(monNight.mode, 'full');
  assert.equal(monNight.stageState, 'active');

  // Tuesday 02:00 UTC -> carryover from Monday overnight window!
  const tueEarly = evaluateComputeWindows(rules, utc('2026-06-16T02:00:00Z'));
  assert.equal(tueEarly.mode, 'full');
  assert.equal(tueEarly.stageState, 'active');

  // Tuesday 05:57:59 UTC (T-121s) -> active
  const tueT121 = evaluateComputeWindows(rules, utc('2026-06-16T05:57:59Z'));
  assert.equal(tueT121.stageState, 'active');
  assert.equal(tueT121.secondsUntilTransition, 1);

  // Tuesday 05:58:00 UTC (T-120s) -> draining
  const tueT120 = evaluateComputeWindows(rules, utc('2026-06-16T05:58:00Z'));
  assert.equal(tueT120.mode, 'full');
  assert.equal(tueT120.stageState, 'draining');
  assert.equal(tueT120.secondsUntilTransition, 120);

  // Tuesday 06:00:00 UTC (T+0s) -> paused
  const tueEnd = evaluateComputeWindows(rules, utc('2026-06-16T06:00:00Z'));
  assert.equal(tueEnd.mode, 'paused');
  assert.equal(tueEnd.stageState, 'paused');
});

test('overlap precedence enforces paused > eco > full and drains only on capacity reduction', () => {
  const rules: ComputeWindowRule[] = [
    { days: [1], start: '00:00', end: '23:59', mode: 'full', timezone: 'utc' },
    { days: [1], start: '08:00', end: '18:00', mode: 'eco', timezone: 'utc' },
    { days: [1], start: '12:00', end: '13:00', mode: 'paused', timezone: 'utc' },
  ];

  // 07:58:00 -> dropping full -> eco in 120s => draining!
  const dropToEco = evaluateComputeWindows(rules, utc('2026-06-15T07:58:00Z'));
  assert.equal(dropToEco.mode, 'full');
  assert.equal(dropToEco.stageState, 'draining');
  assert.equal(dropToEco.secondsUntilTransition, 120);

  // 10:00:00 -> eco overrides full
  const duringEco = evaluateComputeWindows(rules, utc('2026-06-15T10:00:00Z'));
  assert.equal(duringEco.mode, 'eco');
  assert.equal(duringEco.stageState, 'active');

  // 11:58:00 -> dropping eco -> paused in 120s => draining!
  const dropToPause = evaluateComputeWindows(rules, utc('2026-06-15T11:58:00Z'));
  assert.equal(dropToPause.mode, 'eco');
  assert.equal(dropToPause.stageState, 'draining');

  // 12:30:00 -> paused overrides eco & full
  const duringPause = evaluateComputeWindows(rules, utc('2026-06-15T12:30:00Z'));
  assert.equal(duringPause.mode, 'paused');
  assert.equal(duringPause.stageState, 'paused');
  assert.equal(duringPause.reason, 'paused_by_window');

  // 17:58:00 -> raising eco -> full in 120s => NO draining!
  const raiseToFull = evaluateComputeWindows(rules, utc('2026-06-15T17:58:00Z'));
  assert.equal(raiseToFull.mode, 'eco');
  assert.equal(raiseToFull.stageState, 'active');
  assert.equal(raiseToFull.secondsUntilTransition, 120);
});

test('local timezone and 24-hour full-day windows evaluate accurately', () => {
  // Local Monday 2026-06-15 16:58:00 (T-120s before 17:00 local)
  const localT120 = new Date(2026, 5, 15, 16, 58, 0, 0);
  const localRule: ComputeWindowRule[] = [
    { days: [localT120.getDay()], start: '09:00', end: '17:00', mode: 'eco', timezone: 'local' },
  ];
  const evalLocal = evaluateComputeWindows(localRule, localT120);
  assert.equal(evalLocal.mode, 'eco');
  assert.equal(evalLocal.stageState, 'draining');
  assert.equal(evalLocal.secondsUntilTransition, 120);

  // Full 24h window on Saturday (day 6, 2026-06-20) via start === end
  const satRules: ComputeWindowRule[] = [
    { days: [6], start: '00:00', end: '00:00', mode: 'full', timezone: 'utc' },
  ];
  const satMid = evaluateComputeWindows(satRules, utc('2026-06-20T12:00:00Z'));
  assert.equal(satMid.mode, 'full');
  assert.equal(satMid.stageState, 'active');
  const satDrain = evaluateComputeWindows(satRules, utc('2026-06-20T23:58:00Z'));
  assert.equal(satDrain.mode, 'full');
  assert.equal(satDrain.stageState, 'draining');
  assert.equal(satDrain.secondsUntilTransition, 120);
});

test('evaluateComputeWindows rejects malformed window rules fail-closed', () => {
  assert.throws(
    () => evaluateComputeWindows([{ days: [], start: '09:00', end: '17:00', mode: 'full', timezone: 'utc' }]),
    ComputeWindowError,
  );
  assert.throws(
    () => evaluateComputeWindows([{ days: [7], start: '09:00', end: '17:00', mode: 'full', timezone: 'utc' }]),
    ComputeWindowError,
  );
  assert.throws(
    () => evaluateComputeWindows([{ days: [1], start: '24:00', end: '17:00', mode: 'full', timezone: 'utc' }]),
    ComputeWindowError,
  );
  assert.throws(
    () => evaluateComputeWindows([{ days: [1], start: '09:00', end: '17:00', mode: 'full', timezone: 'utc', drainLeadSeconds: -1 }]),
    ComputeWindowError,
  );
  assert.throws(
    () => evaluateComputeWindows([{ days: [1], start: '09:00', end: '17:00', mode: 'full', timezone: 'Mars/Phobos' }]),
    (err: unknown) => err instanceof SchedulerError && err instanceof ComputeWindowError && err.code === 'InvalidTimezone',
  );
  assert.throws(
    () => evaluateComputeWindows([{ days: [1], start: '09:00', end: '17:00', mode: 'full', timezone: '' }]),
    (err: unknown) => err instanceof SchedulerError && err.code === 'InvalidTimezone',
  );
});

test('supports case-insensitive UTC and IANA timezones (Europe/London BST/GMT & America/New_York)', () => {
  // Case-insensitive 'UTC'
  const upperUtc: ComputeWindowRule[] = [
    { days: [1], start: '09:00', end: '17:00', mode: 'full', timezone: 'UTC' },
  ];
  const utcEval = evaluateComputeWindows(upperUtc, utc('2026-06-15T16:58:30Z'));
  assert.equal(utcEval.mode, 'full');
  assert.equal(utcEval.stageState, 'draining');
  assert.equal(utcEval.secondsUntilTransition, 90);

  // Europe/London in summer (BST = UTC+1): 09:00..17:00 BST == 08:00..16:00 UTC
  const londonRules: ComputeWindowRule[] = [
    { days: [1], start: '09:00', end: '17:00', mode: 'full', timezone: 'Europe/London', drainLeadSeconds: 120 },
  ];
  // Monday 2026-06-15 07:59:00Z = 08:59 BST -> paused, 60s until start
  const londonBefore = evaluateComputeWindows(londonRules, utc('2026-06-15T07:59:00Z'));
  assert.equal(londonBefore.mode, 'paused');
  assert.equal(londonBefore.stageState, 'paused');
  assert.equal(londonBefore.secondsUntilTransition, 60);

  // Monday 2026-06-15 08:00:00Z = 09:00 BST -> active
  const londonStart = evaluateComputeWindows(londonRules, utc('2026-06-15T08:00:00Z'));
  assert.equal(londonStart.mode, 'full');
  assert.equal(londonStart.stageState, 'active');

  // Monday 2026-06-15 15:58:00Z = 16:58 BST -> draining (120s before 17:00 BST)
  const londonDrain = evaluateComputeWindows(londonRules, utc('2026-06-15T15:58:00Z'));
  assert.equal(londonDrain.mode, 'full');
  assert.equal(londonDrain.stageState, 'draining');
  assert.equal(londonDrain.secondsUntilTransition, 120);

  // Europe/London in winter (GMT = UTC+0): Thursday 2026-01-15 (day 4) 16:58:00Z = 16:58 GMT -> draining
  const londonWinterRules: ComputeWindowRule[] = [
    { days: [4], start: '09:00', end: '17:00', mode: 'full', timezone: 'Europe/London', drainLeadSeconds: 120 },
  ];
  const londonWinterActive = evaluateComputeWindows(londonWinterRules, utc('2026-01-15T15:58:00Z'));
  assert.equal(londonWinterActive.stageState, 'active');
  const londonWinterDrain = evaluateComputeWindows(londonWinterRules, utc('2026-01-15T16:58:00Z'));
  assert.equal(londonWinterDrain.stageState, 'draining');
  assert.equal(londonWinterDrain.secondsUntilTransition, 120);

  // America/New_York in summer (EDT = UTC-4): Monday 2026-06-15 09:00..17:00 EDT == 13:00..21:00 UTC
  const nyRules: ComputeWindowRule[] = [
    { days: [1], start: '09:00', end: '17:00', mode: 'eco', timezone: 'America/New_York', drainLeadSeconds: 120 },
  ];
  const nyDrain = evaluateComputeWindows(nyRules, utc('2026-06-15T20:59:00Z'));
  assert.equal(nyDrain.mode, 'eco');
  assert.equal(nyDrain.stageState, 'draining');
  assert.equal(nyDrain.secondsUntilTransition, 60);
});

test('multi-rule drain lead lookahead honors candidate lead and cascading capacity reductions', () => {
  // Case 1: full (lead 0s) -> paused (lead 120s) at 09:00 enters STAGE_DRAINING at 08:59:00
  const directRules: ComputeWindowRule[] = [
    { days: [1], start: '00:00', end: '09:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 0 },
    { days: [1], start: '09:00', end: '10:00', mode: 'paused', timezone: 'utc', drainLeadSeconds: 120 },
  ];
  const beforeDirect = evaluateComputeWindows(directRules, utc('2026-06-15T08:57:59Z'));
  assert.equal(beforeDirect.mode, 'full');
  assert.equal(beforeDirect.stageState, 'active');
  assert.equal(beforeDirect.secondsUntilTransition, 1);

  const duringDirect = evaluateComputeWindows(directRules, utc('2026-06-15T08:59:00Z'));
  assert.equal(duringDirect.mode, 'full');
  assert.equal(duringDirect.stageState, 'draining');
  assert.equal(duringDirect.secondsUntilTransition, 60);

  // Case 2: cascading full (lead 0s) -> eco (lead 30s) at 08:00 -> paused (lead 120s) at 08:01
  const cascadeRules: ComputeWindowRule[] = [
    { days: [1], start: '00:00', end: '12:00', mode: 'full', timezone: 'utc', drainLeadSeconds: 0 },
    { days: [1], start: '08:00', end: '08:01', mode: 'eco', timezone: 'utc', drainLeadSeconds: 30 },
    { days: [1], start: '08:01', end: '09:00', mode: 'paused', timezone: 'utc', drainLeadSeconds: 120 },
  ];
  // 07:58:59 -> 121s before 08:01 paused (lead 120s) -> active, 1s until drain starts
  const beforeCascade = evaluateComputeWindows(cascadeRules, utc('2026-06-15T07:58:59Z'));
  assert.equal(beforeCascade.mode, 'full');
  assert.equal(beforeCascade.stageState, 'active');
  assert.equal(beforeCascade.secondsUntilTransition, 1);

  // 07:59:20 -> 40s before eco (lead 30s), 100s before paused (lead 120s) -> MUST be STAGE_DRAINING!
  const duringCascade = evaluateComputeWindows(cascadeRules, utc('2026-06-15T07:59:20Z'));
  assert.equal(duringCascade.mode, 'full');
  assert.equal(duringCascade.stageState, 'draining');
  assert.equal(duringCascade.reason, 'stage_draining_before_paused');
});

test('P1-8: DST spring-forward gap resolves forward (Swift Calendar parity), never backward by 1h', () => {
  // America/New_York springs forward on Sunday 2026-03-08: 01:59:59 EST (-5) -> 03:00:00 EDT (-4) at 07:00:00Z.
  // Nonexistent 02:30 local MUST resolve forward to 03:30 EDT (07:30:00Z), NEVER backward to 01:30 EST (06:30:00Z)!
  const nyGapRule: ComputeWindowRule[] = [
    { days: [0], start: '02:30', end: '04:00', mode: 'full', timezone: 'America/New_York', drainLeadSeconds: 120 },
  ];
  // 06:45Z = 01:45 EST -> BEFORE window (45m = 2700s before 07:30Z), NOT already active!
  const beforeGap = evaluateComputeWindows(nyGapRule, utc('2026-03-08T06:45:00Z'));
  assert.equal(beforeGap.mode, 'paused');
  assert.equal(beforeGap.stageState, 'paused');
  assert.equal(beforeGap.secondsUntilTransition, 2700);

  // 07:15Z = 03:15 EDT -> still 15m (900s) before resolved start 07:30Z
  const afterTransitionBeforeStart = evaluateComputeWindows(nyGapRule, utc('2026-03-08T07:15:00Z'));
  assert.equal(afterTransitionBeforeStart.mode, 'paused');
  assert.equal(afterTransitionBeforeStart.secondsUntilTransition, 900);

  // 07:30Z = 03:30 EDT -> exact window start (active!)
  const atResolvedStart = evaluateComputeWindows(nyGapRule, utc('2026-03-08T07:30:00Z'));
  assert.equal(atResolvedStart.mode, 'full');
  assert.equal(atResolvedStart.stageState, 'active');

  // Europe/London springs forward Sunday 2026-03-29: 01:00 GMT -> 02:00 BST; 01:30 resolves forward to 02:30 BST (01:30Z)
  const londonGapRule: ComputeWindowRule[] = [
    { days: [0], start: '01:30', end: '03:00', mode: 'full', timezone: 'Europe/London', drainLeadSeconds: 60 },
  ];
  const londonBefore = evaluateComputeWindows(londonGapRule, utc('2026-03-29T01:00:00Z'));
  assert.equal(londonBefore.mode, 'paused');
  assert.equal(londonBefore.secondsUntilTransition, 1800);
  const londonStart = evaluateComputeWindows(londonGapRule, utc('2026-03-29T01:30:00Z'));
  assert.equal(londonStart.mode, 'full');
  assert.equal(londonStart.stageState, 'active');
});

test('P1-8: 30-minute DST fall-back and spring-forward (Australia/Lord_Howe) match Swift exact offset probe', () => {
  // Australia/Lord_Howe falls back 30 min on Sunday 2026-04-05 (+11:00 -> +10:30 at 2026-04-04T15:00:00Z).
  // Ambiguous local 01:45 occurs at 14:45Z (+11:00) AND 15:15Z (+10:30). Earlier occurrence = 14:45Z!
  const lhFallRule: ComputeWindowRule[] = [
    { days: [0], start: '01:45', end: '03:00', mode: 'full', timezone: 'Australia/Lord_Howe', drainLeadSeconds: 120 },
  ];
  const beforeEarlier = evaluateComputeWindows(lhFallRule, utc('2026-04-04T14:44:00Z'));
  assert.equal(beforeEarlier.mode, 'paused');
  assert.equal(beforeEarlier.secondsUntilTransition, 60);

  const atEarlier = evaluateComputeWindows(lhFallRule, utc('2026-04-04T14:45:00Z'));
  assert.equal(atEarlier.mode, 'full');
  assert.equal(atEarlier.stageState, 'active');

  // Australia/Lord_Howe springs forward 30 min on Sunday 2026-10-04 (+10:30 -> +11:00 at 2026-10-03T15:30:00Z).
  // Nonexistent 02:15 resolves forward to 02:45 +11:00 (2026-10-03T15:45:00Z).
  const lhSpringRule: ComputeWindowRule[] = [
    { days: [0], start: '02:15', end: '04:00', mode: 'eco', timezone: 'Australia/Lord_Howe', drainLeadSeconds: 60 },
  ];
  const beforeLhSpring = evaluateComputeWindows(lhSpringRule, utc('2026-10-03T15:30:00Z'));
  assert.equal(beforeLhSpring.mode, 'paused');
  assert.equal(beforeLhSpring.secondsUntilTransition, 900);
  const atLhSpring = evaluateComputeWindows(lhSpringRule, utc('2026-10-03T15:45:00Z'));
  assert.equal(atLhSpring.mode, 'eco');
  assert.equal(atLhSpring.stageState, 'active');
});

test('P1-8: 24/7 schedule returns secondsUntilTransition === null within 7d+2h horizon cap + ComputeWindowScheduler class', () => {
  const alwaysOnUtc: ComputeWindowRule[] = [
    { days: [0, 1, 2, 3, 4, 5, 6], start: '00:00', end: '00:00', mode: 'full', timezone: 'utc' },
  ];
  const utcEval = evaluateComputeWindows(alwaysOnUtc, utc('2026-06-15T12:00:00Z'));
  assert.equal(utcEval.mode, 'full');
  assert.equal(utcEval.stageState, 'active');
  assert.equal(utcEval.secondsUntilTransition, null);

  // Also verify across DST transition week in America/New_York
  const alwaysOnNy: ComputeWindowRule[] = [
    { days: [0, 1, 2, 3, 4, 5, 6], start: '00:00', end: '00:00', mode: 'eco', timezone: 'America/New_York' },
  ];
  const scheduler = new ComputeWindowScheduler(alwaysOnNy);
  const nyEval = scheduler.evaluate(utc('2026-03-07T12:00:00Z'));
  assert.equal(nyEval.mode, 'eco');
  assert.equal(nyEval.stageState, 'active');
  assert.equal(nyEval.secondsUntilTransition, null);
  assert.equal(scheduler.currentStageState(utc('2026-03-07T12:00:00Z')), 'active');
});
