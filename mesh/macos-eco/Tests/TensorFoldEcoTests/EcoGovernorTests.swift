// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation
import XCTest
@testable import TensorFoldEco

final class EcoGovernorTests: XCTestCase {

    // MARK: - Helpers

    private func utcDate(
        year: Int,
        month: Int,
        day: Int,
        hour: Int,
        minute: Int,
        second: Int = 0
    ) -> Date {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(secondsFromGMT: 0)!
        let components = DateComponents(
            year: year,
            month: month,
            day: day,
            hour: hour,
            minute: minute,
            second: second
        )
        return calendar.date(from: components)!
    }

    private func nominalTelemetry(
        thermalState: ThermalLevel = .nominal,
        onACPower: Bool = true,
        batteryPercent: Int? = nil,
        ownerActiveSecondsAgo: TimeInterval = 600,
        freeMemoryMib: UInt64 = 48_000,
        totalMemoryMib: UInt64 = 65_536,
        memoryPressure: MemoryPressure = .normal
    ) -> HostTelemetry {
        HostTelemetry(
            thermalState: thermalState,
            onACPower: onACPower,
            batteryPercent: batteryPercent,
            ownerActiveSecondsAgo: ownerActiveSecondsAgo,
            freeMemoryMib: freeMemoryMib,
            totalMemoryMib: totalMemoryMib,
            memoryPressure: memoryPressure
        )
    }

    // MARK: - Same-Day & Overnight Compute Windows + Time Zones

    func testSameDayWindowEvaluationUTC() throws {
        // 2026-06-15 is Monday; 2026-06-14 is Sunday.
        let window = try ComputeWindow(
            days: [.mon, .tue, .wed, .thu, .fri],
            startTime: "09:00",
            endTime: "17:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let schedule = ComputeWindowSchedule(windows: [window])

        let beforeOpen = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 8, minute: 59, second: 59))
        XCTAssertEqual(beforeOpen.mode, .paused)
        XCTAssertEqual(beforeOpen.stageState, .paused)
        XCTAssertEqual(beforeOpen.secondsUntilTransition, 1)
        XCTAssertNil(beforeOpen.activeWindowIndex)

        let atOpen = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 9, minute: 0, second: 0))
        XCTAssertEqual(atOpen.mode, .full)
        XCTAssertEqual(atOpen.stageState, .active)
        XCTAssertEqual(atOpen.activeWindowIndex, 0)

        let sundayMidday = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 14, hour: 12, minute: 0, second: 0))
        XCTAssertEqual(sundayMidday.mode, .paused)
        XCTAssertEqual(sundayMidday.stageState, .paused)
        XCTAssertNil(sundayMidday.activeWindowIndex)
    }

    func testOvernightWrapWindowAndExactDrainBoundaries() throws {
        // 2026-06-19 is Friday; 2026-06-20 is Saturday.
        let window = try ComputeWindow(
            days: [.fri],
            startTime: "22:00",
            endTime: "06:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        XCTAssertTrue(window.wrapsOvernight)
        let schedule = ComputeWindowSchedule(windows: [window])

        // Friday 21:59:59 -> paused, 1s until open
        let preOpen = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 19, hour: 21, minute: 59, second: 59))
        XCTAssertEqual(preOpen.mode, .paused)
        XCTAssertEqual(preOpen.stageState, .paused)
        XCTAssertEqual(preOpen.secondsUntilTransition, 1)

        // Friday 22:00:00 -> active
        let open = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 19, hour: 22, minute: 0, second: 0))
        XCTAssertEqual(open.mode, .full)
        XCTAssertEqual(open.stageState, .active)
        XCTAssertEqual(open.activeWindowIndex, 0)

        // Saturday 00:00:00 -> still active across midnight wrap
        let midnight = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 20, hour: 0, minute: 0, second: 0))
        XCTAssertEqual(midnight.mode, .full)
        XCTAssertEqual(midnight.stageState, .active)
        XCTAssertEqual(midnight.activeWindowIndex, 0)

        // T-121s (Saturday 05:57:59) -> active, 1s until STAGE_DRAINING
        let tMinus121 = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 20, hour: 5, minute: 57, second: 59))
        XCTAssertEqual(tMinus121.mode, .full)
        XCTAssertEqual(tMinus121.stageState, .active)
        XCTAssertEqual(tMinus121.secondsUntilTransition, 1)

        // T-120s (Saturday 05:58:00) -> draining, 120s until paused
        let tMinus120 = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 20, hour: 5, minute: 58, second: 0))
        XCTAssertEqual(tMinus120.mode, .full)
        XCTAssertEqual(tMinus120.stageState, .draining)
        XCTAssertEqual(tMinus120.stageState.rawValue, "STAGE_DRAINING")
        XCTAssertEqual(tMinus120.secondsUntilTransition, 120)

        // T-1s (Saturday 05:59:59) -> draining, 1s until paused
        let tMinus1 = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 20, hour: 5, minute: 59, second: 59))
        XCTAssertEqual(tMinus1.mode, .full)
        XCTAssertEqual(tMinus1.stageState, .draining)
        XCTAssertEqual(tMinus1.secondsUntilTransition, 1)

        // T+0s (Saturday 06:00:00) -> paused
        let tZero = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 20, hour: 6, minute: 0, second: 0))
        XCTAssertEqual(tZero.mode, .paused)
        XCTAssertEqual(tZero.stageState, .paused)
        XCTAssertNil(tZero.activeWindowIndex)
    }

    func testOvernightWrapAcrossWeekBoundarySatToSun() throws {
        // 2026-06-20 is Saturday; 2026-06-21 is Sunday.
        let window = try ComputeWindow(
            days: [.sat],
            startTime: "22:00",
            endTime: "06:00",
            mode: .eco,
            timeZoneIdentifier: "UTC"
        )
        let schedule = ComputeWindowSchedule(windows: [window])

        let sundayEarly = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 21, hour: 3, minute: 0, second: 0))
        XCTAssertEqual(sundayEarly.mode, .eco)
        XCTAssertEqual(sundayEarly.stageState, .active)

        let sundayDrain = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 21, hour: 5, minute: 58, second: 0))
        XCTAssertEqual(sundayDrain.mode, .eco)
        XCTAssertEqual(sundayDrain.stageState, .draining)
        XCTAssertEqual(sundayDrain.secondsUntilTransition, 120)

        let sundayClosed = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 21, hour: 6, minute: 0, second: 0))
        XCTAssertEqual(sundayClosed.mode, .paused)
        XCTAssertEqual(sundayClosed.stageState, .paused)
    }

    func testIANATimeZoneAmericaLosAngelesAndAsiaTokyo() throws {
        // America/Los_Angeles in July is PDT (UTC-7).
        // 2026-07-13 is Monday; 22:00 PDT = Tuesday 2026-07-14 05:00 UTC.
        // 06:00 PDT Tuesday = Tuesday 2026-07-14 13:00 UTC.
        let laWindow = try ComputeWindow(
            days: [.mon],
            startTime: "22:00",
            endTime: "06:00",
            mode: .full,
            timeZoneIdentifier: "America/Los_Angeles",
            drainLeadSeconds: 120
        )
        let laSchedule = ComputeWindowSchedule(windows: [laWindow])

        let laBefore = laSchedule.evaluate(at: utcDate(year: 2026, month: 7, day: 14, hour: 4, minute: 59, second: 59))
        XCTAssertEqual(laBefore.mode, .paused)

        let laStart = laSchedule.evaluate(at: utcDate(year: 2026, month: 7, day: 14, hour: 5, minute: 0, second: 0))
        XCTAssertEqual(laStart.mode, .full)
        XCTAssertEqual(laStart.stageState, .active)

        let laDrain = laSchedule.evaluate(at: utcDate(year: 2026, month: 7, day: 14, hour: 12, minute: 58, second: 0))
        XCTAssertEqual(laDrain.mode, .full)
        XCTAssertEqual(laDrain.stageState, .draining)
        XCTAssertEqual(laDrain.secondsUntilTransition, 120)

        let laEnd = laSchedule.evaluate(at: utcDate(year: 2026, month: 7, day: 14, hour: 13, minute: 0, second: 0))
        XCTAssertEqual(laEnd.mode, .paused)
        XCTAssertEqual(laEnd.stageState, .paused)

        // Asia/Tokyo is UTC+9 year-round.
        // Tuesday 01:00 JST = Monday 2026-07-13 16:00 UTC.
        let tokyoWindow = try ComputeWindow(
            days: [.tue],
            startTime: "01:00",
            endTime: "05:00",
            mode: .eco,
            timeZoneIdentifier: "Asia/Tokyo"
        )
        let tokyoSchedule = ComputeWindowSchedule(windows: [tokyoWindow])
        let tokyoActive = tokyoSchedule.evaluate(at: utcDate(year: 2026, month: 7, day: 13, hour: 16, minute: 30, second: 0))
        XCTAssertEqual(tokyoActive.mode, .eco)
        XCTAssertEqual(tokyoActive.stageState, .active)
    }

    // MARK: - Overlap Precedence & Capacity Transitions

    func testOverlappingWindowsFailSafePrecedence() throws {
        // 2026-06-15 is Monday.
        let fullWindow = try ComputeWindow(
            days: [.mon],
            startTime: "08:00",
            endTime: "20:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let ecoWindow = try ComputeWindow(
            days: [.mon],
            startTime: "12:00",
            endTime: "16:00",
            mode: .eco,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let pausedWindow = try ComputeWindow(
            days: [.mon],
            startTime: "14:00",
            endTime: "15:00",
            mode: .paused,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let schedule = ComputeWindowSchedule(windows: [fullWindow, ecoWindow, pausedWindow])

        // 11:57:59 -> full active, 1s until drain before stepping down to eco
        let beforeEcoDrain = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 11, minute: 57, second: 59))
        XCTAssertEqual(beforeEcoDrain.mode, .full)
        XCTAssertEqual(beforeEcoDrain.stageState, .active)
        XCTAssertEqual(beforeEcoDrain.secondsUntilTransition, 1)

        // 11:58:00 -> full draining (lowering capacity from .full to .eco!)
        let atEcoDrain = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 11, minute: 58, second: 0))
        XCTAssertEqual(atEcoDrain.mode, .full)
        XCTAssertEqual(atEcoDrain.stageState, .draining)
        XCTAssertEqual(atEcoDrain.secondsUntilTransition, 120)

        // 12:30:00 -> eco wins over full
        let ecoWins = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 12, minute: 30, second: 0))
        XCTAssertEqual(ecoWins.mode, .eco)
        XCTAssertEqual(ecoWins.stageState, .active)
        XCTAssertEqual(ecoWins.activeWindowIndex, 1)

        // 13:58:00 -> eco draining before paused window starts at 14:00
        let beforePaused = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 13, minute: 58, second: 0))
        XCTAssertEqual(beforePaused.mode, .eco)
        XCTAssertEqual(beforePaused.stageState, .draining)
        XCTAssertEqual(beforePaused.secondsUntilTransition, 120)

        // 14:30:00 -> paused wins over both eco and full
        let pausedWins = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 14, minute: 30, second: 0))
        XCTAssertEqual(pausedWins.mode, .paused)
        XCTAssertEqual(pausedWins.stageState, .paused)
        XCTAssertEqual(pausedWins.activeWindowIndex, 2)

        // 15:58:00 -> eco upgrading to full at 16:00 does NOT drain!
        let upgrading = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 15, minute: 58, second: 0))
        XCTAssertEqual(upgrading.mode, .eco)
        XCTAssertEqual(upgrading.stageState, .active)
        XCTAssertEqual(upgrading.secondsUntilTransition, 120)
    }

    func testContiguousSameModeWindowsDoNotFalselyDrain() throws {
        let first = try ComputeWindow(
            days: [.mon],
            startTime: "08:00",
            endTime: "12:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let second = try ComputeWindow(
            days: [.mon],
            startTime: "12:00",
            endTime: "16:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let schedule = ComputeWindowSchedule(windows: [first, second])

        let boundary = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 11, minute: 59, second: 0))
        XCTAssertEqual(boundary.mode, .full)
        XCTAssertEqual(boundary.stageState, .active)
    }

    // MARK: - Strict Validation & Codable

    func testStrictTimeAndWindowValidation() {
        let malformedTimes = [
            "",
            "9:00",
            "09:0",
            "24:00",
            "25:10",
            "12:60",
            "-1:00",
            "ab:cd",
            "12:00:00",
            " 12:00",
            "12:00 ",
            "١٢:٠٠",
        ]
        for bad in malformedTimes {
            XCTAssertThrowsError(try ComputeWindow.parseTimeOfDay(bad), "Expected failure for '\(bad)'")
        }

        XCTAssertEqual(try? ComputeWindow.parseTimeOfDay("00:00"), 0)
        XCTAssertEqual(try? ComputeWindow.parseTimeOfDay("23:59"), 1439)
        XCTAssertEqual(ComputeWindow.formatTimeOfDay(0), "00:00")
        XCTAssertEqual(ComputeWindow.formatTimeOfDay(1320), "22:00")

        XCTAssertThrowsError(try ComputeWindow(days: [], startMinute: 0, endMinute: 60, mode: .eco)) { err in
            XCTAssertEqual(err as? ComputeWindowError, .emptyDays)
        }
        XCTAssertThrowsError(try ComputeWindow(days: [.mon], startMinute: -1, endMinute: 60, mode: .eco)) { err in
            XCTAssertEqual(err as? ComputeWindowError, .minuteOutOfRange(-1))
        }
        XCTAssertThrowsError(try ComputeWindow(days: [.mon], startMinute: 0, endMinute: 1440, mode: .eco)) { err in
            XCTAssertEqual(err as? ComputeWindowError, .minuteOutOfRange(1440))
        }
        let fullDay = try? ComputeWindow(days: [.mon], startMinute: 600, endMinute: 600, mode: .eco)
        XCTAssertNotNil(fullDay)
        XCTAssertEqual(fullDay?.isFullDay, true)
        XCTAssertEqual(fullDay?.wrapsOvernight, false)
        XCTAssertThrowsError(try ComputeWindow(days: [.mon], startMinute: 0, endMinute: 60, mode: .eco, timeZoneIdentifier: "Mars/Olympus")) { err in
            XCTAssertEqual(err as? ComputeWindowError, .invalidTimeZone("Mars/Olympus"))
        }
        XCTAssertThrowsError(try ComputeWindow(days: [.mon], startMinute: 0, endMinute: 60, mode: .eco, drainLeadSeconds: -5)) { err in
            XCTAssertEqual(err as? ComputeWindowError, .invalidDrainLeadSeconds(-5))
        }
        XCTAssertNotNil(try? ComputeWindow(days: [.mon], startMinute: 0, endMinute: 60, mode: .eco, drainLeadSeconds: 3_600))
        XCTAssertThrowsError(try ComputeWindow(days: [.mon], startMinute: 0, endMinute: 60, mode: .eco, drainLeadSeconds: 3_601)) { err in
            XCTAssertEqual(err as? ComputeWindowError, .invalidDrainLeadSeconds(3_601))
        }
        XCTAssertThrowsError(try ComputeWindow(days: [.mon], startMinute: 0, endMinute: 60, mode: .eco, drainLeadSeconds: 90_000)) { err in
            XCTAssertEqual(err as? ComputeWindowError, .invalidDrainLeadSeconds(90_000))
        }
    }

    func testScheduleJSONDecodingAndValidation() throws {
        let validJSON = """
        {
          "defaultMode": "paused",
          "windows": [
            {
              "days": ["mon", "tue", 3],
              "start": "22:00",
              "end": "06:00",
              "mode": "full",
              "timeZone": "America/Los_Angeles",
              "drainLeadSeconds": 120
            }
          ]
        }
        """
        let decoded = try JSONDecoder().decode(ComputeWindowSchedule.self, from: Data(validJSON.utf8))
        XCTAssertEqual(decoded.windows.count, 1)
        XCTAssertEqual(decoded.windows[0].days, [.mon, .tue, .wed])
        XCTAssertEqual(decoded.windows[0].startMinute, 22 * 60)
        XCTAssertEqual(decoded.windows[0].endMinute, 6 * 60)
        XCTAssertEqual(decoded.windows[0].timeZoneIdentifier, "America/Los_Angeles")

        let encoded = try JSONEncoder().encode(decoded)
        let roundTripped = try JSONDecoder().decode(ComputeWindowSchedule.self, from: encoded)
        XCTAssertEqual(roundTripped, decoded)

        let invalidDayJSON = """
        {"windows":[{"days":[7],"start":"22:00","end":"06:00","mode":"full"}]}
        """
        XCTAssertThrowsError(try JSONDecoder().decode(ComputeWindowSchedule.self, from: Data(invalidDayJSON.utf8)))

        let invalidTimeJSON = """
        {"windows":[{"days":[1],"start":"25:00","end":"06:00","mode":"full"}]}
        """
        XCTAssertThrowsError(try JSONDecoder().decode(ComputeWindowSchedule.self, from: Data(invalidTimeJSON.utf8)))
    }

    // MARK: - Thermal Guardrails

    func testThermalSeriousAndCriticalThrottlingAndShedding() throws {
        let schedule = ComputeWindowSchedule(windows: [], defaultMode: .full)
        let defaultGovernor = EcoGovernor(schedule: schedule, policy: EcoPolicy())

        // Thermal critical always pauses + sheds memory.
        let critical = defaultGovernor.evaluate(telemetry: nominalTelemetry(thermalState: .critical))
        XCTAssertEqual(critical.effectiveMode, .paused)
        XCTAssertEqual(critical.stageState, .paused)
        XCTAssertEqual(critical.maxParallel, 0)
        XCTAssertEqual(critical.ramCeilingMib, 0)
        XCTAssertTrue(critical.shedMemoryHint)
        XCTAssertEqual(critical.reason, "thermal_critical")

        // Thermal serious pauses + sheds by default (pauseOnThermalSerious == true).
        let seriousPaused = defaultGovernor.evaluate(telemetry: nominalTelemetry(thermalState: .serious))
        XCTAssertEqual(seriousPaused.effectiveMode, .paused)
        XCTAssertEqual(seriousPaused.stageState, .paused)
        XCTAssertEqual(seriousPaused.maxParallel, 0)
        XCTAssertEqual(seriousPaused.ramCeilingMib, 0)
        XCTAssertTrue(seriousPaused.shedMemoryHint)
        XCTAssertEqual(seriousPaused.reason, "thermal_serious")

        // When pauseOnThermalSerious == false, thermal serious throttles full -> eco + drains + sheds memory.
        let throttlePolicy = EcoPolicy(pauseOnThermalSerious: false)
        let throttleGovernor = EcoGovernor(schedule: schedule, policy: throttlePolicy)
        let seriousThrottled = throttleGovernor.evaluate(telemetry: nominalTelemetry(thermalState: .serious))
        XCTAssertEqual(seriousThrottled.effectiveMode, .eco)
        XCTAssertEqual(seriousThrottled.stageState, .draining)
        XCTAssertEqual(seriousThrottled.maxParallel, throttlePolicy.ecoMaxParallel)
        XCTAssertEqual(seriousThrottled.ramCeilingMib, 22_937) // floor(65536 * 0.35)
        XCTAssertTrue(seriousThrottled.shedMemoryHint)
        XCTAssertEqual(seriousThrottled.reason, "thermal_serious_eco")

        // Thermal fair stays active in scheduled mode without shedding.
        let fair = defaultGovernor.evaluate(telemetry: nominalTelemetry(thermalState: .fair))
        XCTAssertEqual(fair.effectiveMode, .full)
        XCTAssertEqual(fair.stageState, .active)
        XCTAssertFalse(fair.shedMemoryHint)
        XCTAssertEqual(fair.reason, "window_active_full")
    }

    // MARK: - Power & Battery Guardrails

    func testBatteryDischargingPauseVsACPowerActive() {
        let schedule = ComputeWindowSchedule(windows: [], defaultMode: .full)
        let governor = EcoGovernor(schedule: schedule, policy: EcoPolicy())

        // On AC power -> active full.
        let ac = governor.evaluate(telemetry: nominalTelemetry(onACPower: true, batteryPercent: 45))
        XCTAssertEqual(ac.effectiveMode, .full)
        XCTAssertEqual(ac.stageState, .active)
        XCTAssertEqual(ac.maxParallel, 4)
        XCTAssertEqual(ac.ramCeilingMib, 49_152) // 65536 * 0.75
        XCTAssertFalse(ac.shedMemoryHint)
        XCTAssertEqual(ac.reason, "window_active_full")

        // Discharging on battery with default allowOnBattery == false -> paused.
        let discharging = governor.evaluate(telemetry: nominalTelemetry(onACPower: false, batteryPercent: 95))
        XCTAssertEqual(discharging.effectiveMode, .paused)
        XCTAssertEqual(discharging.stageState, .paused)
        XCTAssertEqual(discharging.maxParallel, 0)
        XCTAssertEqual(discharging.ramCeilingMib, 0)
        XCTAssertEqual(discharging.reason, "battery_discharging")

        // allowOnBattery == true respects minBatteryPercent floor.
        let batteryGovernor = EcoGovernor(
            schedule: schedule,
            policy: EcoPolicy(minBatteryPercent: 80, allowOnBattery: true)
        )
        let belowFloor = batteryGovernor.evaluate(telemetry: nominalTelemetry(onACPower: false, batteryPercent: 79))
        XCTAssertEqual(belowFloor.effectiveMode, .paused)
        XCTAssertEqual(belowFloor.stageState, .paused)
        XCTAssertEqual(belowFloor.reason, "battery_low")

        let atFloor = batteryGovernor.evaluate(telemetry: nominalTelemetry(onACPower: false, batteryPercent: 80))
        XCTAssertEqual(atFloor.effectiveMode, .full)
        XCTAssertEqual(atFloor.stageState, .active)
        XCTAssertEqual(atFloor.reason, "window_active_full")
    }

    // MARK: - Instant Owner-Activity Preemption

    func testInstantOwnerActivityPreemption() {
        let schedule = ComputeWindowSchedule(windows: [], defaultMode: .full)
        let governor = EcoGovernor(schedule: schedule, policy: EcoPolicy(ownerIdleThresholdSeconds: 120))

        // Idle at exact threshold (120s) -> full active.
        let idle = governor.evaluate(telemetry: nominalTelemetry(ownerActiveSecondsAgo: 120))
        XCTAssertEqual(idle.effectiveMode, .full)
        XCTAssertEqual(idle.stageState, .active)
        XCTAssertEqual(idle.maxParallel, 4)
        XCTAssertEqual(idle.ramCeilingMib, 49_152)
        XCTAssertFalse(idle.shedMemoryHint)
        XCTAssertEqual(idle.reason, "window_active_full")

        // Owner touches keyboard/mouse (0s ago) -> immediately drops to Eco, drains, and sheds memory.
        let touched = governor.evaluate(telemetry: nominalTelemetry(ownerActiveSecondsAgo: 0))
        XCTAssertEqual(touched.effectiveMode, .eco)
        XCTAssertEqual(touched.stageState, .draining)
        XCTAssertEqual(touched.maxParallel, 1)
        XCTAssertEqual(touched.ramCeilingMib, 22_937)
        XCTAssertTrue(touched.shedMemoryHint)
        XCTAssertEqual(touched.reason, "owner_active_eco")

        // Boundary 119s -> still preempted.
        let recentlyActive = governor.evaluate(telemetry: nominalTelemetry(ownerActiveSecondsAgo: 119))
        XCTAssertEqual(recentlyActive.effectiveMode, .eco)
        XCTAssertEqual(recentlyActive.stageState, .draining)
        XCTAssertTrue(recentlyActive.shedMemoryHint)
        XCTAssertEqual(recentlyActive.reason, "owner_active_eco")
    }

    // MARK: - Memory Pressure Shedding & RAM Ceiling Clamping

    func testMemoryPressureSheddingAndRamCeilingClamping() {
        let schedule = ComputeWindowSchedule(windows: [], defaultMode: .full)
        let governor = EcoGovernor(schedule: schedule, policy: EcoPolicy())

        // Warn with constrained free memory (4096 MiB < eco ceiling 22937 MiB) clamps RAM ceiling & sheds.
        let warnConstrained = governor.evaluate(
            telemetry: nominalTelemetry(freeMemoryMib: 4_096, totalMemoryMib: 65_536, memoryPressure: .warn)
        )
        XCTAssertEqual(warnConstrained.effectiveMode, .eco)
        XCTAssertEqual(warnConstrained.stageState, .draining)
        XCTAssertEqual(warnConstrained.maxParallel, 1)
        XCTAssertEqual(warnConstrained.ramCeilingMib, 4_096)
        XCTAssertTrue(warnConstrained.shedMemoryHint)
        XCTAssertEqual(warnConstrained.reason, "memory_pressure_shed")

        // Warn with free memory above eco ceiling still caps at eco ceiling and sheds.
        let warnHeadroom = governor.evaluate(
            telemetry: nominalTelemetry(freeMemoryMib: 40_000, totalMemoryMib: 65_536, memoryPressure: .warn)
        )
        XCTAssertEqual(warnHeadroom.effectiveMode, .eco)
        XCTAssertEqual(warnHeadroom.stageState, .draining)
        XCTAssertEqual(warnHeadroom.ramCeilingMib, 22_937)
        XCTAssertTrue(warnHeadroom.shedMemoryHint)
        XCTAssertEqual(warnHeadroom.reason, "memory_pressure_shed")

        // Critical memory pressure pauses completely and sheds.
        let critical = governor.evaluate(
            telemetry: nominalTelemetry(freeMemoryMib: 512, totalMemoryMib: 65_536, memoryPressure: .critical)
        )
        XCTAssertEqual(critical.effectiveMode, .paused)
        XCTAssertEqual(critical.stageState, .paused)
        XCTAssertEqual(critical.maxParallel, 0)
        XCTAssertEqual(critical.ramCeilingMib, 0)
        XCTAssertTrue(critical.shedMemoryHint)
        XCTAssertEqual(critical.reason, "memory_pressure_critical")

        // Out-of-bounds policy fractions safely clamp to [0, 1] and eco <= full.
        let clampedPolicy = EcoPolicy(
            ecoRamCeilingFraction: 1.5,
            fullRamCeilingFraction: 1.2,
            ecoMaxParallel: 10,
            fullMaxParallel: 2
        )
        XCTAssertEqual(clampedPolicy.fullRamCeilingFraction, 1.0)
        XCTAssertEqual(clampedPolicy.ecoRamCeilingFraction, 1.0)
        XCTAssertEqual(clampedPolicy.ecoMaxParallel, 2)
        XCTAssertEqual(clampedPolicy.fullMaxParallel, 2)

        let clampedGov = EcoGovernor(schedule: schedule, policy: clampedPolicy)
        let dir = clampedGov.evaluate(telemetry: nominalTelemetry(totalMemoryMib: 16_384))
        XCTAssertLessThanOrEqual(dir.ramCeilingMib, 16_384)
    }

    // MARK: - Governor Scheduled Pre-Close Drain Directive

    func testGovernorEmitsWindowDrainingDirective() throws {
        let window = try ComputeWindow(
            days: [.fri],
            startTime: "22:00",
            endTime: "06:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let governor = EcoGovernor(schedule: ComputeWindowSchedule(windows: [window]))

        let drainingDate = utcDate(year: 2026, month: 6, day: 20, hour: 5, minute: 58, second: 30)
        let directive = governor.evaluate(telemetry: nominalTelemetry(), at: drainingDate)
        XCTAssertEqual(directive.effectiveMode, .full)
        XCTAssertEqual(directive.stageState, .draining)
        XCTAssertEqual(directive.maxParallel, 4)
        XCTAssertEqual(directive.ramCeilingMib, 49_152)
        XCTAssertFalse(directive.shedMemoryHint)
        XCTAssertEqual(directive.reason, "window_draining")

        let closedDate = utcDate(year: 2026, month: 6, day: 20, hour: 6, minute: 0, second: 0)
        let paused = governor.evaluate(telemetry: nominalTelemetry(), at: closedDate)
        XCTAssertEqual(paused.effectiveMode, .paused)
        XCTAssertEqual(paused.stageState, .paused)
        XCTAssertEqual(paused.maxParallel, 0)
        XCTAssertEqual(paused.ramCeilingMib, 0)
        XCTAssertEqual(paused.reason, "window_paused")
    }

    // MARK: - Preflight Notice & Privacy Hygiene

    func testPreflightNoticePrivacyBoundariesAndZeroIdentifiers() throws {
        let notice = PreflightNotice.standard
        XCTAssertTrue(notice.vpnRecommended)
        XCTAssertTrue(notice.dedicatedVlanRecommended)
        XCTAssertTrue(notice.noPersonalDataOnHost)
        XCTAssertTrue(notice.unixSocketMode0600)
        XCTAssertTrue(notice.zeroLogVerified)

        // Exact privacy boundary must clearly communicate disk/IP scope and non-TEE hardware reality in one sentence.
        let boundary = notice.exactPrivacyBoundary
        XCTAssertTrue(boundary.contains("disk logging"))
        XCTAssertTrue(boundary.contains("IP"))
        XCTAssertTrue(boundary.contains("VPN/VLAN"))
        XCTAssertTrue(boundary.contains("NOT hardware memory encryption"))
        XCTAssertTrue(boundary.contains("Confidential Computing TEEs"))
        // Single sentence check: ends with a period and contains no internal sentence break.
        XCTAssertTrue(boundary.hasSuffix("."))
        XCTAssertFalse(boundary.dropLast().contains(". "))

        let text = notice.formattedText()
        let json = try notice.formattedJSON()

        // Round-trip JSON fidelity.
        let decoded = try JSONDecoder().decode(PreflightNotice.self, from: Data(json.utf8))
        XCTAssertEqual(decoded, notice)

        // Ensure zero hostnames, usernames, UUIDs, or serial identifiers appear in either output.
        let hostName = ProcessInfo.processInfo.hostName
        let userName = NSUserName()
        let uuidRegex = try NSRegularExpression(
            pattern: "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
        )

        for rendered in [text, json] {
            if !hostName.isEmpty {
                XCTAssertFalse(rendered.localizedCaseInsensitiveContains(hostName))
            }
            if !userName.isEmpty && userName.count >= 4 {
                XCTAssertFalse(rendered.contains(userName))
            }
            XCTAssertFalse(rendered.localizedCaseInsensitiveContains("serial"))
            XCTAssertFalse(rendered.localizedCaseInsensitiveContains("uuid"))
            let fullRange = NSRange(rendered.startIndex..<rendered.endIndex, in: rendered)
            XCTAssertNil(uuidRegex.firstMatch(in: rendered, range: fullRange))
        }
    }

    func testLiveSystemTelemetryReaderProducesSaneAnonymousTelemetry() throws {
        let telemetry = SystemTelemetryReader().read()
        XCTAssertGreaterThan(telemetry.totalMemoryMib, 0)
        XCTAssertLessThanOrEqual(telemetry.freeMemoryMib, telemetry.totalMemoryMib)
        XCTAssertGreaterThanOrEqual(telemetry.ownerActiveSecondsAgo, 0)
        if let pct = telemetry.batteryPercent {
            XCTAssertTrue((0...100).contains(pct))
        }

        let json = String(decoding: try JSONEncoder().encode(telemetry), as: UTF8.self)
        let hostName = ProcessInfo.processInfo.hostName
        if !hostName.isEmpty {
            XCTAssertFalse(json.localizedCaseInsensitiveContains(hostName))
        }
    }

    func testDSTSpringForwardOvernightWindowAmericaLosAngeles() throws {
        // US DST springs forward on Sunday 2026-03-08 at 02:00 PST -> 03:00 PDT (UTC-7).
        // Saturday 2026-03-07 22:00 PST = Sunday 2026-03-08 06:00 UTC.
        // Sunday 2026-03-08 06:00 PDT = Sunday 2026-03-08 13:00 UTC (7 real hours later, not 8).
        let window = try ComputeWindow(
            days: [.sat],
            startTime: "22:00",
            endTime: "06:00",
            mode: .full,
            timeZoneIdentifier: "America/Los_Angeles",
            drainLeadSeconds: 120
        )
        let schedule = ComputeWindowSchedule(windows: [window])

        let open = schedule.evaluate(at: utcDate(year: 2026, month: 3, day: 8, hour: 6, minute: 0, second: 0))
        XCTAssertEqual(open.mode, .full)
        XCTAssertEqual(open.stageState, .active)

        let drainStart = schedule.evaluate(at: utcDate(year: 2026, month: 3, day: 8, hour: 12, minute: 58, second: 0))
        XCTAssertEqual(drainStart.mode, .full)
        XCTAssertEqual(drainStart.stageState, .draining)
        XCTAssertEqual(drainStart.secondsUntilTransition, 120)

        let closed = schedule.evaluate(at: utcDate(year: 2026, month: 3, day: 8, hour: 13, minute: 0, second: 0))
        XCTAssertEqual(closed.mode, .paused)
        XCTAssertEqual(closed.stageState, .paused)
    }

    func testZeroDrainLeadAndLocalTimeZone() throws {
        let noDrain = try ComputeWindow(
            days: [.mon],
            startTime: "09:00",
            endTime: "10:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 0
        )
        let schedule = ComputeWindowSchedule(windows: [noDrain])

        let oneSecBeforeEnd = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 9, minute: 59, second: 59))
        XCTAssertEqual(oneSecBeforeEnd.mode, .full)
        XCTAssertEqual(oneSecBeforeEnd.stageState, .active)
        XCTAssertEqual(oneSecBeforeEnd.secondsUntilTransition, 1)

        let localWindow = try ComputeWindow(
            days: DayOfWeek.allCases,
            startTime: "00:00",
            endTime: "23:59",
            mode: .eco,
            timeZoneIdentifier: "local"
        )
        XCTAssertEqual(localWindow.resolvedTimeZone(), TimeZone.current)
    }

    func testZeroFreeMemoryWarnYieldsZeroParallel() {
        let schedule = ComputeWindowSchedule(windows: [], defaultMode: .full)
        let governor = EcoGovernor(schedule: schedule)
        let directive = governor.evaluate(
            telemetry: nominalTelemetry(freeMemoryMib: 0, totalMemoryMib: 32_768, memoryPressure: .warn)
        )
        XCTAssertEqual(directive.effectiveMode, .paused)
        XCTAssertEqual(directive.stageState, .paused)
        XCTAssertEqual(directive.ramCeilingMib, 0)
        XCTAssertEqual(directive.maxParallel, 0)
        XCTAssertTrue(directive.shedMemoryHint)
        XCTAssertEqual(directive.reason, "memory_pressure_shed")
    }

    // MARK: - Swarm Alignment, Policy Clamping, Multi-Rule Drain Lead & 24h Full-Day Windows

    func testScheduleJSONTimezoneKeyLowercaseUTCAndEuropeLondon() throws {
        let json = """
        {
          "defaultMode": "paused",
          "windows": [
            {
              "days": [1],
              "start": "09:00",
              "end": "17:00",
              "mode": "full",
              "timezone": "utc",
              "drainLeadSeconds": 120
            },
            {
              "days": ["tue"],
              "start": "09:00",
              "end": "10:00",
              "mode": "eco",
              "timezone": "Europe/London",
              "drainLeadSeconds": 60
            },
            {
              "days": ["wed"],
              "start": "08:00",
              "end": "09:00",
              "mode": "eco",
              "timezone": "UTC"
            }
          ]
        }
        """
        let schedule = try JSONDecoder().decode(ComputeWindowSchedule.self, from: Data(json.utf8))
        XCTAssertEqual(schedule.windows.count, 3)
        XCTAssertEqual(schedule.windows[0].resolvedTimeZone().secondsFromGMT(), 0)
        XCTAssertEqual(schedule.windows[1].resolvedTimeZone(), TimeZone(identifier: "Europe/London"))
        XCTAssertEqual(schedule.windows[2].resolvedTimeZone().secondsFromGMT(), 0)

        // Monday 2026-06-15 10:00 UTC -> active via lowercase "utc" window.
        let monActive = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 10, minute: 0))
        XCTAssertEqual(monActive.mode, .full)
        XCTAssertEqual(monActive.stageState, .active)

        // Tuesday 2026-06-16 in Europe/London is BST (UTC+1): 09:00 BST == 08:00 UTC.
        let londonBefore = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 16, hour: 7, minute: 59, second: 59))
        XCTAssertEqual(londonBefore.mode, .paused)

        let londonStart = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 16, hour: 8, minute: 0, second: 0))
        XCTAssertEqual(londonStart.mode, .eco)
        XCTAssertEqual(londonStart.stageState, .active)
        XCTAssertEqual(londonStart.activeWindowIndex, 1)

        let londonEnd = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 16, hour: 9, minute: 0, second: 0))
        XCTAssertEqual(londonEnd.mode, .paused)
    }

    func testEcoPolicyJSONDecodingClampsOutOfRangeValues() throws {
        let highJSON = """
        {
          "ecoRamCeilingFraction": 2.5,
          "fullRamCeilingFraction": 1.4,
          "ecoMaxParallel": 99,
          "fullMaxParallel": 3,
          "minBatteryPercent": 150,
          "allowOnBattery": true,
          "ownerIdleThresholdSeconds": -45.5,
          "pauseOnThermalSerious": false
        }
        """
        let clampedHigh = try JSONDecoder().decode(EcoPolicy.self, from: Data(highJSON.utf8))
        XCTAssertEqual(clampedHigh.fullRamCeilingFraction, 1.0)
        XCTAssertEqual(clampedHigh.ecoRamCeilingFraction, 1.0)
        XCTAssertEqual(clampedHigh.fullMaxParallel, 3)
        XCTAssertEqual(clampedHigh.ecoMaxParallel, 3)
        XCTAssertEqual(clampedHigh.minBatteryPercent, 100)
        XCTAssertTrue(clampedHigh.allowOnBattery)
        XCTAssertEqual(clampedHigh.ownerIdleThresholdSeconds, 120.0)
        XCTAssertFalse(clampedHigh.pauseOnThermalSerious)

        let lowJSON = """
        {
          "ecoRamCeilingFraction": -0.25,
          "fullRamCeilingFraction": 0.5,
          "ecoMaxParallel": -4,
          "fullMaxParallel": -1,
          "minBatteryPercent": -10,
          "ownerIdleThresholdSeconds": -1
        }
        """
        let clampedLow = try JSONDecoder().decode(EcoPolicy.self, from: Data(lowJSON.utf8))
        XCTAssertEqual(clampedLow.ecoRamCeilingFraction, 0.0)
        XCTAssertEqual(clampedLow.fullRamCeilingFraction, 0.5)
        XCTAssertEqual(clampedLow.ecoMaxParallel, 0)
        XCTAssertEqual(clampedLow.fullMaxParallel, 0)
        XCTAssertEqual(clampedLow.minBatteryPercent, 80)
        XCTAssertEqual(clampedLow.ownerIdleThresholdSeconds, 120.0)

        // Partial JSON ensures ecoRamCeilingFraction clamps to default fullRamCeilingFraction (0.75).
        let partialJSON = """
        {"ecoRamCeilingFraction": 0.95}
        """
        let clampedPartial = try JSONDecoder().decode(EcoPolicy.self, from: Data(partialJSON.utf8))
        XCTAssertEqual(clampedPartial.fullRamCeilingFraction, 0.75)
        XCTAssertEqual(clampedPartial.ecoRamCeilingFraction, 0.75)
    }

    func testMultiRuleDrainLeadSingleAndCascadingTransitions() throws {
        // 1. full (lead 0s) [07:00, 09:00) -> paused (lead 120s) [09:00, 10:00).
        let fullZeroLead = try ComputeWindow(
            days: [.mon],
            startTime: "07:00",
            endTime: "09:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 0
        )
        let pausedLead120 = try ComputeWindow(
            days: [.mon],
            startTime: "09:00",
            endTime: "10:00",
            mode: .paused,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let directSchedule = ComputeWindowSchedule(windows: [fullZeroLead, pausedLead120])

        let beforeDirectDrain = directSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 8, minute: 57, second: 59))
        XCTAssertEqual(beforeDirectDrain.mode, .full)
        XCTAssertEqual(beforeDirectDrain.stageState, .active)
        XCTAssertEqual(beforeDirectDrain.secondsUntilTransition, 1)

        let atDirectDrain = directSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 8, minute: 58, second: 0))
        XCTAssertEqual(atDirectDrain.mode, .full)
        XCTAssertEqual(atDirectDrain.stageState, .draining)
        XCTAssertEqual(atDirectDrain.secondsUntilTransition, 120)

        let atDirectPause = directSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 9, minute: 0, second: 0))
        XCTAssertEqual(atDirectPause.mode, .paused)
        XCTAssertEqual(atDirectPause.stageState, .paused)

        // 2. Cascading: full (0s) [07:00, 08:00) -> eco (30s) [08:00, 08:01) -> paused (120s) [08:01, 09:00).
        let fullBeforeEco = try ComputeWindow(
            days: [.mon],
            startTime: "07:00",
            endTime: "08:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 0
        )
        let briefEco = try ComputeWindow(
            days: [.mon],
            startTime: "08:00",
            endTime: "08:01",
            mode: .eco,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 30
        )
        let pausedAfterEco = try ComputeWindow(
            days: [.mon],
            startTime: "08:01",
            endTime: "09:00",
            mode: .paused,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let cascadeSchedule = ComputeWindowSchedule(windows: [fullBeforeEco, briefEco, pausedAfterEco])

        // 07:58:59 -> active, 1s until 07:59:00 when 120s lead for 08:01 paused begins.
        let cascadePreDrain = cascadeSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 7, minute: 58, second: 59))
        XCTAssertEqual(cascadePreDrain.mode, .full)
        XCTAssertEqual(cascadePreDrain.stageState, .active)
        XCTAssertEqual(cascadePreDrain.secondsUntilTransition, 1)

        // 07:59:20 -> MUST already be STAGE_DRAINING (100s <= 120s before 08:01 paused),
        // even though the nearer 08:00 eco transition only has a 30s lead!
        let cascadeAt075920 = cascadeSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 7, minute: 59, second: 20))
        XCTAssertEqual(cascadeAt075920.mode, .full)
        XCTAssertEqual(cascadeAt075920.stageState, .draining)
        XCTAssertEqual(cascadeAt075920.stageState.rawValue, "STAGE_DRAINING")
        XCTAssertEqual(cascadeAt075920.secondsUntilTransition, 40)

        // 08:00:00 -> now in eco, still draining (60s <= 120s before 08:01 paused).
        let cascadeAt0800 = cascadeSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 8, minute: 0, second: 0))
        XCTAssertEqual(cascadeAt0800.mode, .eco)
        XCTAssertEqual(cascadeAt0800.stageState, .draining)
        XCTAssertEqual(cascadeAt0800.secondsUntilTransition, 60)

        // 08:01:00 -> paused.
        let cascadeAt0801 = cascadeSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 8, minute: 1, second: 0))
        XCTAssertEqual(cascadeAt0801.mode, .paused)
        XCTAssertEqual(cascadeAt0801.stageState, .paused)
    }

    func testFullDay24HourWindow() throws {
        // Single-day 24h window: Monday 00:00 -> 00:00 spans [Mon 00:00, Tue 00:00).
        let mondayFullDay = try ComputeWindow(
            days: [.mon],
            startTime: "00:00",
            endTime: "00:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        XCTAssertTrue(mondayFullDay.isFullDay)
        XCTAssertFalse(mondayFullDay.wrapsOvernight)
        let mondaySchedule = ComputeWindowSchedule(windows: [mondayFullDay])

        let sunBefore = mondaySchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 14, hour: 23, minute: 59, second: 59))
        XCTAssertEqual(sunBefore.mode, .paused)
        XCTAssertEqual(sunBefore.secondsUntilTransition, 1)

        let monStart = mondaySchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 0, minute: 0, second: 0))
        XCTAssertEqual(monStart.mode, .full)
        XCTAssertEqual(monStart.stageState, .active)
        XCTAssertEqual(monStart.secondsUntilTransition, 86_280)

        let monNoon = mondaySchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 12, minute: 0, second: 0))
        XCTAssertEqual(monNoon.mode, .full)
        XCTAssertEqual(monNoon.stageState, .active)

        let monDrain = mondaySchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 23, minute: 58, second: 0))
        XCTAssertEqual(monDrain.mode, .full)
        XCTAssertEqual(monDrain.stageState, .draining)
        XCTAssertEqual(monDrain.secondsUntilTransition, 120)

        let tueClosed = mondaySchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 16, hour: 0, minute: 0, second: 0))
        XCTAssertEqual(tueClosed.mode, .paused)
        XCTAssertEqual(tueClosed.stageState, .paused)

        // All-days 24/7 window: 00:00 -> 00:00 every day stays active continuously with no transitions.
        let alwaysFull = try ComputeWindow(
            days: DayOfWeek.allCases,
            startTime: "00:00",
            endTime: "00:00",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 120
        )
        let alwaysSchedule = ComputeWindowSchedule(windows: [alwaysFull])
        let lateNight = alwaysSchedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 23, minute: 59, second: 0))
        XCTAssertEqual(lateNight.mode, .full)
        XCTAssertEqual(lateNight.stageState, .active)
        XCTAssertNil(lateNight.secondsUntilTransition)
    }
}
