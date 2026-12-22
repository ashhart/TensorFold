// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation
import XCTest
@testable import TensorFoldEco

final class EcoParityAndFailClosedTests: XCTestCase {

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
        ownerActiveSecondsAgo: TimeInterval = 600,
        freeMemoryMib: UInt64 = 48_000,
        totalMemoryMib: UInt64 = 65_536,
        onACPower: Bool = true,
        batteryPercent: Int? = nil
    ) -> HostTelemetry {
        HostTelemetry(
            thermalState: .nominal,
            onACPower: onACPower,
            batteryPercent: batteryPercent,
            ownerActiveSecondsAgo: ownerActiveSecondsAgo,
            freeMemoryMib: freeMemoryMib,
            totalMemoryMib: totalMemoryMib,
            memoryPressure: .normal
        )
    }

    // MARK: - P1-8: Exact TS/Swift Multi-Step Drain Parity

    func testMultiStepEcoToFullToPausedIncludesCurrentDrainLead() throws {
        // eco(00:00-01:00 lead=600) -> full(01:00-01:02 lead=60) -> paused (defaultMode)
        let eco = try ComputeWindow(
            days: [.mon],
            startTime: "00:00",
            endTime: "01:00",
            mode: .eco,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 600
        )
        let briefFull = try ComputeWindow(
            days: [.mon],
            startTime: "01:00",
            endTime: "01:02",
            mode: .full,
            timeZoneIdentifier: "UTC",
            drainLeadSeconds: 60
        )
        let schedule = ComputeWindowSchedule(windows: [eco, briefFull], defaultMode: .paused)

        // 2026-06-15 is Monday.
        // At 00:51:59Z -> 601s before 01:02Z paused -> still active, 1s until drain start.
        let beforeDrain = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 0, minute: 51, second: 59))
        XCTAssertEqual(beforeDrain.mode, .eco)
        XCTAssertEqual(beforeDrain.stageState, .active)
        XCTAssertEqual(beforeDrain.secondsUntilTransition, 1)

        // At 00:52:00Z -> exact 600s before 01:02Z paused -> draining.
        let exactDrainStart = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 0, minute: 52, second: 0))
        XCTAssertEqual(exactDrainStart.mode, .eco)
        XCTAssertEqual(exactDrainStart.stageState, .draining)
        XCTAssertEqual(exactDrainStart.secondsUntilTransition, 480)

        // At 00:55:00Z -> 420s <= max(600, 60, 0) before 01:02Z paused -> MUST be draining!
        let at0055 = schedule.evaluate(at: utcDate(year: 2026, month: 6, day: 15, hour: 0, minute: 55, second: 0))
        XCTAssertEqual(at0055.mode, .eco)
        XCTAssertEqual(at0055.stageState, .draining)
        XCTAssertEqual(at0055.stageState.rawValue, "STAGE_DRAINING")
        XCTAssertEqual(at0055.secondsUntilTransition, 300)
    }

    // MARK: - P1-8: Canonical JSON Round-Trip & Case-Insensitive IANA Timezones

    func testComputeWindowCanonicalJSONAndCaseInsensitiveIANA() throws {
        let window = try ComputeWindow(
            days: [.mon, .fri],
            startTime: "22:00",
            endTime: "06:00",
            mode: .full,
            timeZoneIdentifier: "america/new_york",
            drainLeadSeconds: 180
        )
        XCTAssertEqual(window.timeZoneIdentifier, "America/New_York")
        XCTAssertEqual(window.resolvedTimeZone(), TimeZone(identifier: "America/New_York"))

        let encoded = try JSONEncoder().encode(window)
        let rawObj = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(rawObj["start"] as? String, "22:00")
        XCTAssertEqual(rawObj["end"] as? String, "06:00")
        XCTAssertEqual(rawObj["timezone"] as? String, "America/New_York")
        XCTAssertEqual(rawObj["mode"] as? String, "full")
        XCTAssertEqual(rawObj["drainLeadSeconds"] as? Int, 180)
        XCTAssertNil(rawObj["startMinute"])
        XCTAssertNil(rawObj["endMinute"])
        XCTAssertNil(rawObj["timeZoneIdentifier"])
        XCTAssertNil(rawObj["timeZone"])

        let roundTripped = try JSONDecoder().decode(ComputeWindow.self, from: encoded)
        XCTAssertEqual(roundTripped, window)

        // Canonical JSON with lowercase IANA identifier normalizes on decode.
        let lowerJSON = """
        {"days":[1],"start":"09:00","end":"17:00","mode":"eco","timezone":"america/new_york","drainLeadSeconds":120}
        """
        let decodedLower = try JSONDecoder().decode(ComputeWindow.self, from: Data(lowerJSON.utf8))
        XCTAssertEqual(decodedLower.timeZoneIdentifier, "America/New_York")

        // Backwards-compatible legacy JSON with startMinute/endMinute/timeZoneIdentifier still decodes.
        let legacyJSON = """
        {"days":[2],"startMinute":540,"endMinute":1020,"mode":"eco","timeZoneIdentifier":"europe/london","drainLeadSeconds":90}
        """
        let decodedLegacy = try JSONDecoder().decode(ComputeWindow.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decodedLegacy.startMinute, 540)
        XCTAssertEqual(decodedLegacy.endMinute, 1020)
        XCTAssertEqual(decodedLegacy.timeZoneIdentifier, "Europe/London")

        // Unknown / malformed timezone identifiers fail closed.
        for badTz in ["", "mars/olympus", "America/New York", "UTC\n", "america/not_a_city"] {
            XCTAssertThrowsError(
                try ComputeWindow(days: [.mon], startTime: "09:00", endTime: "10:00", mode: .eco, timeZoneIdentifier: badTz),
                "Expected invalidTimeZone for '\(badTz)'"
            )
        }
    }

    // MARK: - P2-18: Fail-Closed Zero Capacity & NaN Policy Guardrails

    func testZeroMaxParallelAndZeroTotalMemoryFailClosedToPaused() {
        let ecoSchedule = ComputeWindowSchedule(windows: [], defaultMode: .eco)
        let fullSchedule = ComputeWindowSchedule(windows: [], defaultMode: .full)

        // ecoMaxParallel == 0 in eco window MUST fail closed to paused (never STAGE_ACTIVE).
        let zeroEcoGov = EcoGovernor(schedule: ecoSchedule, policy: EcoPolicy(ecoMaxParallel: 0))
        let zeroEcoDir = zeroEcoGov.evaluate(telemetry: nominalTelemetry())
        XCTAssertEqual(zeroEcoDir.effectiveMode, .paused)
        XCTAssertEqual(zeroEcoDir.stageState, .paused)
        XCTAssertEqual(zeroEcoDir.stageState.rawValue, "STAGE_PAUSED")
        XCTAssertEqual(zeroEcoDir.maxParallel, 0)
        XCTAssertEqual(zeroEcoDir.ramCeilingMib, 0)
        XCTAssertTrue(zeroEcoDir.shedMemoryHint)

        // ecoMaxParallel == 0 during owner preemption in full window MUST fail closed to paused.
        let zeroEcoFullGov = EcoGovernor(schedule: fullSchedule, policy: EcoPolicy(ecoMaxParallel: 0))
        let ownerPreempted = zeroEcoFullGov.evaluate(telemetry: nominalTelemetry(ownerActiveSecondsAgo: 1))
        XCTAssertEqual(ownerPreempted.effectiveMode, .paused)
        XCTAssertEqual(ownerPreempted.stageState, .paused)
        XCTAssertEqual(ownerPreempted.maxParallel, 0)
        XCTAssertEqual(ownerPreempted.ramCeilingMib, 0)
        XCTAssertTrue(ownerPreempted.shedMemoryHint)

        // totalMemoryMib == 0 MUST fail closed to paused (never STAGE_ACTIVE).
        let defaultGov = EcoGovernor(schedule: fullSchedule, policy: EcoPolicy())
        let zeroMemDir = defaultGov.evaluate(telemetry: nominalTelemetry(freeMemoryMib: 0, totalMemoryMib: 0))
        XCTAssertEqual(zeroMemDir.effectiveMode, .paused)
        XCTAssertEqual(zeroMemDir.stageState, .paused)
        XCTAssertEqual(zeroMemDir.stageState.rawValue, "STAGE_PAUSED")
        XCTAssertEqual(zeroMemDir.maxParallel, 0)
        XCTAssertEqual(zeroMemDir.ramCeilingMib, 0)
        XCTAssertTrue(zeroMemDir.shedMemoryHint)

        // ramCeilingMib == 0 via zero fraction MUST fail closed to paused.
        let zeroFracGov = EcoGovernor(schedule: ecoSchedule, policy: EcoPolicy(ecoRamCeilingFraction: 0.0))
        let zeroFracDir = zeroFracGov.evaluate(telemetry: nominalTelemetry())
        XCTAssertEqual(zeroFracDir.effectiveMode, .paused)
        XCTAssertEqual(zeroFracDir.stageState, .paused)
        XCTAssertEqual(zeroFracDir.maxParallel, 0)
        XCTAssertEqual(zeroFracDir.ramCeilingMib, 0)
        XCTAssertTrue(zeroFracDir.shedMemoryHint)
    }

    func testNaNAndNegativeEcoPolicyGuardrailsFailClosedSafely() {
        let schedule = ComputeWindowSchedule(windows: [], defaultMode: .full)

        // NaN ownerIdleThresholdSeconds MUST fallback to 120.0 and still preempt when owner was active 1s ago!
        let nanOwnerPolicy = EcoPolicy(ownerIdleThresholdSeconds: .nan)
        XCTAssertEqual(nanOwnerPolicy.ownerIdleThresholdSeconds, 120.0)
        let nanOwnerGov = EcoGovernor(schedule: schedule, policy: nanOwnerPolicy)
        let preempted = nanOwnerGov.evaluate(telemetry: nominalTelemetry(ownerActiveSecondsAgo: 1))
        XCTAssertEqual(preempted.effectiveMode, .eco)
        XCTAssertEqual(preempted.stageState, .draining)
        XCTAssertTrue(preempted.shedMemoryHint)
        XCTAssertEqual(preempted.reason, "owner_active_eco")

        // Negative and infinite ownerIdleThresholdSeconds also fallback to 120.0.
        XCTAssertEqual(EcoPolicy(ownerIdleThresholdSeconds: -5).ownerIdleThresholdSeconds, 120.0)
        XCTAssertEqual(EcoPolicy(ownerIdleThresholdSeconds: .infinity).ownerIdleThresholdSeconds, 120.0)
        XCTAssertEqual(EcoPolicy(ownerIdleThresholdSeconds: -.infinity).ownerIdleThresholdSeconds, 120.0)
        // Explicit finite 0.0 remains 0.0.
        XCTAssertEqual(EcoPolicy(ownerIdleThresholdSeconds: 0.0).ownerIdleThresholdSeconds, 0.0)

        // NaN / infinite RAM fractions fail closed (0.0 -> governor pauses).
        let nanRamPolicy = EcoPolicy(ecoRamCeilingFraction: .nan, fullRamCeilingFraction: .nan)
        XCTAssertEqual(nanRamPolicy.ecoRamCeilingFraction, 0.0)
        XCTAssertEqual(nanRamPolicy.fullRamCeilingFraction, 0.0)
        let nanRamDir = EcoGovernor(schedule: schedule, policy: nanRamPolicy).evaluate(telemetry: nominalTelemetry())
        XCTAssertEqual(nanRamDir.effectiveMode, .paused)
        XCTAssertEqual(nanRamDir.stageState, .paused)

        let infRamPolicy = EcoPolicy(ecoRamCeilingFraction: .infinity, fullRamCeilingFraction: .infinity)
        XCTAssertEqual(infRamPolicy.ecoRamCeilingFraction, 0.0)
        XCTAssertEqual(infRamPolicy.fullRamCeilingFraction, 0.0)

        // Negative minBatteryPercent fails closed to safe default (80), not 0!
        let negBatteryPolicy = EcoPolicy(minBatteryPercent: -10, allowOnBattery: true)
        XCTAssertEqual(negBatteryPolicy.minBatteryPercent, 80)
        let batteryDir = EcoGovernor(schedule: schedule, policy: negBatteryPolicy)
            .evaluate(telemetry: nominalTelemetry(onACPower: false, batteryPercent: 50))
        XCTAssertEqual(batteryDir.effectiveMode, .paused)
        XCTAssertEqual(batteryDir.stageState, .paused)
        XCTAssertEqual(batteryDir.reason, "battery_low")
    }
}
