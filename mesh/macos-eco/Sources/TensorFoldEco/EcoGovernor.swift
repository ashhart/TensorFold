// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation

/// Deterministic Apple Silicon Eco Mode governor combining scheduled compute windows,
/// thermal/power/memory policy guardrails, and instant owner-activity preemption.
public struct EcoGovernor: Sendable, Equatable {
    public let schedule: ComputeWindowSchedule
    public let policy: EcoPolicy

    public init(
        schedule: ComputeWindowSchedule,
        policy: EcoPolicy = EcoPolicy()
    ) {
        self.schedule = schedule
        self.policy = policy
    }

    /// Evaluates the schedule and policy against injected `HostTelemetry` at `date`.
    public func evaluate(telemetry: HostTelemetry, at date: Date = Date()) -> EcoDirective {
        let windowEval = schedule.evaluate(at: date)
        let fullCeiling = Self.ceilingMib(
            totalMib: telemetry.totalMemoryMib,
            fraction: policy.fullRamCeilingFraction
        )
        let ecoCeiling = min(
            fullCeiling,
            Self.ceilingMib(
                totalMib: telemetry.totalMemoryMib,
                fraction: policy.ecoRamCeilingFraction
            )
        )

        // 1. Hard thermal cutoff: pause immediately and hint MADV_DONTNEED memory shedding.
        if telemetry.thermalState == .critical {
            return Self.pausedDirective(reason: "thermal_critical", shedMemoryHint: true)
        }

        // 2. Hard memory pressure cutoff: pause immediately and shed resident caches.
        if telemetry.memoryPressure == .critical {
            return Self.pausedDirective(reason: "memory_pressure_critical", shedMemoryHint: true)
        }

        // 3. Thermal serious policy cutoff (silent-fan default pauses immediately).
        if telemetry.thermalState == .serious && policy.pauseOnThermalSerious {
            return Self.pausedDirective(reason: "thermal_serious", shedMemoryHint: true)
        }

        // 4. Fail closed if host total memory telemetry is unavailable / zero.
        if telemetry.totalMemoryMib == 0 {
            return Self.pausedDirective(reason: "memory_telemetry_unavailable", shedMemoryHint: true)
        }

        let pressureOrThermalShed = telemetry.memoryPressure != .normal
            || telemetry.thermalState == .serious

        // 5. Outside active compute window or explicit paused window.
        if windowEval.mode == .paused {
            return Self.pausedDirective(reason: "window_paused", shedMemoryHint: pressureOrThermalShed)
        }

        // 6. Power source guardrails (pause on battery discharging unless explicitly allowed above floor).
        if !telemetry.onACPower {
            if !policy.allowOnBattery {
                return Self.pausedDirective(reason: "battery_discharging", shedMemoryHint: pressureOrThermalShed)
            }
            guard let pct = telemetry.batteryPercent else {
                return Self.pausedDirective(reason: "battery_discharging", shedMemoryHint: pressureOrThermalShed)
            }
            if pct < policy.minBatteryPercent {
                return Self.pausedDirective(reason: "battery_low", shedMemoryHint: pressureOrThermalShed)
            }
        }

        // 7. Active-window degradations: memory pressure warn, thermal serious throttle, owner preemption.
        let memoryWarn = telemetry.memoryPressure == .warn
        let thermalSeriousThrottle = telemetry.thermalState == .serious
        let ownerActive = telemetry.ownerActiveSecondsAgo < policy.ownerIdleThresholdSeconds

        if memoryWarn || thermalSeriousThrottle || ownerActive {
            let clampedFree = min(telemetry.freeMemoryMib, telemetry.totalMemoryMib)
            let targetCeiling: UInt64 = memoryWarn ? min(ecoCeiling, clampedFree) : ecoCeiling
            let targetParallel = targetCeiling == 0 ? 0 : policy.ecoMaxParallel

            if targetParallel <= 0 || targetCeiling == 0 {
                let failClosedReason = memoryWarn ? "memory_pressure_shed" : "insufficient_capacity"
                return Self.pausedDirective(reason: failClosedReason, shedMemoryHint: true)
            }

            let steppingDown = windowEval.mode == .full
                || windowEval.stageState == .draining
                || (memoryWarn && clampedFree < ecoCeiling)
            let stageState: StageState = steppingDown ? .draining : .active

            let reason: String
            if memoryWarn {
                reason = "memory_pressure_shed"
            } else if thermalSeriousThrottle {
                reason = "thermal_serious_eco"
            } else {
                reason = "owner_active_eco"
            }

            return EcoDirective(
                effectiveMode: .eco,
                stageState: stageState,
                maxParallel: targetParallel,
                ramCeilingMib: targetCeiling,
                shedMemoryHint: true,
                reason: reason
            )
        }

        // 8. Nominal active or scheduled pre-close draining state.
        let targetCeiling = (windowEval.mode == .full) ? fullCeiling : ecoCeiling
        let targetParallel = (windowEval.mode == .full) ? policy.fullMaxParallel : policy.ecoMaxParallel
        if targetParallel <= 0 || targetCeiling == 0 {
            return Self.pausedDirective(reason: "insufficient_capacity", shedMemoryHint: true)
        }

        let reason: String
        if windowEval.stageState == .draining {
            reason = "window_draining"
        } else if windowEval.mode == .full {
            reason = "window_active_full"
        } else {
            reason = "window_active_eco"
        }

        return EcoDirective(
            effectiveMode: windowEval.mode,
            stageState: windowEval.stageState,
            maxParallel: targetParallel,
            ramCeilingMib: targetCeiling,
            shedMemoryHint: false,
            reason: reason
        )
    }

    private static func pausedDirective(reason: String, shedMemoryHint: Bool) -> EcoDirective {
        EcoDirective(
            effectiveMode: .paused,
            stageState: .paused,
            maxParallel: 0,
            ramCeilingMib: 0,
            shedMemoryHint: shedMemoryHint,
            reason: reason
        )
    }

    /// Reads live macOS telemetry using `reader` and evaluates a directive at `date`.
    public func evaluateLive(
        reader: any TelemetryReading = SystemTelemetryReader(),
        at date: Date = Date()
    ) -> EcoDirective {
        evaluate(telemetry: reader.read(), at: date)
    }

    private static func ceilingMib(totalMib: UInt64, fraction: Double) -> UInt64 {
        guard totalMib > 0, fraction.isFinite, fraction > 0 else {
            return 0
        }
        if fraction >= 1.0 {
            return totalMib
        }
        let scaled = (Double(totalMib) * fraction).rounded(.down)
        guard scaled.isFinite, scaled >= 0 else {
            return 0
        }
        if scaled >= Double(totalMib) {
            return totalMib
        }
        return UInt64(scaled)
    }
}
