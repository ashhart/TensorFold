// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation

/// macOS thermal pressure levels mirrored cleanly from `ProcessInfo.ThermalState`.
public enum ThermalLevel: String, Codable, Hashable, Sendable, CaseIterable {
    case nominal
    case fair
    case serious
    case critical
}

/// macOS virtual memory pressure tiers.
public enum MemoryPressure: String, Codable, Hashable, Sendable, CaseIterable {
    case normal
    case warn
    case critical
}

/// Privacy-preserving point-in-time host telemetry used by `EcoGovernor`.
/// Contains zero hardware serial numbers, platform UUIDs, hostnames, or user identifiers.
public struct HostTelemetry: Codable, Hashable, Sendable, Equatable {
    public let thermalState: ThermalLevel
    public let onACPower: Bool
    public let batteryPercent: Int?
    public let ownerActiveSecondsAgo: TimeInterval
    public let freeMemoryMib: UInt64
    public let totalMemoryMib: UInt64
    public let memoryPressure: MemoryPressure

    public init(
        thermalState: ThermalLevel,
        onACPower: Bool,
        batteryPercent: Int?,
        ownerActiveSecondsAgo: TimeInterval,
        freeMemoryMib: UInt64,
        totalMemoryMib: UInt64,
        memoryPressure: MemoryPressure
    ) {
        self.thermalState = thermalState
        self.onACPower = onACPower
        self.batteryPercent = batteryPercent.map { max(0, min(100, $0)) }
        self.ownerActiveSecondsAgo = ownerActiveSecondsAgo.isFinite ? max(0, ownerActiveSecondsAgo) : 0
        self.freeMemoryMib = freeMemoryMib
        self.totalMemoryMib = totalMemoryMib
        self.memoryPressure = memoryPressure
    }
}

/// Guardrail policy controlling silent-fan Eco Mode, RAM ceilings, power, and owner preemption.
public struct EcoPolicy: Codable, Hashable, Sendable, Equatable {
    public static let defaultEcoRamCeilingFraction: Double = 0.35
    public static let defaultFullRamCeilingFraction: Double = 0.75
    public static let defaultEcoMaxParallel: Int = 1
    public static let defaultFullMaxParallel: Int = 4
    public static let defaultMinBatteryPercent: Int = 80
    public static let defaultOwnerIdleThresholdSeconds: TimeInterval = 120.0

    public let ecoRamCeilingFraction: Double
    public let fullRamCeilingFraction: Double
    public let ecoMaxParallel: Int
    public let fullMaxParallel: Int
    public let minBatteryPercent: Int
    public let allowOnBattery: Bool
    public let ownerIdleThresholdSeconds: TimeInterval
    public let pauseOnThermalSerious: Bool

    public init(
        ecoRamCeilingFraction: Double = EcoPolicy.defaultEcoRamCeilingFraction,
        fullRamCeilingFraction: Double = EcoPolicy.defaultFullRamCeilingFraction,
        ecoMaxParallel: Int = EcoPolicy.defaultEcoMaxParallel,
        fullMaxParallel: Int = EcoPolicy.defaultFullMaxParallel,
        minBatteryPercent: Int = EcoPolicy.defaultMinBatteryPercent,
        allowOnBattery: Bool = false,
        ownerIdleThresholdSeconds: TimeInterval = EcoPolicy.defaultOwnerIdleThresholdSeconds,
        pauseOnThermalSerious: Bool = true
    ) {
        let clampedFull = Self.clampFraction(fullRamCeilingFraction)
        let clampedEco = min(Self.clampFraction(ecoRamCeilingFraction), clampedFull)
        self.ecoRamCeilingFraction = clampedEco
        self.fullRamCeilingFraction = clampedFull
        self.fullMaxParallel = max(0, fullMaxParallel)
        self.ecoMaxParallel = min(max(0, ecoMaxParallel), max(0, fullMaxParallel))
        self.minBatteryPercent = Self.sanitizeMinBatteryPercent(minBatteryPercent)
        self.allowOnBattery = allowOnBattery
        self.ownerIdleThresholdSeconds = Self.sanitizeOwnerIdleThreshold(ownerIdleThresholdSeconds)
        self.pauseOnThermalSerious = pauseOnThermalSerious
    }

    private enum CodingKeys: String, CodingKey {
        case ecoRamCeilingFraction
        case fullRamCeilingFraction
        case ecoMaxParallel
        case fullMaxParallel
        case minBatteryPercent
        case allowOnBattery
        case ownerIdleThresholdSeconds
        case pauseOnThermalSerious
    }

    public init(from decoder: Decoder) throws {
        let defaults = EcoPolicy()
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let ecoRam = try container.decodeIfPresent(Double.self, forKey: .ecoRamCeilingFraction)
            ?? defaults.ecoRamCeilingFraction
        let fullRam = try container.decodeIfPresent(Double.self, forKey: .fullRamCeilingFraction)
            ?? defaults.fullRamCeilingFraction
        let ecoParallel = try container.decodeIfPresent(Int.self, forKey: .ecoMaxParallel)
            ?? defaults.ecoMaxParallel
        let fullParallel = try container.decodeIfPresent(Int.self, forKey: .fullMaxParallel)
            ?? defaults.fullMaxParallel
        let minBattery = try container.decodeIfPresent(Int.self, forKey: .minBatteryPercent)
            ?? defaults.minBatteryPercent
        let allowBattery = try container.decodeIfPresent(Bool.self, forKey: .allowOnBattery)
            ?? defaults.allowOnBattery
        let ownerIdle = try container.decodeIfPresent(TimeInterval.self, forKey: .ownerIdleThresholdSeconds)
            ?? defaults.ownerIdleThresholdSeconds
        let pauseThermal = try container.decodeIfPresent(Bool.self, forKey: .pauseOnThermalSerious)
            ?? defaults.pauseOnThermalSerious

        self.init(
            ecoRamCeilingFraction: ecoRam,
            fullRamCeilingFraction: fullRam,
            ecoMaxParallel: ecoParallel,
            fullMaxParallel: fullParallel,
            minBatteryPercent: minBattery,
            allowOnBattery: allowBattery,
            ownerIdleThresholdSeconds: ownerIdle,
            pauseOnThermalSerious: pauseThermal
        )
    }

    private static func clampFraction(_ value: Double) -> Double {
        guard value.isFinite else { return 0.0 }
        return max(0.0, min(1.0, value))
    }

    private static func sanitizeOwnerIdleThreshold(_ value: TimeInterval) -> TimeInterval {
        guard value.isFinite, value >= 0 else {
            return defaultOwnerIdleThresholdSeconds
        }
        return value
    }

    private static func sanitizeMinBatteryPercent(_ value: Int) -> Int {
        guard value >= 0 else {
            return defaultMinBatteryPercent
        }
        return min(100, value)
    }
}

/// Deterministic control directive emitted to the local TensorFold (`mlx_tf`) inference host.
public struct EcoDirective: Codable, Hashable, Sendable, Equatable {
    public let effectiveMode: ComputeWindowMode
    public let stageState: StageState
    public let maxParallel: Int
    public let ramCeilingMib: UInt64
    public let shedMemoryHint: Bool
    public let reason: String

    public init(
        effectiveMode: ComputeWindowMode,
        stageState: StageState,
        maxParallel: Int,
        ramCeilingMib: UInt64,
        shedMemoryHint: Bool,
        reason: String
    ) {
        self.effectiveMode = effectiveMode
        self.stageState = stageState
        self.maxParallel = max(0, maxParallel)
        self.ramCeilingMib = ramCeilingMib
        self.shedMemoryHint = shedMemoryHint
        self.reason = reason
    }
}

/// Abstraction for reading anonymous host telemetry, enabling deterministic injection in tests.
public protocol TelemetryReading: Sendable {
    func read() -> HostTelemetry
}
