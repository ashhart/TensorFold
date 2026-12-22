// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation

/// Operating capacity mode for a scheduled TensorFold compute window.
public enum ComputeWindowMode: String, Codable, Hashable, Sendable, CaseIterable {
    case full
    case eco
    case paused

    /// Relative compute capacity rank; lower values take fail-safe precedence on overlap.
    public var capacityRank: Int {
        switch self {
        case .paused:
            return 0
        case .eco:
            return 1
        case .full:
            return 2
        }
    }
}

/// TensorFold inference stage lifecycle state communicated to local workers.
public enum StageState: String, Codable, Hashable, Sendable, CaseIterable {
    case active = "STAGE_ACTIVE"
    case draining = "STAGE_DRAINING"
    case paused = "STAGE_PAUSED"
}

/// Day of week numbered Sunday (0) through Saturday (6).
public enum DayOfWeek: Int, Hashable, Sendable, CaseIterable {
    case sun = 0
    case mon = 1
    case tue = 2
    case wed = 3
    case thu = 4
    case fri = 5
    case sat = 6

    /// Previous day of the week (wrapping Sunday -> Saturday).
    public var previous: DayOfWeek {
        DayOfWeek(rawValue: (rawValue + 6) % 7)!
    }

    /// Next day of the week (wrapping Saturday -> Sunday).
    public var next: DayOfWeek {
        DayOfWeek(rawValue: (rawValue + 1) % 7)!
    }

    /// Converts a Gregorian `Calendar` weekday component (`1 = Sunday ... 7 = Saturday`).
    public init?(calendarWeekday: Int) {
        self.init(rawValue: calendarWeekday - 1)
    }
}

/// Validation errors thrown when constructing or decoding a `ComputeWindow`.
public enum ComputeWindowError: Error, Equatable, Sendable, LocalizedError {
    case emptyDays
    case invalidTimeFormat(String)
    case minuteOutOfRange(Int)
    case invalidTimeZone(String)
    case invalidDrainLeadSeconds(Int)
    case conflictingTimeSpecification(String)

    public var errorDescription: String? {
        switch self {
        case .emptyDays:
            return "ComputeWindow must specify at least one day of the week."
        case .invalidTimeFormat(let value):
            return "Time value '\(value)' must strictly match 24-hour 'HH:MM' format (00:00..23:59)."
        case .minuteOutOfRange(let value):
            return "Minute of day \(value) is out of valid range 0...1439."
        case .invalidTimeZone(let id):
            return "Unknown or unsupported time zone identifier '\(id)'."
        case .invalidDrainLeadSeconds(let seconds):
            return "drainLeadSeconds (\(seconds)) must be in 0...\(ComputeWindow.maxDrainLeadSeconds)."
        case .conflictingTimeSpecification(let detail):
            return "Conflicting compute window time specification: \(detail)."
        }
    }
}

/// A recurring weekly compute window supporting same-day, 24-hour full-day,
/// and overnight-wrapping spans.
public struct ComputeWindow: Hashable, Sendable, Equatable {
    public static let defaultDrainLeadSeconds: Int = 120
    public static let maxDrainLeadSeconds: Int = 3_600

    public let days: [DayOfWeek]
    public let startMinute: Int
    public let endMinute: Int
    public let mode: ComputeWindowMode
    public let timeZoneIdentifier: String
    public let drainLeadSeconds: Int

    /// True when the window wraps across midnight (e.g. 22:00 -> 06:00).
    public var wrapsOvernight: Bool {
        startMinute > endMinute
    }

    /// True when `startMinute == endMinute`, representing a 24-hour full-day window.
    public var isFullDay: Bool {
        startMinute == endMinute
    }

    /// Creates a validated compute window using integer minutes from midnight (`0...1439`).
    /// When `startMinute == endMinute`, the window spans a full 24-hour day.
    public init(
        days: [DayOfWeek],
        startMinute: Int,
        endMinute: Int,
        mode: ComputeWindowMode,
        timeZoneIdentifier: String = "UTC",
        drainLeadSeconds: Int = ComputeWindow.defaultDrainLeadSeconds
    ) throws {
        guard !days.isEmpty else {
            throw ComputeWindowError.emptyDays
        }
        guard (0...1439).contains(startMinute) else {
            throw ComputeWindowError.minuteOutOfRange(startMinute)
        }
        guard (0...1439).contains(endMinute) else {
            throw ComputeWindowError.minuteOutOfRange(endMinute)
        }
        guard let canonicalTimeZone = Self.canonicalTimeZoneIdentifier(for: timeZoneIdentifier) else {
            throw ComputeWindowError.invalidTimeZone(timeZoneIdentifier)
        }
        guard (0...Self.maxDrainLeadSeconds).contains(drainLeadSeconds) else {
            throw ComputeWindowError.invalidDrainLeadSeconds(drainLeadSeconds)
        }

        self.days = days
        self.startMinute = startMinute
        self.endMinute = endMinute
        self.mode = mode
        self.timeZoneIdentifier = canonicalTimeZone
        self.drainLeadSeconds = drainLeadSeconds
    }

    /// Creates a validated compute window using strict 24-hour `"HH:MM"` strings.
    public init(
        days: [DayOfWeek],
        startTime: String,
        endTime: String,
        mode: ComputeWindowMode,
        timeZoneIdentifier: String = "UTC",
        drainLeadSeconds: Int = ComputeWindow.defaultDrainLeadSeconds
    ) throws {
        let parsedStart = try Self.parseTimeOfDay(startTime)
        let parsedEnd = try Self.parseTimeOfDay(endTime)
        try self.init(
            days: days,
            startMinute: parsedStart,
            endMinute: parsedEnd,
            mode: mode,
            timeZoneIdentifier: timeZoneIdentifier,
            drainLeadSeconds: drainLeadSeconds
        )
    }
}

/// Result of evaluating a `ComputeWindowSchedule` at a specific instant.
public struct WindowEvaluation: Codable, Hashable, Sendable, Equatable {
    public let mode: ComputeWindowMode
    public let stageState: StageState
    public let secondsUntilTransition: TimeInterval?
    public let activeWindowIndex: Int?

    public init(
        mode: ComputeWindowMode,
        stageState: StageState,
        secondsUntilTransition: TimeInterval?,
        activeWindowIndex: Int?
    ) {
        self.mode = mode
        self.stageState = stageState
        self.secondsUntilTransition = secondsUntilTransition
        self.activeWindowIndex = activeWindowIndex
    }
}
