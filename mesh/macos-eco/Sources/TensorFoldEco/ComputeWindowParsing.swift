// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation

extension DayOfWeek: Codable {
    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let intValue = try? container.decode(Int.self) {
            guard let day = DayOfWeek(rawValue: intValue) else {
                throw DecodingError.dataCorruptedError(
                    in: container,
                    debugDescription: "DayOfWeek integer must be in 0...6, got \(intValue)."
                )
            }
            self = day
            return
        }
        if let strValue = try? container.decode(String.self) {
            switch strValue.lowercased() {
            case "sun", "sunday": self = .sun
            case "mon", "monday": self = .mon
            case "tue", "tuesday": self = .tue
            case "wed", "wednesday": self = .wed
            case "thu", "thursday": self = .thu
            case "fri", "friday": self = .fri
            case "sat", "saturday": self = .sat
            default:
                throw DecodingError.dataCorruptedError(
                    in: container,
                    debugDescription: "Invalid DayOfWeek string '\(strValue)'."
                )
            }
            return
        }
        throw DecodingError.typeMismatch(
            DayOfWeek.self,
            DecodingError.Context(
                codingPath: decoder.codingPath,
                debugDescription: "DayOfWeek must be an integer (0...6) or weekday name."
            )
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

extension ComputeWindow {
    /// Parses a strict 24-hour `"HH:MM"` ASCII string (`"00:00"` through `"23:59"`) into minutes since midnight.
    public static func parseTimeOfDay(_ string: String) throws -> Int {
        let bytes = Array(string.utf8)
        guard bytes.count == 5, bytes[2] == UInt8(ascii: ":") else {
            throw ComputeWindowError.invalidTimeFormat(string)
        }

        func digit(_ byte: UInt8) -> Int? {
            guard byte >= UInt8(ascii: "0"), byte <= UInt8(ascii: "9") else {
                return nil
            }
            return Int(byte - UInt8(ascii: "0"))
        }

        guard let h1 = digit(bytes[0]),
              let h2 = digit(bytes[1]),
              let m1 = digit(bytes[3]),
              let m2 = digit(bytes[4]) else {
            throw ComputeWindowError.invalidTimeFormat(string)
        }

        let hour = h1 * 10 + h2
        let minute = m1 * 10 + m2
        guard (0...23).contains(hour), (0...59).contains(minute) else {
            throw ComputeWindowError.invalidTimeFormat(string)
        }
        return hour * 60 + minute
    }

    /// Formats a minute-of-day integer (`0...1439`) as `"HH:MM"`.
    public static func formatTimeOfDay(_ minuteOfDay: Int) -> String {
        let clamped = max(0, min(1439, minuteOfDay))
        let hour = clamped / 60
        let minute = clamped % 60
        let hh = hour < 10 ? "0\(hour)" : "\(hour)"
        let mm = minute < 10 ? "0\(minute)" : "\(minute)"
        return "\(hh):\(mm)"
    }

    private static let canonicalIANAZones: [String: String] = {
        var map: [String: String] = [:]
        map.reserveCapacity(TimeZone.knownTimeZoneIdentifiers.count)
        for id in TimeZone.knownTimeZoneIdentifiers {
            let key = id.lowercased()
            if map[key] == nil { map[key] = id }
        }
        return map
    }()

    /// Validates and canonicalizes `"UTC"`, `"GMT"`, `"local"`, or a case-insensitive IANA identifier.
    public static func canonicalTimeZoneIdentifier(for identifier: String) -> String? {
        guard !identifier.isEmpty, identifier.utf8.count <= 128 else { return nil }
        for byte in identifier.utf8 where byte <= 0x20 || byte == 0x7F { return nil }
        let lowered = identifier.lowercased()
        if lowered == "local" { return "local" }
        if lowered == "utc" { return "UTC" }
        if lowered == "gmt" { return "GMT" }
        guard let canonical = canonicalIANAZones[lowered], TimeZone(identifier: canonical) != nil else {
            return nil
        }
        return canonical
    }

    /// Resolves case-insensitive `"utc"`/`"UTC"`, `"gmt"`/`"GMT"`, `"local"`, or a valid IANA time zone identifier.
    public static func resolveTimeZone(identifier: String) -> TimeZone? {
        guard let canonical = canonicalTimeZoneIdentifier(for: identifier) else { return nil }
        if canonical == "local" { return TimeZone.current }
        if canonical == "UTC" || canonical == "GMT" { return TimeZone(secondsFromGMT: 0) }
        return TimeZone(identifier: canonical)
    }

    /// Returns the resolved `TimeZone` for this validated window.
    public func resolvedTimeZone() -> TimeZone {
        Self.resolveTimeZone(identifier: timeZoneIdentifier) ?? TimeZone(secondsFromGMT: 0)!
    }
}

extension ComputeWindow: Codable {
    private enum CodingKeys: String, CodingKey {
        case days
        case startMinute
        case endMinute
        case start
        case end
        case mode
        case timeZoneIdentifier
        case timeZone
        case timezone
        case drainLeadSeconds
    }

    private static func decodeBoundaryMinute(
        container: KeyedDecodingContainer<CodingKeys>,
        intKey: CodingKeys,
        stringKey: CodingKeys,
        codingPath: [CodingKey]
    ) throws -> Int {
        let intVal = try container.decodeIfPresent(Int.self, forKey: intKey)
        let strVal = try container.decodeIfPresent(String.self, forKey: stringKey)
        switch (intVal, strVal) {
        case (.some(let minutes), .none):
            return minutes
        case (.none, .some(let text)):
            return try Self.parseTimeOfDay(text)
        case (.some(let minutes), .some(let text)):
            let parsed = try Self.parseTimeOfDay(text)
            guard parsed == minutes else {
                throw ComputeWindowError.conflictingTimeSpecification(
                    "\(intKey.stringValue) (\(minutes)) does not match \(stringKey.stringValue) ('\(text)')."
                )
            }
            return minutes
        case (.none, .none):
            throw DecodingError.keyNotFound(
                intKey,
                DecodingError.Context(
                    codingPath: codingPath,
                    debugDescription: "Expected either '\(intKey.stringValue)' or '\(stringKey.stringValue)' ('HH:MM')."
                )
            )
        }
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let days = try container.decode([DayOfWeek].self, forKey: .days)
        let mode = try container.decode(ComputeWindowMode.self, forKey: .mode)

        let startMinute = try Self.decodeBoundaryMinute(
            container: container,
            intKey: .startMinute,
            stringKey: .start,
            codingPath: decoder.codingPath
        )
        let endMinute = try Self.decodeBoundaryMinute(
            container: container,
            intKey: .endMinute,
            stringKey: .end,
            codingPath: decoder.codingPath
        )

        let tzIdentifier = try container.decodeIfPresent(String.self, forKey: .timezone)
            ?? container.decodeIfPresent(String.self, forKey: .timeZone)
            ?? container.decodeIfPresent(String.self, forKey: .timeZoneIdentifier)
            ?? "UTC"

        let drainLeadSeconds = try container.decodeIfPresent(Int.self, forKey: .drainLeadSeconds)
            ?? Self.defaultDrainLeadSeconds

        try self.init(
            days: days,
            startMinute: startMinute,
            endMinute: endMinute,
            mode: mode,
            timeZoneIdentifier: tzIdentifier,
            drainLeadSeconds: drainLeadSeconds
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(days, forKey: .days)
        try container.encode(Self.formatTimeOfDay(startMinute), forKey: .start)
        try container.encode(Self.formatTimeOfDay(endMinute), forKey: .end)
        try container.encode(mode, forKey: .mode)
        try container.encode(timeZoneIdentifier, forKey: .timezone)
        try container.encode(drainLeadSeconds, forKey: .drainLeadSeconds)
    }
}

extension ComputeWindowSchedule: Codable {
    private enum CodingKeys: String, CodingKey {
        case windows
        case defaultMode
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let windows = try container.decode([ComputeWindow].self, forKey: .windows)
        let defaultMode = try container.decodeIfPresent(ComputeWindowMode.self, forKey: .defaultMode) ?? .paused
        self.init(windows: windows, defaultMode: defaultMode)
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(windows, forKey: .windows)
        try container.encode(defaultMode, forKey: .defaultMode)
    }
}
