// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation

extension ComputeWindow {
    /// Generates half-open `[start, end)` intervals for this window spanning from
    /// 1 day before `reference` through 9 days after `reference` in the window's time zone.
    internal func intervals(around reference: Date) -> [DateInterval] {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = resolvedTimeZone()

        let daySet = Set(days)
        let startHour = startMinute / 60
        let startMin = startMinute % 60
        let endHour = endMinute / 60
        let endMin = endMinute % 60
        let endsNextDay = endMinute <= startMinute

        let referenceDayStart = calendar.startOfDay(for: reference)
        var result: [DateInterval] = []
        result.reserveCapacity(11)

        for dayOffset in -1...9 {
            guard let candidateDay = calendar.date(byAdding: .day, value: dayOffset, to: referenceDayStart),
                  let dayOfWeek = DayOfWeek(calendarWeekday: calendar.component(.weekday, from: candidateDay)),
                  daySet.contains(dayOfWeek),
                  let startDate = Self.wallClockDate(on: candidateDay, hour: startHour, minute: startMin, calendar: calendar)
            else { continue }

            let endBaseDay: Date
            if endsNextDay {
                guard let nextDay = calendar.date(byAdding: .day, value: 1, to: candidateDay) else { continue }
                endBaseDay = nextDay
            } else {
                endBaseDay = candidateDay
            }

            guard let endDate = Self.wallClockDate(on: endBaseDay, hour: endHour, minute: endMin, calendar: calendar),
                  endDate > startDate
            else { continue }

            result.append(DateInterval(start: startDate, end: endDate))
        }

        return result
    }

    private static func wallClockDate(on dayStart: Date, hour: Int, minute: Int, calendar: Calendar) -> Date? {
        var components = calendar.dateComponents([.year, .month, .day], from: dayStart)
        components.hour = hour
        components.minute = minute
        components.second = 0
        components.nanosecond = 0
        if let exact = calendar.date(from: components) {
            return exact
        }
        return calendar.date(bySettingHour: hour, minute: minute, second: 0, of: dayStart, matchingPolicy: .nextTime)
    }
}

private struct RawScheduleState {
    let mode: ComputeWindowMode
    let index: Int?
    let drainLeadSeconds: Int?
}

/// Deterministic schedule evaluator combining multiple `ComputeWindow` definitions.
public struct ComputeWindowSchedule: Hashable, Sendable, Equatable {
    public let windows: [ComputeWindow]
    public let defaultMode: ComputeWindowMode

    public init(windows: [ComputeWindow], defaultMode: ComputeWindowMode = .paused) {
        self.windows = windows
        self.defaultMode = defaultMode
    }

    /// Evaluates the schedule at `date`, enforcing fail-safe overlap precedence
    /// (`.paused` > `.eco` > `.full`) and pre-transition `STAGE_DRAINING` lead windows
    /// across all upcoming capacity-lowering transitions.
    public func evaluate(at date: Date) -> WindowEvaluation {
        let expanded: [[DateInterval]] = windows.map { $0.intervals(around: date) }
        let current = rawState(at: date, expanded: expanded)
        let sortedBoundaries = collectFutureBoundaries(after: date, expanded: expanded)
        let nextModeChangeDate = sortedBoundaries.first {
            rawState(at: $0, expanded: expanded).mode != current.mode
        }

        if current.mode == .paused {
            return WindowEvaluation(
                mode: .paused,
                stageState: .paused,
                secondsUntilTransition: nextModeChangeDate.map { $0.timeIntervalSince(date) },
                activeWindowIndex: current.index
            )
        }

        guard let changeDate = nextModeChangeDate else {
            return WindowEvaluation(
                mode: current.mode,
                stageState: .active,
                secondsUntilTransition: nil,
                activeWindowIndex: current.index
            )
        }

        let (isDraining, earliestDrainStart) = evaluateDrainLookahead(
            at: date,
            current: current,
            nextModeChangeDate: changeDate,
            sortedBoundaries: sortedBoundaries,
            expanded: expanded
        )

        if isDraining {
            return WindowEvaluation(
                mode: current.mode,
                stageState: .draining,
                secondsUntilTransition: changeDate.timeIntervalSince(date),
                activeWindowIndex: current.index
            )
        }

        let nextTransitionDate: Date
        if let drainStart = earliestDrainStart, drainStart < changeDate {
            nextTransitionDate = drainStart
        } else {
            nextTransitionDate = changeDate
        }

        return WindowEvaluation(
            mode: current.mode,
            stageState: .active,
            secondsUntilTransition: nextTransitionDate.timeIntervalSince(date),
            activeWindowIndex: current.index
        )
    }

    private func collectFutureBoundaries(after date: Date, expanded: [[DateInterval]]) -> [Date] {
        let horizonEnd = date.addingTimeInterval(7 * 86_400 + 7_200)
        var futureBoundaries: Set<Date> = []
        for intervals in expanded {
            for interval in intervals {
                if interval.start > date && interval.start <= horizonEnd {
                    futureBoundaries.insert(interval.start)
                }
                if interval.end > date && interval.end <= horizonEnd {
                    futureBoundaries.insert(interval.end)
                }
            }
        }
        return futureBoundaries.sorted()
    }

    private func evaluateDrainLookahead(
        at date: Date,
        current: RawScheduleState,
        nextModeChangeDate: Date,
        sortedBoundaries: [Date],
        expanded: [[DateInterval]]
    ) -> (isDraining: Bool, earliestDrainStart: Date?) {
        let maxScheduleLead = TimeInterval(windows.map(\.drainLeadSeconds).max() ?? 0)
        let drainScanLimit = nextModeChangeDate.addingTimeInterval(maxScheduleLead)

        var isDraining = false
        var earliestDrainStart: Date?
        var previousState = current

        for boundary in sortedBoundaries {
            if boundary > drainScanLimit { break }
            let candidate = rawState(at: boundary, expanded: expanded)
            defer { previousState = candidate }

            guard candidate.mode != previousState.mode else { continue }
            if candidate.mode.capacityRank < current.mode.capacityRank {
                let effectiveLead = TimeInterval(
                    max(
                        current.drainLeadSeconds ?? 0,
                        previousState.drainLeadSeconds ?? 0,
                        candidate.drainLeadSeconds ?? 0
                    )
                )
                if effectiveLead > 0 {
                    if boundary.timeIntervalSince(date) <= effectiveLead {
                        isDraining = true
                    } else {
                        let drainStart = boundary.addingTimeInterval(-effectiveLead)
                        earliestDrainStart = earliestDrainStart.map { min($0, drainStart) } ?? drainStart
                    }
                }
            }
            if candidate.mode == .paused { break }
        }

        return (isDraining, earliestDrainStart)
    }

    private func rawState(at instant: Date, expanded: [[DateInterval]]) -> RawScheduleState {
        var winningMode: ComputeWindowMode?
        var winningIndex: Int?
        var winningDrainLead: Int?

        for (idx, intervals) in expanded.enumerated() {
            guard intervals.contains(where: { instant >= $0.start && instant < $0.end }) else { continue }
            let candidate = windows[idx]
            if let current = winningMode {
                if candidate.mode.capacityRank < current.capacityRank {
                    winningMode = candidate.mode
                    winningIndex = idx
                    winningDrainLead = candidate.drainLeadSeconds
                } else if candidate.mode == current, let existingLead = winningDrainLead {
                    winningDrainLead = max(existingLead, candidate.drainLeadSeconds)
                }
            } else {
                winningMode = candidate.mode
                winningIndex = idx
                winningDrainLead = candidate.drainLeadSeconds
            }
        }

        if let mode = winningMode {
            return RawScheduleState(mode: mode, index: winningIndex, drainLeadSeconds: winningDrainLead)
        }
        return RawScheduleState(mode: defaultMode, index: nil, drainLeadSeconds: nil)
    }
}
