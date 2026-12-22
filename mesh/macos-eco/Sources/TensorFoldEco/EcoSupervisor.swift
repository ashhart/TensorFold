// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Darwin
import Foundation

/// Configuration for the continuous `EcoSupervisor` daemon loop.
public struct EcoSupervisorConfig: Hashable, Sendable, Equatable {
    public static let defaultIntervalMs: Int = 1_000
    public static let minIntervalMs: Int = 100
    public static let maxIntervalMs: Int = 60_000
    public static let standard = EcoSupervisorConfig(validatedIntervalMs: defaultIntervalMs)

    public let intervalMs: Int
    public let stateFilePath: String?
    public let pauseFilePath: String?
    public let workerPid: Int32?

    private init(validatedIntervalMs: Int) {
        self.intervalMs = validatedIntervalMs
        self.stateFilePath = nil
        self.pauseFilePath = nil
        self.workerPid = nil
    }

    public init(
        intervalMs: Int = EcoSupervisorConfig.defaultIntervalMs,
        stateFilePath: String? = nil,
        pauseFilePath: String? = nil,
        workerPid: Int32? = nil
    ) throws {
        self.intervalMs = max(Self.minIntervalMs, min(Self.maxIntervalMs, intervalMs))

        if let state = stateFilePath, state.isEmpty || state.utf8.contains(0) {
            throw EcoSupervisorError.invalidConfiguration("stateFilePath must be non-empty without NUL bytes.")
        }
        if let pause = pauseFilePath, pause.isEmpty || pause.utf8.contains(0) {
            throw EcoSupervisorError.invalidConfiguration("pauseFilePath must be non-empty without NUL bytes.")
        }
        if let state = stateFilePath, let pause = pauseFilePath,
           Self.canonicalPath(state) == Self.canonicalPath(pause) {
            throw EcoSupervisorError.invalidConfiguration("stateFilePath and pauseFilePath must be distinct.")
        }
        if let pid = workerPid, pid <= 0 {
            throw EcoSupervisorError.invalidWorkerPid(pid)
        }

        self.stateFilePath = stateFilePath
        self.pauseFilePath = pauseFilePath
        self.workerPid = workerPid
    }

    private static func canonicalPath(_ path: String) -> String {
        let standardized = URL(fileURLWithPath: path).standardizedFileURL
        let stdPath = standardized.path
        guard stdPath != "/" else { return stdPath }
        let parent = standardized.deletingLastPathComponent().path
        if let cResolved = Darwin.realpath(parent, nil) {
            defer { Darwin.free(cResolved) }
            let resolvedParent = String(cString: cResolved)
            let leaf = standardized.lastPathComponent
            return resolvedParent == "/" ? "/\(leaf)" : "\(resolvedParent)/\(leaf)"
        }
        return stdPath
    }
}

/// Cooperative continuous supervisor for `tf-eco-governor --daemon`.
/// Evaluates `EcoGovernor` on a clamped cadence, tracks transitions, writes atomic `0600`
/// directive and pause marker files, and signals a local worker PID on drain/pause transitions.
public struct EcoSupervisor: Sendable {
    public typealias Clock = @Sendable () -> Date
    public typealias Sleeper = @Sendable (UInt64) async throws -> Void
    public typealias ProcessIdentityLookup = @Sendable (Int32) -> ProcessIdentity?
    public typealias SignalSender = @Sendable (Int32, Int32, ProcessIdentity) -> Void
    public typealias DirectiveHandler = @Sendable (EcoDirective, EcoDirective?) -> Void

    public let governor: EcoGovernor
    public let config: EcoSupervisorConfig
    private let telemetryReader: any TelemetryReading
    private let now: Clock
    private let sleep: Sleeper
    private let identityLookup: ProcessIdentityLookup
    private let signalSender: SignalSender
    private let onDirective: DirectiveHandler?

    public init(
        governor: EcoGovernor,
        config: EcoSupervisorConfig = .standard,
        telemetryReader: any TelemetryReading = SystemTelemetryReader(),
        now: @escaping Clock = { Date() },
        sleep: @escaping Sleeper = { nanoseconds in try await Task.sleep(nanoseconds: nanoseconds) },
        identityLookup: @escaping ProcessIdentityLookup = { pid in
            EcoSupervisorFiles.lookupProcessIdentity(pid: pid)
        },
        signalSender: @escaping SignalSender = { pid, signal, expectedIdentity in
            EcoSupervisorFiles.sendSignalSameUID(
                pid: pid,
                signal: signal,
                expectedIdentity: expectedIdentity
            )
        },
        onDirective: DirectiveHandler? = nil
    ) {
        self.governor = governor
        self.config = config
        self.telemetryReader = telemetryReader
        self.now = now
        self.sleep = sleep
        self.identityLookup = identityLookup
        self.signalSender = signalSender
        self.onDirective = onDirective
    }

    /// True when the worker should preempt/stop claiming via the pause marker file.
    public static func shouldPauseWorker(for directive: EcoDirective) -> Bool {
        directive.effectiveMode == .paused
            || directive.stageState == .paused
            || directive.stageState == .draining
    }

    /// Encodes a deterministic sorted-key JSON snapshot of `directive`.
    public static func encodeDirective(_ directive: EcoDirective) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var data = try encoder.encode(directive)
        data.append(0x0A)
        return data
    }

    /// Runs the supervisor loop until the current task is cancelled, cleaning up managed files on exit.
    public func run() async throws {
        if let statePath = config.stateFilePath {
            try EcoSupervisorFiles.validateTargetPath(statePath)
        }
        if let pausePath = config.pauseFilePath {
            try EcoSupervisorFiles.validateTargetPath(pausePath)
        }

        let expectedWorkerIdentity: ProcessIdentity?
        if let workerPid = config.workerPid,
           workerPid > 1,
           workerPid != Darwin.getpid(),
           let identity = identityLookup(workerPid),
           identity.uid == Darwin.geteuid() {
            expectedWorkerIdentity = identity
        } else {
            expectedWorkerIdentity = nil
        }

        var lastDirective: EcoDirective?
        var wroteStateFile = false
        var pauseFileActive = false

        defer {
            if wroteStateFile, let statePath = config.stateFilePath {
                try? EcoSupervisorFiles.removeSecureFile(at: statePath)
            }
            if pauseFileActive, let pausePath = config.pauseFilePath {
                try? EcoSupervisorFiles.removeSecureFile(at: pausePath)
            }
        }

        let intervalNanos = UInt64(config.intervalMs) * 1_000_000

        while !Task.isCancelled {
            let directive = governor.evaluate(telemetry: telemetryReader.read(), at: now())
            try applyDirective(
                directive,
                previous: lastDirective,
                expectedWorkerIdentity: expectedWorkerIdentity,
                wroteStateFile: &wroteStateFile,
                pauseFileActive: &pauseFileActive
            )
            onDirective?(directive, lastDirective)
            lastDirective = directive

            if Task.isCancelled { break }
            do {
                try await sleep(intervalNanos)
            } catch is CancellationError {
                break
            }
        }
    }

    private func applyDirective(
        _ directive: EcoDirective,
        previous: EcoDirective?,
        expectedWorkerIdentity: ProcessIdentity?,
        wroteStateFile: inout Bool,
        pauseFileActive: inout Bool
    ) throws {
        let changed = previous == nil || directive != previous
        var encodedCache: Data?

        if let statePath = config.stateFilePath, !wroteStateFile || changed {
            let payload = try Self.encodeDirective(directive)
            encodedCache = payload
            try EcoSupervisorFiles.writeAtomicSecureFile(payload, to: statePath)
            wroteStateFile = true
        }

        if let pausePath = config.pauseFilePath {
            if Self.shouldPauseWorker(for: directive) {
                if !pauseFileActive || changed {
                    let payload = try encodedCache ?? Self.encodeDirective(directive)
                    try EcoSupervisorFiles.writeAtomicSecureFile(payload, to: pausePath)
                    pauseFileActive = true
                }
            } else if pauseFileActive || previous == nil {
                try EcoSupervisorFiles.removeSecureFile(at: pausePath)
                pauseFileActive = false
            }
        }

        if let pid = config.workerPid, let expectedIdentity = expectedWorkerIdentity {
            let isPaused = directive.effectiveMode == .paused || directive.stageState == .paused
            let wasPaused = previous.map { $0.effectiveMode == .paused || $0.stageState == .paused } ?? false
            let isDraining = !isPaused && directive.stageState == .draining
            let wasDraining = previous.map { $0.effectiveMode != .paused && $0.stageState == .draining } ?? false

            if isPaused && !wasPaused {
                signalSender(pid, SIGTERM, expectedIdentity)
            } else if isDraining && !wasDraining {
                signalSender(pid, SIGUSR1, expectedIdentity)
            }
        }
    }
}
