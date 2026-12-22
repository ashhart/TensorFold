// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Darwin
import Foundation
import XCTest
@testable import TensorFoldEco

private final class ScriptedTelemetryReader: TelemetryReading, @unchecked Sendable {
    private let lock = NSLock()
    private let samples: [HostTelemetry]
    private var cursor: Int = 0

    init(samples: [HostTelemetry]) {
        self.samples = samples
    }

    func read() -> HostTelemetry {
        lock.lock()
        defer { lock.unlock() }
        let idx = min(cursor, samples.count - 1)
        cursor += 1
        return samples[idx]
    }
}

private final class LockedCollector<Element>: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [Element] = []

    func append(_ element: Element) {
        lock.lock()
        items.append(element)
        lock.unlock()
    }

    func snapshot() -> [Element] {
        lock.lock()
        defer { lock.unlock() }
        return items
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return items.count
    }
}

final class EcoSupervisorTests: XCTestCase {

    private func makePrivateTempDir() throws -> URL {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("tf-eco-sup-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: base,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        return base
    }

    private func posixMode(of path: String) -> mode_t? {
        var st = stat()
        guard Darwin.lstat(path, &st) == 0 else { return nil }
        return st.st_mode & 0o777
    }

    private func sampleTelemetry(
        thermalState: ThermalLevel = .nominal,
        ownerActiveSecondsAgo: TimeInterval = 600
    ) -> HostTelemetry {
        HostTelemetry(
            thermalState: thermalState,
            onACPower: true,
            batteryPercent: nil,
            ownerActiveSecondsAgo: ownerActiveSecondsAgo,
            freeMemoryMib: 48_000,
            totalMemoryMib: 65_536,
            memoryPressure: .normal
        )
    }

    func testDeterministicLoopTransitionsStateFilePauseFileSignalsAndCleanup() async throws {
        let dir = try makePrivateTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let statePath = dir.appendingPathComponent("eco-state.json").path
        let pausePath = dir.appendingPathComponent("PAUSE").path
        let fakePid: Int32 = 42_424
        let expectedIdentity = ProcessIdentity(uid: Darwin.geteuid(), startSec: 1_780_000_000, startUsec: 123_456)

        // Scripted sequence:
        // 0: .full/.active
        // 1: .full/.active (steady)
        // 2: .eco/.draining (owner active) -> SIGUSR1 once, pauseFile created
        // 3: .eco/.draining (steady)       -> NO duplicate SIGUSR1
        // 4: .paused/.paused (thermal)     -> SIGTERM once, pauseFile kept
        // 5: .paused/.paused (steady)      -> NO duplicate SIGTERM
        // 6: .full/.active (recovered)     -> pauseFile removed, no signal
        let reader = ScriptedTelemetryReader(samples: [
            sampleTelemetry(thermalState: .nominal, ownerActiveSecondsAgo: 600),
            sampleTelemetry(thermalState: .nominal, ownerActiveSecondsAgo: 600),
            sampleTelemetry(thermalState: .nominal, ownerActiveSecondsAgo: 2),
            sampleTelemetry(thermalState: .nominal, ownerActiveSecondsAgo: 1),
            sampleTelemetry(thermalState: .critical, ownerActiveSecondsAgo: 600),
            sampleTelemetry(thermalState: .critical, ownerActiveSecondsAgo: 600),
            sampleTelemetry(thermalState: .nominal, ownerActiveSecondsAgo: 600),
        ])

        struct TickCheck: Sendable {
            let directive: EcoDirective
            let stateMode: mode_t?
            let stateDecoded: EcoDirective?
            let pauseExists: Bool
            let pauseMode: mode_t?
            let tmpFilesLeft: Int
        }

        let signals = LockedCollector<(Int32, Int32, ProcessIdentity)>()
        let checks = LockedCollector<TickCheck>()
        let sleepCalls = LockedCollector<UInt64>()

        let governor = EcoGovernor(
            schedule: ComputeWindowSchedule(windows: [], defaultMode: .full),
            policy: EcoPolicy()
        )
        let config = try EcoSupervisorConfig(
            intervalMs: 250,
            stateFilePath: statePath,
            pauseFilePath: pausePath,
            workerPid: fakePid
        )

        let supervisor = EcoSupervisor(
            governor: governor,
            config: config,
            telemetryReader: reader,
            now: { Date(timeIntervalSince1970: 1_780_000_000) },
            sleep: { nanos in
                sleepCalls.append(nanos)
                if checks.count >= 7 {
                    throw CancellationError()
                }
            },
            identityLookup: { pid in
                pid == fakePid ? expectedIdentity : nil
            },
            signalSender: { pid, sig, identity in
                signals.append((pid, sig, identity))
            },
            onDirective: { directive, _ in
                var st = stat()
                let stateMode: mode_t? = Darwin.lstat(statePath, &st) == 0 ? (st.st_mode & 0o777) : nil
                let stateData = try? Data(contentsOf: URL(fileURLWithPath: statePath))
                let decoded = stateData.flatMap { try? JSONDecoder().decode(EcoDirective.self, from: $0) }

                var pst = stat()
                let pauseExists = Darwin.lstat(pausePath, &pst) == 0
                let pauseMode: mode_t? = pauseExists ? (pst.st_mode & 0o777) : nil

                let entries = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
                let tmpCount = entries.filter { $0.hasSuffix(".tmp") }.count

                checks.append(TickCheck(
                    directive: directive,
                    stateMode: stateMode,
                    stateDecoded: decoded,
                    pauseExists: pauseExists,
                    pauseMode: pauseMode,
                    tmpFilesLeft: tmpCount
                ))
            }
        )

        try await supervisor.run()

        let recordedChecks = checks.snapshot()
        XCTAssertEqual(recordedChecks.count, 7)

        // Verify exact mode/stage trajectory.
        XCTAssertEqual(recordedChecks[0].directive.effectiveMode, .full)
        XCTAssertEqual(recordedChecks[0].directive.stageState, .active)
        XCTAssertFalse(recordedChecks[0].pauseExists)

        XCTAssertEqual(recordedChecks[2].directive.effectiveMode, .eco)
        XCTAssertEqual(recordedChecks[2].directive.stageState, .draining)
        XCTAssertTrue(recordedChecks[2].pauseExists)
        XCTAssertEqual(recordedChecks[2].pauseMode, 0o600)

        XCTAssertEqual(recordedChecks[4].directive.effectiveMode, .paused)
        XCTAssertEqual(recordedChecks[4].directive.stageState, .paused)
        XCTAssertTrue(recordedChecks[4].pauseExists)
        XCTAssertEqual(recordedChecks[4].pauseMode, 0o600)

        XCTAssertEqual(recordedChecks[6].directive.effectiveMode, .full)
        XCTAssertEqual(recordedChecks[6].directive.stageState, .active)
        XCTAssertFalse(recordedChecks[6].pauseExists)

        // Every tick had mode 0600 atomic stateFile, exact decoded JSON, and zero leftover .tmp files.
        for check in recordedChecks {
            XCTAssertEqual(check.stateMode, 0o600)
            XCTAssertEqual(check.stateDecoded, check.directive)
            XCTAssertEqual(check.tmpFilesLeft, 0)
        }

        // Signals fired strictly ONCE per transition: SIGUSR1 on drain, SIGTERM on pause.
        let recordedSignals = signals.snapshot()
        XCTAssertEqual(recordedSignals.count, 2)
        XCTAssertEqual(recordedSignals[0].0, fakePid)
        XCTAssertEqual(recordedSignals[0].1, SIGUSR1)
        XCTAssertEqual(recordedSignals[0].2, expectedIdentity)
        XCTAssertEqual(recordedSignals[1].0, fakePid)
        XCTAssertEqual(recordedSignals[1].1, SIGTERM)
        XCTAssertEqual(recordedSignals[1].2, expectedIdentity)

        // Sleep requested exact configured interval (250ms = 250_000_000 ns).
        XCTAssertEqual(sleepCalls.snapshot().first, 250_000_000)

        // On clean cancellation, stateFile is removed and pauseFile remains absent.
        XCTAssertNil(posixMode(of: statePath))
        XCTAssertNil(posixMode(of: pausePath))
    }

    func testSupervisorCleansUpStateAndPauseFilesOnCancelWhilePaused() async throws {
        let dir = try makePrivateTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let statePath = dir.appendingPathComponent("state.json").path
        let pausePath = dir.appendingPathComponent("PAUSE").path
        let reader = ScriptedTelemetryReader(samples: [sampleTelemetry(thermalState: .critical)])

        let governor = EcoGovernor(schedule: ComputeWindowSchedule(windows: [], defaultMode: .full))
        let config = try EcoSupervisorConfig(
            intervalMs: 100,
            stateFilePath: statePath,
            pauseFilePath: pausePath
        )

        let sawBothFiles = LockedCollector<Bool>()
        let supervisor = EcoSupervisor(
            governor: governor,
            config: config,
            telemetryReader: reader,
            sleep: { _ in throw CancellationError() },
            onDirective: { _, _ in
                let hasState = FileManager.default.fileExists(atPath: statePath)
                let hasPause = FileManager.default.fileExists(atPath: pausePath)
                sawBothFiles.append(hasState && hasPause)
            }
        )

        try await supervisor.run()
        XCTAssertEqual(sawBothFiles.snapshot(), [true])
        XCTAssertFalse(FileManager.default.fileExists(atPath: statePath))
        XCTAssertFalse(FileManager.default.fileExists(atPath: pausePath))
    }

    func testSupervisorRejectsSymlinkDirectorySymlinkTargetAndWorldWritableDir() async throws {
        let dir = try makePrivateTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let realSubdir = dir.appendingPathComponent("real", isDirectory: true)
        try FileManager.default.createDirectory(
            at: realSubdir,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        let symlinkDir = dir.appendingPathComponent("linkdir")
        try FileManager.default.createSymbolicLink(at: symlinkDir, withDestinationURL: realSubdir)

        let governor = EcoGovernor(schedule: ComputeWindowSchedule(windows: [], defaultMode: .full))
        let reader = ScriptedTelemetryReader(samples: [sampleTelemetry()])

        // 1. Symlink parent directory rejected fail-closed.
        let symlinkDirConfig = try EcoSupervisorConfig(
            stateFilePath: symlinkDir.appendingPathComponent("state.json").path
        )
        let symlinkDirSup = EcoSupervisor(
            governor: governor,
            config: symlinkDirConfig,
            telemetryReader: reader,
            sleep: { _ in throw CancellationError() }
        )
        do {
            try await symlinkDirSup.run()
            XCTFail("Expected insecurePath error for symlink parent directory")
        } catch let err as EcoSupervisorError {
            if case .insecurePath = err { /* expected */ } else {
                XCTFail("Unexpected EcoSupervisorError: \(err)")
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: realSubdir.appendingPathComponent("state.json").path))

        // 2. Symlink target file rejected fail-closed without overwriting target.
        let victim = realSubdir.appendingPathComponent("victim.txt")
        try Data("protected".utf8).write(to: victim)
        let targetLink = realSubdir.appendingPathComponent("state-link.json")
        try FileManager.default.createSymbolicLink(at: targetLink, withDestinationURL: victim)

        let symlinkTargetConfig = try EcoSupervisorConfig(stateFilePath: targetLink.path)
        let symlinkTargetSup = EcoSupervisor(
            governor: governor,
            config: symlinkTargetConfig,
            telemetryReader: reader,
            sleep: { _ in throw CancellationError() }
        )
        do {
            try await symlinkTargetSup.run()
            XCTFail("Expected insecurePath error for symlink target file")
        } catch let err as EcoSupervisorError {
            if case .insecurePath = err { /* expected */ } else {
                XCTFail("Unexpected EcoSupervisorError: \(err)")
            }
        }
        XCTAssertEqual(try String(contentsOf: victim, encoding: .utf8), "protected")

        // 3. World-writable directory rejected fail-closed.
        let worldDir = dir.appendingPathComponent("world", isDirectory: true)
        try FileManager.default.createDirectory(at: worldDir, withIntermediateDirectories: true)
        XCTAssertEqual(Darwin.chmod(worldDir.path, mode_t(0o777)), 0)
        let worldConfig = try EcoSupervisorConfig(stateFilePath: worldDir.appendingPathComponent("state.json").path)
        let worldSup = EcoSupervisor(
            governor: governor,
            config: worldConfig,
            telemetryReader: reader,
            sleep: { _ in throw CancellationError() }
        )
        do {
            try await worldSup.run()
            XCTFail("Expected insecurePath error for world-writable directory")
        } catch let err as EcoSupervisorError {
            if case .insecurePath = err { /* expected */ } else {
                XCTFail("Unexpected EcoSupervisorError: \(err)")
            }
        }
    }

    func testSupervisorConfigClampsIntervalAndValidatesPid() throws {
        XCTAssertEqual(try EcoSupervisorConfig().intervalMs, 1_000)
        XCTAssertEqual(try EcoSupervisorConfig(intervalMs: 10).intervalMs, 100)
        XCTAssertEqual(try EcoSupervisorConfig(intervalMs: 999_999).intervalMs, 60_000)

        XCTAssertThrowsError(try EcoSupervisorConfig(workerPid: 0)) { err in
            XCTAssertEqual(err as? EcoSupervisorError, .invalidWorkerPid(0))
        }
        XCTAssertThrowsError(try EcoSupervisorConfig(workerPid: -1)) { err in
            XCTAssertEqual(err as? EcoSupervisorError, .invalidWorkerPid(-1))
        }
        XCTAssertThrowsError(try EcoSupervisorConfig(stateFilePath: "/tmp/a", pauseFilePath: "/tmp/a"))
    }
}
