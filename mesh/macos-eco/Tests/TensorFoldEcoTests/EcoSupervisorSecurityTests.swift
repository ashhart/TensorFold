// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Darwin
import Foundation
import XCTest
@testable import TensorFoldEco

private final class SequenceTelemetryReader: TelemetryReading, @unchecked Sendable {
    private let lock = NSLock()
    private let samples: [HostTelemetry]
    private var idx = 0

    init(_ samples: [HostTelemetry]) {
        self.samples = samples
    }

    func read() -> HostTelemetry {
        lock.lock()
        defer { lock.unlock() }
        let sample = samples[min(idx, samples.count - 1)]
        idx += 1
        return sample
    }
}

private final class AtomicBox<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: Value

    init(_ initial: Value) {
        self.storage = initial
    }

    func withLock<R>(_ body: (inout Value) -> R) -> R {
        lock.lock()
        defer { lock.unlock() }
        return body(&storage)
    }
}

final class EcoSupervisorSecurityTests: XCTestCase {

    private func makePrivateTempDir() throws -> URL {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("tf-eco-sec-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: base,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        return base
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

    // MARK: - P1-6: ProcessIdentity Pinning Defeats PID Reuse

    func testMismatchedProcessIdentityRefusesToSignalAndMatchingIdentityDelivers() throws {
        let child = Process()
        child.executableURL = URL(fileURLWithPath: "/bin/sleep")
        child.arguments = ["30"]
        try child.run()
        defer {
            if child.isRunning {
                child.terminate()
                child.waitUntilExit()
            }
        }

        let childPid = child.processIdentifier
        let identity = try XCTUnwrap(EcoSupervisorFiles.lookupProcessIdentity(pid: childPid))
        XCTAssertEqual(identity.uid, Darwin.geteuid())
        XCTAssertGreaterThan(identity.startSec, 0)

        // Mismatched p_starttime (tv_sec or tv_usec) simulates macOS PID reuse for same UID.
        let staleSec = ProcessIdentity(uid: identity.uid, startSec: identity.startSec - 1, startUsec: identity.startUsec)
        let staleUsec = ProcessIdentity(
            uid: identity.uid,
            startSec: identity.startSec,
            startUsec: (identity.startUsec + 1) % 1_000_000
        )
        let foreignUid = ProcessIdentity(
            uid: identity.uid &+ 1,
            startSec: identity.startSec,
            startUsec: identity.startUsec
        )

        XCTAssertFalse(EcoSupervisorFiles.sendSignalSameUID(pid: childPid, signal: SIGTERM, expectedIdentity: staleSec))
        XCTAssertFalse(EcoSupervisorFiles.sendSignalSameUID(pid: childPid, signal: SIGTERM, expectedIdentity: staleUsec))
        XCTAssertFalse(EcoSupervisorFiles.sendSignalSameUID(pid: childPid, signal: SIGTERM, expectedIdentity: foreignUid))
        XCTAssertTrue(child.isRunning, "Child must remain untouched when ProcessIdentity mismatches")

        // Self-PID and PID 1 are always refused even with matching identity fields.
        let selfIdentity = try XCTUnwrap(EcoSupervisorFiles.lookupProcessIdentity(pid: Darwin.getpid()))
        XCTAssertFalse(EcoSupervisorFiles.sendSignalSameUID(pid: Darwin.getpid(), signal: SIGTERM, expectedIdentity: selfIdentity))
        XCTAssertFalse(EcoSupervisorFiles.sendSignalSameUID(pid: 1, signal: SIGTERM, expectedIdentity: identity))

        // Matching (uid + p_starttime) succeeds and terminates the child.
        XCTAssertTrue(EcoSupervisorFiles.sendSignalSameUID(pid: childPid, signal: SIGTERM, expectedIdentity: identity))
        child.waitUntilExit()
        XCTAssertFalse(child.isRunning)
        XCTAssertEqual(child.terminationReason, .uncaughtSignal)
        XCTAssertEqual(child.terminationStatus, SIGTERM)

        // After exit, signaling the dead PID fails cleanly.
        XCTAssertFalse(EcoSupervisorFiles.sendSignalSameUID(pid: childPid, signal: SIGTERM, expectedIdentity: identity))
    }

    func testSupervisorCapturesWorkerIdentityOnceAndDisablesForeignOrMissingPid() async throws {
        let governor = EcoGovernor(schedule: ComputeWindowSchedule(windows: [], defaultMode: .full))
        let config = try EcoSupervisorConfig(intervalMs: 100, workerPid: 55_555)

        // 1. Foreign UID at startup disables signaling cleanly.
        let foreignSignals = AtomicBox<[(Int32, Int32)]>([])
        let foreignLookups = AtomicBox<Int>(0)
        let foreignTicks = AtomicBox<Int>(0)
        let foreignSup = EcoSupervisor(
            governor: governor,
            config: config,
            telemetryReader: SequenceTelemetryReader([
                sampleTelemetry(ownerActiveSecondsAgo: 2),
                sampleTelemetry(thermalState: .critical),
            ]),
            sleep: { _ in
                if foreignTicks.withLock({ $0 += 1; return $0 }) >= 2 { throw CancellationError() }
            },
            identityLookup: { _ in
                foreignLookups.withLock { $0 += 1 }
                return ProcessIdentity(uid: Darwin.geteuid() &+ 1, startSec: 1_780_000_000, startUsec: 1)
            },
            signalSender: { pid, sig, _ in
                foreignSignals.withLock { $0.append((pid, sig)) }
            }
        )
        try await foreignSup.run()
        XCTAssertEqual(foreignLookups.withLock { $0 }, 1)
        XCTAssertTrue(foreignSignals.withLock { $0.isEmpty })

        // 2. Missing PID at startup disables signaling cleanly.
        let missingSignals = AtomicBox<[(Int32, Int32)]>([])
        let missingTicks = AtomicBox<Int>(0)
        let missingSup = EcoSupervisor(
            governor: governor,
            config: config,
            telemetryReader: SequenceTelemetryReader([sampleTelemetry(thermalState: .critical)]),
            sleep: { _ in
                if missingTicks.withLock({ $0 += 1; return $0 }) >= 1 { throw CancellationError() }
            },
            identityLookup: { _ in nil },
            signalSender: { pid, sig, _ in
                missingSignals.withLock { $0.append((pid, sig)) }
            }
        )
        try await missingSup.run()
        XCTAssertTrue(missingSignals.withLock { $0.isEmpty })

        // 3. Valid same-UID worker identity is captured ONCE at startup and pinned across transitions.
        let initialIdentity = ProcessIdentity(uid: Darwin.geteuid(), startSec: 1_780_000_100, startUsec: 42)
        let lookupCount = AtomicBox<Int>(0)
        let delivered = AtomicBox<[(Int32, Int32, ProcessIdentity)]>([])
        let pinnedTicks = AtomicBox<Int>(0)
        let pinnedSup = EcoSupervisor(
            governor: governor,
            config: config,
            telemetryReader: SequenceTelemetryReader([
                sampleTelemetry(ownerActiveSecondsAgo: 2),
                sampleTelemetry(thermalState: .critical),
            ]),
            sleep: { _ in
                if pinnedTicks.withLock({ $0 += 1; return $0 }) >= 2 { throw CancellationError() }
            },
            identityLookup: { _ in
                let count = lookupCount.withLock { $0 += 1; return $0 }
                return count == 1
                    ? initialIdentity
                    : ProcessIdentity(uid: Darwin.geteuid(), startSec: 9_999_999_999, startUsec: 99)
            },
            signalSender: { pid, sig, identity in
                delivered.withLock { $0.append((pid, sig, identity)) }
            }
        )
        try await pinnedSup.run()
        XCTAssertEqual(lookupCount.withLock { $0 }, 1)
        let events = delivered.withLock { $0 }
        XCTAssertEqual(events.count, 2)
        XCTAssertEqual(events[0].1, SIGUSR1)
        XCTAssertEqual(events[0].2, initialIdentity)
        XCTAssertEqual(events[1].1, SIGTERM)
        XCTAssertEqual(events[1].2, initialIdentity)
    }

    // MARK: - P1-7: S_IWGRP Rejection & dirFd-Bound openat Temp Write/Cleanup

    func testRejectsGroupWritableParentDirectories0775And0770() throws {
        let root = try makePrivateTempDir()
        defer { try? FileManager.default.removeItem(at: root) }

        for mode: mode_t in [0o775, 0o770] {
            let sub = root.appendingPathComponent("dir-\(String(mode, radix: 8))", isDirectory: true)
            try FileManager.default.createDirectory(at: sub, withIntermediateDirectories: true)
            XCTAssertEqual(Darwin.chmod(sub.path, mode), 0)

            let targetPath = sub.appendingPathComponent("state.json").path
            XCTAssertThrowsError(try EcoSupervisorFiles.validateTargetPath(targetPath)) { error in
                guard case EcoSupervisorError.insecurePath = error else {
                    return XCTFail("Expected insecurePath for mode \(String(mode, radix: 8)), got \(error)")
                }
            }
            XCTAssertThrowsError(try EcoSupervisorFiles.writeAtomicSecureFile(Data("{}".utf8), to: targetPath)) { error in
                guard case EcoSupervisorError.insecurePath = error else {
                    return XCTFail("Expected insecurePath on write for mode \(String(mode, radix: 8)), got \(error)")
                }
            }
            XCTAssertThrowsError(try EcoSupervisorFiles.removeSecureFile(at: targetPath)) { error in
                guard case EcoSupervisorError.insecurePath = error else {
                    return XCTFail("Expected insecurePath on remove for mode \(String(mode, radix: 8)), got \(error)")
                }
            }
            XCTAssertFalse(FileManager.default.fileExists(atPath: targetPath))
        }

        // Non-group/world-writable owner-owned directories (0700 and 0755) remain accepted.
        for safeMode: mode_t in [0o700, 0o755] {
            let safeDir = root.appendingPathComponent("safe-\(String(safeMode, radix: 8))", isDirectory: true)
            try FileManager.default.createDirectory(at: safeDir, withIntermediateDirectories: true)
            XCTAssertEqual(Darwin.chmod(safeDir.path, safeMode), 0)
            let path = safeDir.appendingPathComponent("state.json").path
            try EcoSupervisorFiles.validateTargetPath(path)
            try EcoSupervisorFiles.writeAtomicSecureFile(Data("{\"ok\":true}\n".utf8), to: path)
            try EcoSupervisorFiles.removeSecureFile(at: path)
        }
    }

    func testOpenatTempWriteSuccessOverwriteAndCleanupOnFailure() throws {
        let dir = try makePrivateTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let target = dir.appendingPathComponent("eco-state.json").path
        let firstPayload = Data("{\"step\":1}\n".utf8)
        let secondPayload = Data("{\"step\":2}\n".utf8)

        try EcoSupervisorFiles.writeAtomicSecureFile(firstPayload, to: target)
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: target)), firstPayload)

        var st = stat()
        XCTAssertEqual(Darwin.lstat(target, &st), 0)
        XCTAssertEqual(st.st_mode & 0o777, 0o600)

        // Overwrite atomically via openat + renameat and verify zero leftover .tmp files.
        try EcoSupervisorFiles.writeAtomicSecureFile(secondPayload, to: target)
        XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: target)), secondPayload)
        XCTAssertEqual(Darwin.lstat(target, &st), 0)
        XCTAssertEqual(st.st_mode & 0o777, 0o600)
        let afterSuccess = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        XCTAssertEqual(afterSuccess, ["eco-state.json"])

        // Read-only parent directory (0500) causes openat creation failure cleanly with zero .tmp files.
        let roDir = dir.appendingPathComponent("readonly", isDirectory: true)
        try FileManager.default.createDirectory(at: roDir, withIntermediateDirectories: true)
        XCTAssertEqual(Darwin.chmod(roDir.path, mode_t(0o500)), 0)
        defer { _ = Darwin.chmod(roDir.path, mode_t(0o700)) }

        let roTarget = roDir.appendingPathComponent("blocked.json").path
        XCTAssertThrowsError(try EcoSupervisorFiles.writeAtomicSecureFile(firstPayload, to: roTarget)) { error in
            guard case EcoSupervisorError.ioFailure = error else {
                return XCTFail("Expected ioFailure for read-only dir openat, got \(error)")
            }
        }
        let roEntries = try FileManager.default.contentsOfDirectory(atPath: roDir.path)
        XCTAssertTrue(roEntries.isEmpty)

        // Target symlink rejected before committing, leaving zero .tmp files.
        let victim = dir.appendingPathComponent("victim.txt")
        try Data("intact".utf8).write(to: victim)
        let symTarget = dir.appendingPathComponent("link.json")
        try FileManager.default.createSymbolicLink(at: symTarget, withDestinationURL: victim)
        XCTAssertThrowsError(try EcoSupervisorFiles.writeAtomicSecureFile(firstPayload, to: symTarget.path)) { error in
            guard case EcoSupervisorError.insecurePath = error else {
                return XCTFail("Expected insecurePath for symlink target, got \(error)")
            }
        }
        XCTAssertEqual(try String(contentsOf: victim, encoding: .utf8), "intact")
        let remainingTmp = try FileManager.default.contentsOfDirectory(atPath: dir.path).filter { $0.hasSuffix(".tmp") }
        XCTAssertTrue(remainingTmp.isEmpty)
    }

    // MARK: - P3-1: Canonicalized Distinct-Path Check

    func testRejectsCanonicalizedCollidingStateAndPausePaths() throws {
        let collidingPairs: [(String, String)] = [
            ("/dir/a", "/dir/./a"),
            ("/dir/a", "/dir/sub/../a"),
            ("/dir/a", "/dir//a"),
            ("relative.json", "./relative.json"),
            ("/tmp/tf-same-file", "/private/tmp/tf-same-file"),
        ]
        for (state, pause) in collidingPairs {
            XCTAssertThrowsError(
                try EcoSupervisorConfig(stateFilePath: state, pauseFilePath: pause),
                "Expected colliding paths '\(state)' and '\(pause)' to be rejected"
            ) { error in
                guard case EcoSupervisorError.invalidConfiguration = error else {
                    return XCTFail("Expected invalidConfiguration for '\(state)' vs '\(pause)', got \(error)")
                }
            }
        }

        // Distinct canonical paths remain valid.
        let distinct = try EcoSupervisorConfig(stateFilePath: "/dir/a", pauseFilePath: "/dir/./b")
        XCTAssertEqual(distinct.stateFilePath, "/dir/a")
        XCTAssertEqual(distinct.pauseFilePath, "/dir/./b")
    }

    // MARK: - P2-8: Daemon Ignores SIGPIPE & Cleans Up Managed Files When Stdout Pipe Closes

    func testDaemonSurvivesClosedStdoutPipeAndCleansUpStateFile() throws {
        let binaryURL = Bundle(for: Self.self).bundleURL
            .deletingLastPathComponent()
            .appendingPathComponent("tf-eco-governor")
        try XCTSkipUnless(
            FileManager.default.isExecutableFile(atPath: binaryURL.path),
            "tf-eco-governor executable not built alongside test bundle"
        )

        let dir = try makePrivateTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let statePath = dir.appendingPathComponent("daemon-state.json").path

        let brokenStdout = Pipe()
        try brokenStdout.fileHandleForReading.close()

        let proc = Process()
        proc.executableURL = binaryURL
        proc.arguments = ["--daemon", "--interval-ms", "100", "--state-file", statePath]
        proc.standardOutput = brokenStdout
        proc.standardError = FileHandle.nullDevice
        try proc.run()
        try brokenStdout.fileHandleForWriting.close()
        defer {
            if proc.isRunning {
                proc.terminate()
                proc.waitUntilExit()
            }
        }

        // Wait up to 3s for the daemon to write stateFile and survive broken stdout on tick 0.
        let deadline = Date().addingTimeInterval(3.0)
        while Date() < deadline && !FileManager.default.fileExists(atPath: statePath) {
            Thread.sleep(forTimeInterval: 0.025)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: statePath), "Daemon should write stateFile even with closed stdout")
        Thread.sleep(forTimeInterval: 0.15)
        XCTAssertTrue(proc.isRunning, "Daemon must ignore SIGPIPE and survive EPIPE without crashing")

        // Send SIGTERM and verify graceful exit (status 0) + defer removal of stateFile.
        XCTAssertEqual(Darwin.kill(proc.processIdentifier, SIGTERM), 0)
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationReason, .exit)
        XCTAssertEqual(proc.terminationStatus, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: statePath), "Defer cleanup must remove stateFile on SIGTERM")
    }
}
