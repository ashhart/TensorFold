// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Darwin
import Dispatch
import Foundation
import TensorFoldEco

private final class LockedResultBox: @unchecked Sendable {
    private let lock = NSLock()
    private var result: Result<Void, Error> = .success(())

    func set(_ value: Result<Void, Error>) {
        lock.lock()
        result = value
        lock.unlock()
    }

    func get() throws {
        lock.lock()
        defer { lock.unlock() }
        try result.get()
    }
}

private func buildGovernor(options: CLIOptions) throws -> EcoGovernor {
    let schedule: ComputeWindowSchedule
    if let path = options.schedulePath {
        schedule = try loadSchedule(from: path)
    } else {
        schedule = ComputeWindowSchedule(windows: [], defaultMode: .eco)
    }

    let policy: EcoPolicy
    if let policyPath = options.policyPath {
        policy = try loadPolicy(from: policyPath)
    } else {
        policy = EcoPolicy()
    }

    return EcoGovernor(schedule: schedule, policy: policy)
}

private func runDaemon(governor: EcoGovernor, options: CLIOptions) throws -> Int32 {
    let config = try EcoSupervisorConfig(
        intervalMs: options.intervalMs ?? EcoSupervisorConfig.defaultIntervalMs,
        stateFilePath: options.stateFilePath,
        pauseFilePath: options.pauseFilePath,
        workerPid: options.workerPid
    )

    Darwin.signal(SIGINT, SIG_IGN)
    Darwin.signal(SIGTERM, SIG_IGN)
    Darwin.signal(SIGPIPE, SIG_IGN)

    let semaphore = DispatchSemaphore(value: 0)
    let resultBox = LockedResultBox()

    let task = Task {
        let supervisor = EcoSupervisor(
            governor: governor,
            config: config,
            onDirective: { directive, previous in
                guard previous == nil || directive != previous else { return }
                if let payload = try? EcoSupervisor.encodeDirective(directive) {
                    try? FileHandle.standardOutput.write(contentsOf: payload)
                }
            }
        )
        do {
            try await supervisor.run()
            resultBox.set(.success(()))
        } catch {
            resultBox.set(.failure(error))
        }
        semaphore.signal()
    }

    let signalQueue = DispatchQueue(label: "tensorfold.eco.signals")
    let sigIntSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: signalQueue)
    sigIntSource.setEventHandler { task.cancel() }
    sigIntSource.resume()

    let sigTermSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: signalQueue)
    sigTermSource.setEventHandler { task.cancel() }
    sigTermSource.resume()

    semaphore.wait()
    sigIntSource.cancel()
    sigTermSource.cancel()

    try resultBox.get()
    return 0
}

private func run() throws -> Int32 {
    let rawArgs = Array(CommandLine.arguments.dropFirst())
    if rawArgs.isEmpty {
        print(usageText())
        return 0
    }

    let options = try parseArguments(rawArgs)

    if options.showHelp {
        print(usageText())
        return 0
    }

    if options.showPreflight {
        let notice = PreflightNotice.standard
        if options.outputJSON {
            print(try notice.formattedJSON(prettyPrinted: true))
        } else {
            print(notice.formattedText())
        }
        return 0
    }

    if options.runDaemon {
        let governor = try buildGovernor(options: options)
        return try runDaemon(governor: governor, options: options)
    }

    if options.runOnce || options.schedulePath != nil {
        let governor = try buildGovernor(options: options)
        let evaluationDate = options.atDate ?? Date()
        let directive = governor.evaluateLive(reader: SystemTelemetryReader(), at: evaluationDate)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let jsonData = try encoder.encode(directive)
        print(String(decoding: jsonData, as: UTF8.self))
        return 0
    }

    print(usageText())
    return 0
}

do {
    let exitCode = try run()
    exit(exitCode)
} catch {
    let message = "Error: \(error.localizedDescription)\n"
    if let data = message.data(using: .utf8) {
        try? FileHandle.standardError.write(contentsOf: data)
    }
    exit(EXIT_FAILURE)
}
