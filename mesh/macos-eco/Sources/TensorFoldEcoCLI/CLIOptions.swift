// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import Foundation
import TensorFoldEco

let maxConfigFileBytes: Int = 1_048_576

enum CLIError: Error, LocalizedError {
    case missingArgument(String)
    case unknownFlag(String)
    case invalidDate(String)
    case invalidInteger(String, String)
    case conflictingFlags(String)
    case fileTooLarge(String, Int)
    case unreadableFile(String, Error)
    case invalidSchedule(String, Error)
    case invalidPolicy(String, Error)

    var errorDescription: String? {
        switch self {
        case .missingArgument(let flag):
            return "Missing value for \(flag)."
        case .unknownFlag(let flag):
            return "Unknown flag: \(flag). Run with --help for usage."
        case .invalidDate(let raw):
            return "Invalid ISO-8601 timestamp '\(raw)' for --at."
        case .invalidInteger(let flag, let raw):
            return "Invalid positive integer '\(raw)' for \(flag)."
        case .conflictingFlags(let detail):
            return detail
        case .fileTooLarge(let path, let limit):
            return "File '\(path)' exceeds maximum allowed size of \(limit) bytes."
        case .unreadableFile(let path, let err):
            return "Failed to read file '\(path)': \(err.localizedDescription)"
        case .invalidSchedule(let path, let err):
            return "Invalid compute window schedule in '\(path)': \(err.localizedDescription)"
        case .invalidPolicy(let path, let err):
            return "Invalid EcoPolicy in '\(path)': \(err.localizedDescription)"
        }
    }
}

struct CLIOptions {
    var runOnce: Bool = false
    var runDaemon: Bool = false
    var showPreflight: Bool = false
    var outputJSON: Bool = false
    var showHelp: Bool = false
    var schedulePath: String?
    var policyPath: String?
    var atDate: Date?
    var intervalMs: Int?
    var stateFilePath: String?
    var pauseFilePath: String?
    var workerPid: Int32?
}

func usageText() -> String {
    """
    tf-eco-governor — TensorFold Apple Silicon Eco Mode Governor

    Usage:
      tf-eco-governor --once [--schedule <path>] [--policy <path>] [--at <ISO8601>]
      tf-eco-governor --daemon [--schedule <path>] [--policy <path>] [--interval-ms <ms>]
                      [--state-file <path>] [--pause-file <path>] [--worker-pid <pid>]
      tf-eco-governor --schedule <path> [--policy <path>] [--at <ISO8601>]
      tf-eco-governor --preflight [--json]
      tf-eco-governor --help

    Options:
      --once                Evaluate live macOS telemetry once and emit EcoDirective JSON.
      --daemon              Run continuously until SIGINT/SIGTERM, emitting directive transitions.
      --interval-ms <ms>    Daemon evaluation interval in ms (default 1000, clamped 100..60000).
      --state-file <path>   Atomic 0600 JSON directive file updated by --daemon and removed on exit.
      --pause-file <path>   Atomic 0600 pause marker toggled on pause/drain (ForgePreemptionGate).
      --worker-pid <pid>    Local same-UID worker PID signaled with SIGUSR1 (drain) / SIGTERM (pause).
      --schedule <path>     Load a ComputeWindowSchedule JSON file (alias: --config).
      --config <path>       Alias for --schedule <path>.
      --policy <path>       Optional EcoPolicy JSON file overriding default guardrails.
      --at <ISO8601>        Evaluate schedule at an explicit UTC/ISO-8601 timestamp (--once only).
      --preflight           Print the defense-in-depth macOS operator preflight checklist.
      --json                With --preflight, format preflight notice as JSON.
      -h, --help            Show this help text.
    """
}

private func parseISO8601(_ value: String) -> Date? {
    let withFractional = ISO8601DateFormatter()
    withFractional.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    if let parsed = withFractional.date(from: value) { return parsed }
    let standard = ISO8601DateFormatter()
    standard.formatOptions = [.withInternetDateTime]
    return standard.date(from: value)
}

func parseArguments(_ args: [String]) throws -> CLIOptions {
    var options = CLIOptions()
    var index = 0
    while index < args.count {
        let arg = args[index]
        switch arg {
        case "--once":
            options.runOnce = true
        case "--daemon":
            options.runDaemon = true
        case "--preflight":
            options.showPreflight = true
        case "--json":
            options.outputJSON = true
        case "-h", "--help":
            options.showHelp = true
        case "--schedule", "--config":
            index += 1
            guard index < args.count else { throw CLIError.missingArgument(arg) }
            options.schedulePath = args[index]
        case "--policy":
            index += 1
            guard index < args.count else { throw CLIError.missingArgument(arg) }
            options.policyPath = args[index]
        case "--at":
            index += 1
            guard index < args.count else { throw CLIError.missingArgument(arg) }
            guard let parsed = parseISO8601(args[index]) else { throw CLIError.invalidDate(args[index]) }
            options.atDate = parsed
        case "--interval-ms":
            index += 1
            guard index < args.count else { throw CLIError.missingArgument(arg) }
            guard let ms = Int(args[index]), ms > 0 else { throw CLIError.invalidInteger(arg, args[index]) }
            options.intervalMs = ms
        case "--state-file":
            index += 1
            guard index < args.count else { throw CLIError.missingArgument(arg) }
            options.stateFilePath = args[index]
        case "--pause-file":
            index += 1
            guard index < args.count else { throw CLIError.missingArgument(arg) }
            options.pauseFilePath = args[index]
        case "--worker-pid":
            index += 1
            guard index < args.count else { throw CLIError.missingArgument(arg) }
            guard let pid = Int32(args[index]), pid > 0 else { throw CLIError.invalidInteger(arg, args[index]) }
            options.workerPid = pid
        default:
            throw CLIError.unknownFlag(arg)
        }
        index += 1
    }
    try validateFlagCombinations(options)
    return options
}

private func validateFlagCombinations(_ options: CLIOptions) throws {
    if options.runDaemon && options.runOnce {
        throw CLIError.conflictingFlags("--daemon cannot be combined with --once.")
    }
    if options.runDaemon && options.atDate != nil {
        throw CLIError.conflictingFlags("--at cannot be combined with --daemon.")
    }
    let hasDaemonOption = options.intervalMs != nil
        || options.stateFilePath != nil
        || options.pauseFilePath != nil
        || options.workerPid != nil
    if hasDaemonOption && !options.runDaemon {
        throw CLIError.conflictingFlags("--interval-ms, --state-file, --pause-file, and --worker-pid require --daemon.")
    }
}

func readBoundedFile(at path: String, maxBytes: Int = maxConfigFileBytes) throws -> Data {
    let url = URL(fileURLWithPath: path)
    if let values = try? url.resourceValues(forKeys: [.fileSizeKey]),
       let fileSize = values.fileSize,
       fileSize > maxBytes {
        throw CLIError.fileTooLarge(path, maxBytes)
    }
    let handle: FileHandle
    do { handle = try FileHandle(forReadingFrom: url) } catch { throw CLIError.unreadableFile(path, error) }
    defer { try? handle.close() }

    var data = Data()
    while data.count <= maxBytes {
        let chunk: Data?
        do { chunk = try handle.read(upToCount: (maxBytes + 1) - data.count) } catch {
            throw CLIError.unreadableFile(path, error)
        }
        guard let chunk, !chunk.isEmpty else { break }
        data.append(chunk)
    }
    if data.count > maxBytes { throw CLIError.fileTooLarge(path, maxBytes) }
    return data
}

func loadSchedule(from path: String) throws -> ComputeWindowSchedule {
    let data = try readBoundedFile(at: path)
    let decoder = JSONDecoder()
    do {
        return try decoder.decode(ComputeWindowSchedule.self, from: data)
    } catch let scheduleError {
        if let windows = try? decoder.decode([ComputeWindow].self, from: data) {
            return ComputeWindowSchedule(windows: windows, defaultMode: .paused)
        }
        throw CLIError.invalidSchedule(path, scheduleError)
    }
}

func loadPolicy(from path: String) throws -> EcoPolicy {
    let data = try readBoundedFile(at: path)
    do { return try JSONDecoder().decode(EcoPolicy.self, from: data) } catch {
        throw CLIError.invalidPolicy(path, error)
    }
}
