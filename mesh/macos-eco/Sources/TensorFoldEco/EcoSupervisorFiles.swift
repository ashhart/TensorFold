// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 TensorFold Contributors

import CTensorFoldPosix
import Darwin
import Foundation

/// Immutable process identity (`uid` + kernel `p_starttime`) used to defeat PID reuse.
public struct ProcessIdentity: Hashable, Sendable, Equatable {
    public let uid: uid_t
    public let startSec: Int
    public let startUsec: Int32

    public init(uid: uid_t, startSec: Int, startUsec: Int32) {
        self.uid = uid
        self.startSec = startSec
        self.startUsec = startUsec
    }
}

/// Errors thrown by `EcoSupervisor` configuration validation or secure file operations.
public enum EcoSupervisorError: Error, Equatable, Sendable, LocalizedError {
    case invalidWorkerPid(Int32)
    case invalidConfiguration(String)
    case insecurePath(String)
    case ioFailure(String)

    public var errorDescription: String? {
        switch self {
        case .invalidWorkerPid(let pid): return "Worker PID (\(pid)) must be a positive integer."
        case .invalidConfiguration(let detail): return "Invalid supervisor configuration: \(detail)"
        case .insecurePath(let detail): return "Refusing insecure supervisor path: \(detail)"
        case .ioFailure(let detail): return "Supervisor I/O failure: \(detail)"
        }
    }
}

/// Secure POSIX file I/O and same-UID process signaling utilities for `EcoSupervisor`.
public enum EcoSupervisorFiles {
    private typealias SplitPath = (directory: String, fileName: String)

    private static func splitPath(_ path: String) throws -> SplitPath {
        guard !path.isEmpty, !path.utf8.contains(0), !path.hasSuffix("/") else {
            throw EcoSupervisorError.insecurePath("Target path must be a non-empty file path without NUL bytes.")
        }
        let directory: String
        let fileName: String
        if let slash = path.lastIndex(of: "/") {
            directory = slash == path.startIndex ? "/" : String(path[..<slash])
            fileName = String(path[path.index(after: slash)...])
        } else {
            directory = "."
            fileName = path
        }
        guard !fileName.isEmpty, fileName != ".", fileName != ".." else {
            throw EcoSupervisorError.insecurePath("Target filename '\(fileName)' is not valid.")
        }
        return SplitPath(directory: directory, fileName: fileName)
    }

    private static func openValidatedParentDirectory(_ directory: String) throws -> Int32 {
        let dirFd = Darwin.open(directory, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard dirFd >= 0 else {
            let err = errno
            throw EcoSupervisorError.insecurePath(
                "Parent directory must exist, be a non-symlink directory, and be accessible (errno \(err))."
            )
        }
        var st = stat()
        guard Darwin.fstat(dirFd, &st) == 0 else {
            let err = errno
            Darwin.close(dirFd)
            throw EcoSupervisorError.ioFailure("fstat on parent directory failed (errno \(err)).")
        }
        guard (st.st_mode & S_IFMT) == S_IFDIR,
              st.st_uid == Darwin.geteuid(),
              (st.st_mode & (S_IWGRP | S_IWOTH)) == 0 else {
            Darwin.close(dirFd)
            throw EcoSupervisorError.insecurePath(
                "Parent directory must be owned by the current user and neither group- nor world-writable."
            )
        }
        return dirFd
    }

    private static func validateExistingTarget(dirFd: Int32, fileName: String) throws {
        var st = stat()
        let rc = Darwin.fstatat(dirFd, fileName, &st, AT_SYMLINK_NOFOLLOW)
        if rc == 0 {
            guard (st.st_mode & S_IFMT) == S_IFREG, st.st_uid == Darwin.geteuid() else {
                throw EcoSupervisorError.insecurePath(
                    "Target must be an owner-owned regular file (symlinks and non-regular files are rejected)."
                )
            }
            return
        }
        if errno != ENOENT {
            throw EcoSupervisorError.insecurePath("Failed to inspect target file (errno \(errno)).")
        }
    }

    /// Validates that `path` lies inside an owner-owned non-symlink directory and is not a symlink.
    public static func validateTargetPath(_ path: String) throws {
        let parts = try splitPath(path)
        let dirFd = try openValidatedParentDirectory(parts.directory)
        defer { Darwin.close(dirFd) }
        try validateExistingTarget(dirFd: dirFd, fileName: parts.fileName)
    }

    /// Atomically writes `data` with mode `0600` inside a validated owner-owned non-symlink directory.
    public static func writeAtomicSecureFile(_ data: Data, to path: String) throws {
        let parts = try splitPath(path)
        let dirFd = try openValidatedParentDirectory(parts.directory)
        defer { Darwin.close(dirFd) }
        try validateExistingTarget(dirFd: dirFd, fileName: parts.fileName)

        let tempName = ".tf-eco-\(Darwin.getpid())-\(randomHex(byteCount: 8)).tmp"
        let tmpFd = tempName.withCString { cName in
            tf_openat_mode(dirFd, cName, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode_t(0o600))
        }
        guard tmpFd >= 0 else {
            throw EcoSupervisorError.ioFailure("Failed to create temp file (errno \(errno)).")
        }

        var committed = false
        var fdOpen = true
        defer {
            if fdOpen { Darwin.close(tmpFd) }
            if !committed { _ = Darwin.unlinkat(dirFd, tempName, 0) }
        }

        var fdStat = stat()
        var atStat = stat()
        guard Darwin.fstat(tmpFd, &fdStat) == 0,
              Darwin.fstatat(dirFd, tempName, &atStat, AT_SYMLINK_NOFOLLOW) == 0,
              fdStat.st_dev == atStat.st_dev,
              fdStat.st_ino == atStat.st_ino,
              (fdStat.st_mode & S_IFMT) == S_IFREG else {
            throw EcoSupervisorError.insecurePath("Temp file identity check failed inside validated directory.")
        }

        guard Darwin.fchmod(tmpFd, mode_t(0o600)) == 0 else {
            throw EcoSupervisorError.ioFailure("fchmod(0600) failed (errno \(errno)).")
        }

        try writeAll(data, to: tmpFd)
        fdOpen = false
        guard Darwin.close(tmpFd) == 0 else {
            throw EcoSupervisorError.ioFailure("close failed on temp file (errno \(errno)).")
        }

        try validateExistingTarget(dirFd: dirFd, fileName: parts.fileName)
        guard Darwin.renameat(dirFd, tempName, dirFd, parts.fileName) == 0 else {
            throw EcoSupervisorError.ioFailure("Atomic renameat failed (errno \(errno)).")
        }
        committed = true
    }

    /// Safely removes an owner-owned regular file inside a validated non-symlink directory.
    public static func removeSecureFile(at path: String) throws {
        let parts = try splitPath(path)
        let dirFd = try openValidatedParentDirectory(parts.directory)
        defer { Darwin.close(dirFd) }

        var st = stat()
        let rc = Darwin.fstatat(dirFd, parts.fileName, &st, AT_SYMLINK_NOFOLLOW)
        if rc != 0 {
            if errno == ENOENT { return }
            throw EcoSupervisorError.insecurePath("Failed to stat file for removal (errno \(errno)).")
        }
        guard (st.st_mode & S_IFMT) == S_IFREG, st.st_uid == Darwin.geteuid() else {
            throw EcoSupervisorError.insecurePath("Refusing to remove non-regular or foreign-owned file.")
        }
        if Darwin.unlinkat(dirFd, parts.fileName, 0) != 0 && errno != ENOENT {
            throw EcoSupervisorError.ioFailure("unlinkat failed (errno \(errno)).")
        }
    }

    /// Queries kernel `uid` and `p_starttime` for a positive PID via `sysctl(KERN_PROC_PID)`.
    public static func lookupProcessIdentity(pid: Int32) -> ProcessIdentity? {
        guard pid > 0 else { return nil }
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, pid]
        var info = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.size
        let rc = Darwin.sysctl(&mib, u_int(mib.count), &info, &size, nil, 0)
        guard rc == 0,
              size == MemoryLayout<kinfo_proc>.size,
              info.kp_proc.p_pid == pid else {
            return nil
        }
        let start = info.kp_proc.p_un.__p_starttime
        return ProcessIdentity(
            uid: info.kp_eproc.e_ucred.cr_uid,
            startSec: Int(start.tv_sec),
            startUsec: Int32(start.tv_usec)
        )
    }

    /// Best-effort same-UID, identity-pinned signal delivery to a validated positive worker PID.
    @discardableResult
    public static func sendSignalSameUID(pid: Int32, signal: Int32, expectedIdentity: ProcessIdentity) -> Bool {
        guard pid > 1, pid != Darwin.getpid() else { return false }
        let euid = Darwin.geteuid()
        guard expectedIdentity.uid == euid,
              let current = lookupProcessIdentity(pid: pid),
              current.uid == euid,
              current == expectedIdentity else {
            return false
        }
        return Darwin.kill(pid, signal) == 0
    }

    private static func writeAll(_ data: Data, to fd: Int32) throws {
        try data.withUnsafeBytes { rawBuffer in
            guard let base = rawBuffer.baseAddress else { return }
            var written = 0
            while written < rawBuffer.count {
                let n = Darwin.write(fd, base.advanced(by: written), rawBuffer.count - written)
                if n > 0 {
                    written += n
                } else if n < 0 && errno == EINTR {
                    continue
                } else {
                    throw EcoSupervisorError.ioFailure("write failed (errno \(errno)).")
                }
            }
        }
    }

    private static func randomHex(byteCount: Int) -> String {
        var bytes = [UInt8](repeating: 0, count: byteCount)
        arc4random_buf(&bytes, bytes.count)
        let digits: [Character] = Array("0123456789abcdef")
        return String(bytes.flatMap { [digits[Int($0 >> 4)], digits[Int($0 & 0x0F)]] })
    }
}
