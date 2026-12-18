//! Atomic spill file publisher and startup directory scanner for KV offload tier storage.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const key_mod = @import("key.zig");
const envelope = @import("envelope.zig");

pub const SpillKey = key_mod.SpillKey;
pub const KvDtype = key_mod.KvDtype;

pub const lock_file_name = ".kv-offload-tier.lock";

pub const ScannedPage = struct {
    key: SpillKey,
    disk_bytes: u64,
    mtime_ns: i128,
};

pub const ScanReport = struct {
    pages: std.ArrayList(ScannedPage) = .empty,
    stray_tmp_cleaned: u64 = 0,

    pub fn deinit(self: *ScanReport, allocator: Allocator) void {
        self.pages.deinit(allocator);
        self.* = undefined;
    }
};

fn scannedLessThan(_: void, a: ScannedPage, b: ScannedPage) bool {
    if (a.mtime_ns != b.mtime_ns) return a.mtime_ns < b.mtime_ns;
    return key_mod.keyLessThan(a.key, b.key);
}

/// Owns the exclusive directory lock and publishes spill files via temp write, fsync, close, and atomic rename.
pub const FilePool = struct {
    io: Io,
    dir: Io.Dir,
    lock_file: Io.File,
    tmp_seq: u64 = 0,

    pub fn init(io: Io, dir: Io.Dir) !FilePool {
        const lock_file = try dir.createFile(io, lock_file_name, .{
            .truncate = false,
            .lock = .exclusive,
            .lock_nonblocking = true,
        });
        return .{ .io = io, .dir = dir, .lock_file = lock_file };
    }

    pub fn deinit(self: *FilePool) void {
        self.lock_file.unlock(self.io);
        self.lock_file.close(self.io);
        self.* = undefined;
    }

    pub fn unlinkFile(self: *FilePool, name: []const u8) bool {
        self.dir.deleteFile(self.io, name) catch |err| switch (err) {
            error.FileNotFound => return true,
            else => return false,
        };
        return true;
    }

    pub fn unlinkKey(self: *FilePool, key: SpillKey) bool {
        const name = envelope.fileNameForKey(key);
        return self.unlinkFile(&name);
    }

    /// Scans existing spill files in deterministic `(mtime_ns, key)` order and cleans stray `.tmp` artifacts.
    pub fn scanDirectory(self: *FilePool, allocator: Allocator, unlink_stray_tmp: bool) !ScanReport {
        var report = ScanReport{};
        errdefer report.deinit(allocator);
        var stray_tmps: std.ArrayList([]u8) = .empty;
        defer {
            for (stray_tmps.items) |name| allocator.free(name);
            stray_tmps.deinit(allocator);
        }
        var it = self.dir.iterate();
        while (try it.next(self.io)) |entry| {
            if (entry.kind != .file) continue;
            if (std.mem.endsWith(u8, entry.name, ".tmp")) {
                if (unlink_stray_tmp) {
                    const copy = try allocator.dupe(u8, entry.name);
                    errdefer allocator.free(copy);
                    try stray_tmps.append(allocator, copy);
                }
                continue;
            }
            if (entry.name.len != envelope.file_name_len or
                !std.mem.endsWith(u8, entry.name, envelope.file_extension))
            {
                continue;
            }
            const key = key_mod.parseHex(entry.name[0..64]) catch continue;
            const stat = self.dir.statFile(
                self.io,
                entry.name,
                .{ .follow_symlinks = false },
            ) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            if (stat.kind != .file) continue;
            try report.pages.append(allocator, .{
                .key = key,
                .disk_bytes = stat.size,
                .mtime_ns = @as(i128, stat.mtime.toNanoseconds()),
            });
        }
        for (stray_tmps.items) |tmp_name| {
            self.dir.deleteFile(self.io, tmp_name) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            report.stray_tmp_cleaned += 1;
        }
        std.mem.sort(ScannedPage, report.pages.items, {}, scannedLessThan);
        return report;
    }

    /// Writes a sealed envelope atomically to a unique temp file, syncs, closes, and renames into place.
    pub fn writeAtomicEnvelope(self: *FilePool, key: SpillKey, kv_dtype: KvDtype, payload: []const u8) !void {
        const header = envelope.encodeHeader(key, kv_dtype, payload);
        const final_name = envelope.fileNameForKey(key);
        const hex = key_mod.formatHex(key);
        var tmp_buf: [96]u8 = undefined;
        var tmp_name: []const u8 = undefined;
        const tmp_file = while (true) {
            self.tmp_seq = std.math.add(u64, self.tmp_seq, 1) catch return error.TempNameExhausted;
            tmp_name = try std.fmt.bufPrint(&tmp_buf, "{s}.{x}.tmp", .{ hex, self.tmp_seq });
            break self.dir.createFile(self.io, tmp_name, .{ .exclusive = true, .truncate = false }) catch |err| {
                if (err == error.PathAlreadyExists) continue;
                return err;
            };
        };
        self.publishTempFile(tmp_file, tmp_name, &final_name, &header, payload) catch |err| {
            _ = self.unlinkFile(tmp_name);
            return err;
        };
    }

    fn publishTempFile(
        self: *FilePool,
        tmp_file: Io.File,
        tmp_name: []const u8,
        final_name: []const u8,
        header: []const u8,
        payload: []const u8,
    ) !void {
        {
            defer tmp_file.close(self.io);
            try tmp_file.writePositionalAll(self.io, header, 0);
            if (payload.len > 0) try tmp_file.writePositionalAll(self.io, payload, header.len);
            try tmp_file.sync(self.io);
        }
        try self.dir.rename(tmp_name, self.dir, final_name, self.io);
    }
};
