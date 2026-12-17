const std = @import("std");
const Io = std.Io;

/// Owns the directory lock through scan, temporary-file cleanup, publication, and store shutdown.
pub const Writer = struct {
    io: Io,
    dir: Io.Dir,
    lock: Io.File,
    sequence: u64 = 0,
    orphan_bytes: u64 = 0,
    cleanup_failed: bool = false,

    pub fn init(io: Io, dir: Io.Dir) !Writer {
        const lock = try dir.createFile(io, ".kv-brain.lock", .{
            .truncate = false,
            .lock = .exclusive,
            .lock_nonblocking = true,
        });
        return .{ .io = io, .dir = dir, .lock = lock };
    }

    pub fn deinit(self: *Writer) void {
        self.lock.unlock(self.io);
        self.lock.close(self.io);
    }

    pub fn write(self: *Writer, hex: []const u8, final: []const u8, header: []const u8, payload: []const u8) !void {
        var buffer: [96]u8 = undefined;
        var name: []const u8 = undefined;
        const tmp = while (true) {
            self.sequence = std.math.add(u64, self.sequence, 1) catch return error.TempNameExhausted;
            name = try std.fmt.bufPrint(&buffer, "{s}.{x}.tmp", .{ hex, self.sequence });
            break self.dir.createFile(self.io, name, .{ .exclusive = true, .truncate = false }) catch |err| {
                if (err == error.PathAlreadyExists) continue;
                return err;
            };
        };
        self.publish(tmp, name, final, header, payload) catch |err| {
            self.dir.deleteFile(self.io, name) catch |unlink_err| switch (unlink_err) {
                error.FileNotFound => {},
                else => {
                    self.cleanup_failed = true;
                    const stat = self.dir.statFile(self.io, name, .{}) catch {
                        self.orphan_bytes = std.math.maxInt(u64);
                        return error.TempCleanupFailed;
                    };
                    self.orphan_bytes +|= stat.size;
                    return error.TempCleanupFailed;
                },
            };
            return err;
        };
    }

    fn publish(self: *Writer, tmp: Io.File, name: []const u8, final: []const u8, header: []const u8, payload: []const u8) !void {
        {
            defer tmp.close(self.io);
            try tmp.writePositionalAll(self.io, header, 0);
            if (payload.len > 0) try tmp.writePositionalAll(self.io, payload, header.len);
            try tmp.sync(self.io);
        }
        try self.dir.rename(name, self.dir, final, self.io);
    }
};
