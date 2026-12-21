//! Opt-in Linux OOM victim preference; malformed values are distinct from unavailable OS support.
const std = @import("std");
const builtin = @import("builtin");

pub const Error = error{ InvalidOomScoreAdj, OomScoreAdjOutOfRange };
pub const Status = enum { disabled, applied, unsupported_os, permission_denied, unavailable };

/// Exact decimal syntax, with an optional minus sign and at least one digit.
pub fn parse(text: []const u8) Error!i16 {
    if (text.len == 0) return error.InvalidOomScoreAdj;
    const digits = if (text[0] == '-') text[1..] else text;
    if (digits.len == 0) return error.InvalidOomScoreAdj;
    for (digits) |ch| if (!std.ascii.isDigit(ch)) return error.InvalidOomScoreAdj;
    const value = std.fmt.parseInt(i16, text, 10) catch return error.OomScoreAdjOutOfRange;
    try validate(value);
    return value;
}

fn validate(value: i16) Error!void {
    if (value < -1000 or value > 1000) return error.OomScoreAdjOutOfRange;
}

/// Open an existing target only; null performs no I/O, including no attempt to open the path.
pub fn applyToPath(io: std.Io, path: []const u8, value: ?i16) Error!Status {
    const n = value orelse return .disabled;
    try validate(n);
    var buf: [6]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
    // Windows file.stat needs read access on the handle; procfs must remain write-only.
    const mode: std.Io.Dir.OpenFileOptions.Mode = if (builtin.os.tag == .windows) .read_write else .write_only;
    const file = std.Io.Dir.cwd().openFile(io, path, .{ .mode = mode }) catch |err| return denied(err);
    defer file.close(io);
    file.writePositionalAll(io, text, 0) catch |err| return denied(err);
    const stat = file.stat(io) catch |err| return denied(err);
    // procfs reports size zero; ordinary files must not retain bytes from a previous longer value.
    if (stat.size > text.len) file.setLength(io, text.len) catch |err| return denied(err);
    return .applied;
}

pub fn applySelf(io: std.Io, value: ?i16) Error!Status {
    const n = value orelse return .disabled;
    try validate(n);
    if (builtin.os.tag != .linux) return .unsupported_os;
    return applyToPath(io, "/proc/self/oom_score_adj", n);
}

fn denied(err: anyerror) Status {
    return switch (err) {
        error.AccessDenied, error.PermissionDenied, error.ReadOnlyFileSystem => .permission_denied,
        else => .unavailable,
    };
}

test {
    _ = @import("oom_score_test.zig");
}
