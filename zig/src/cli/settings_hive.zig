//! Passive adapter for `tensorfold settings hive`; delegates to `tf_myelin_hive_v1` only when `-Dmyelin=true`.
const std = @import("std");
const myelin_opts = @import("myelin_build_options");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const usage =
    \\usage: tensorfold settings hive <status|contribute|fetch|sync|off|interval|help>
    \\
;

const disabled_msg =
    "tensorfold settings hive: Hive is not compiled in this standard zero-Myelin build; " ++
    "install with `install.sh --with-myelin` or rebuild with `zig build -Dmyelin=true`\n";

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

/// Runs `tensorfold settings ...` with full process Init (`args` is argv after `settings`).
pub fn runInit(init: std.process.Init, args: []const [:0]const u8) u8 {
    if (args.len == 0) {
        Io.File.stderr().writeStreamingAll(init.io, usage) catch {};
        return 2;
    }
    if (eq(args[0], "--help") or eq(args[0], "-h") or eq(args[0], "help")) {
        Io.File.stdout().writeStreamingAll(init.io, usage) catch {};
        return 0;
    }
    if (!eq(args[0], "hive")) {
        Io.File.stderr().writeStreamingAll(init.io, "tensorfold settings: unknown topic; expected `hive`\n") catch {};
        return 2;
    }
    if (comptime myelin_opts.has_hive_v1) {
        return @import("tf_myelin_hive_v1").run(init, args[1..]);
    }
    Io.File.stderr().writeStreamingAll(init.io, disabled_msg) catch {};
    return 2;
}

/// Runs `tensorfold settings ...` against explicit stdout/stderr writers (`args` is argv after `settings`).
pub fn runWithWriters(
    a: Allocator,
    io: Io,
    env: *const std.process.Environ.Map,
    args: []const []const u8,
    out: *Io.Writer,
    err: *Io.Writer,
) u8 {
    if (args.len == 0) {
        err.writeAll(usage) catch {};
        return 2;
    }
    if (eq(args[0], "--help") or eq(args[0], "-h") or eq(args[0], "help")) {
        out.writeAll(usage) catch {};
        return 0;
    }
    if (!eq(args[0], "hive")) {
        err.writeAll("tensorfold settings: unknown topic; expected `hive`\n") catch {};
        return 2;
    }
    if (comptime myelin_opts.has_hive_v1) {
        return @import("tf_myelin_hive_v1").runWithWriters(a, io, env, args[1..], out, err);
    }
    err.writeAll(disabled_msg) catch {};
    return 2;
}
