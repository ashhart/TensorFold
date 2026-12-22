//! DeepSeek-V4.1 sibling detection, hardware auto-fit defaults, and env bridging for `tensorfold run`.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const dsv41_handoff = @import("dsv41_handoff.zig");
const hub = @import("hub.zig");
const sys = @import("sys");
const Machine = sys.machine.Machine;

/// True when the planned model is a DeepSeek-V4.1 checkpoint (local config, alias, or repo id).
pub fn isDeepSeekV41Target(
    a: Allocator,
    io: std.Io,
    local_dir: ?[]const u8,
    matched_alias: ?[]const u8,
    target: []const u8,
) bool {
    if (local_dir) |dir| if (dsv41_handoff.isDeepSeekV41Dir(a, io, dir)) return true;
    if (matched_alias) |al| if (std.mem.eql(u8, al, "deepseek-v4.1-flash")) return true;
    return containsIgnoreCase(target, "deepseek-v4.1") or containsIgnoreCase(target, "deepseek_v41");
}

/// Resolves sibling `tensorfold-dsv41` beside `base_exe`, running exe realpath, or `PATH`.
pub fn resolveForRun(
    a: Allocator,
    io: std.Io,
    env: ?*const std.process.Environ.Map,
    base_exe: []const u8,
    override: ?[]const u8,
) !?[]const u8 {
    if (override) |explicit| return explicit;
    if (comptime builtin.os.tag == .windows) return null;
    const running_exe = std.process.executablePathAlloc(io, a) catch null;
    const self_exe = if (running_exe) |p| p else base_exe;
    const self_dir = std.fs.path.dirname(base_exe) orelse std.fs.path.dirname(self_exe);
    const path_env = hub.envValue(env, "PATH");
    return try dsv41_handoff.resolveExecutable(a, io, self_dir, self_exe, path_env);
}

/// Returns usable GPU memory budget in bytes for DeepSeek-V4.1 auto-fit sizing.
pub fn usableBytes(mc: *const Machine) u64 {
    return if (mc.gpu_limit > 0) mc.gpu_limit else mc.memory;
}

/// Appends hardware-fitted KV and prefix-cache defaults without overriding explicit CLI flags.
pub fn appendAutoFitFlags(
    a: Allocator,
    out: *std.ArrayList([]const u8),
    mc: *const Machine,
    context_given: bool,
    parallel_given: bool,
) !void {
    const fit = dsv41_handoff.autoFitDefaults(usableBytes(mc));
    if (!parallel_given) {
        try out.appendSlice(a, &.{ "--parallel", try std.fmt.allocPrint(a, "{d}", .{fit.parallel}) });
    }
    if (!context_given) {
        try out.appendSlice(a, &.{ "--context", try std.fmt.allocPrint(a, "{d}", .{fit.context}) });
    }
    try out.appendSlice(a, &.{ "--prompt-cache-gib", try std.fmt.allocPrint(a, "{d}", .{fit.prompt_cache_gib}) });
}

/// Spawns `argv`, auto-bridging `TF_EXPERIMENTAL=deepseek` (only if unset) when targeting `tensorfold-dsv41`.
pub fn spawnChild(
    a: Allocator,
    io: std.Io,
    env: ?*const std.process.Environ.Map,
    argv: []const []const u8,
    uses_dsv41: bool,
) !u8 {
    var bridged: ?dsv41_handoff.HandoffEnv = if (uses_dsv41) try dsv41_handoff.buildHandoffEnv(a, env, false) else null;
    defer if (bridged) |*b| b.deinit();
    const environ_map: ?*const std.process.Environ.Map = if (bridged) |*b| &b.environ_map else env;
    var child = try std.process.spawn(io, .{ .argv = argv, .environ_map = environ_map });
    defer child.kill(io);
    const term = try child.wait(io);
    return switch (term) {
        .exited => |code| @intCast(@min(code, 255)),
        .signal => |sig| 128 + @as(u8, @intCast(@min(@backingInt(sig), 127))),
        else => 1,
    };
}

/// Formats an optional byte count as `N.N GiB` or `"unknown"`.
pub fn formatMemory(buf: *[32]u8, maybe_bytes: ?u64) []const u8 {
    const bytes = maybe_bytes orelse return "unknown";
    const gib: f64 = @as(f64, @floatFromInt(bytes)) / @as(f64, @floatFromInt(sys.machine.gib));
    return std.fmt.bufPrint(buf, "{d:.1} GiB", .{gib}) catch "unknown";
}

/// Resolves the default `tensorfold-native` sibling executable for `tensorfold run`.
pub fn defaultExe(a: Allocator, io: std.Io) ![]const u8 {
    const current = std.process.executablePathAlloc(io, a) catch return "tensorfold";
    const name = std.fs.path.basename(current);
    const sibling = if (std.ascii.eqlIgnoreCase(name, "tensorfold")) "tensorfold-native" else if (std.ascii.eqlIgnoreCase(name, "tensorfold.exe")) "tensorfold-native.exe" else return current;
    const dir = std.fs.path.dirname(current) orelse ".";
    const cand = if (std.ascii.eqlIgnoreCase(std.fs.path.basename(dir), "bin"))
        try std.fs.path.join(a, &.{ std.fs.path.dirname(dir) orelse ".", "native", "bin", sibling })
    else
        try std.fs.path.join(a, &.{ dir, sibling });
    const stat = std.Io.Dir.cwd().statFile(io, cand, .{}) catch return current;
    return if (stat.kind == .file or stat.kind == .sym_link) cand else current;
}

/// Resolves post-pull launch executable, upgrading to sibling `tensorfold-dsv41` when newly pulled.
pub fn resolvePostPull(
    a: Allocator,
    io: std.Io,
    env: ?*const std.process.Environ.Map,
    base_exe: []const u8,
    override: ?[]const u8,
    resolved_dir: []const u8,
    target: []const u8,
    already_dsv41: bool,
    prev_exe: ?[]const u8,
) !struct { exe: []const u8, uses_dsv41: bool } {
    if (already_dsv41) return .{ .exe = prev_exe orelse base_exe, .uses_dsv41 = true };
    if (isDeepSeekV41Target(a, io, resolved_dir, null, target)) {
        if (try resolveForRun(a, io, env, base_exe, override)) |dsv41_path| {
            return .{ .exe = dsv41_path, .uses_dsv41 = true };
        }
    }
    return .{ .exe = base_exe, .uses_dsv41 = false };
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}
