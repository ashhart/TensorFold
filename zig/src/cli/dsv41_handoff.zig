//! Transparent `tensorfold serve` handoff to a sibling `tensorfold-dsv41` executable for `deepseek_v41`.
const std = @import("std");
const builtin = @import("builtin");
const refusal_hints = @import("refusal_hints.zig");
const Allocator = std.mem.Allocator;

pub const binary_name = "tensorfold-dsv41";
pub const experimental_env_key = "TF_EXPERIMENTAL";
pub const experimental_env_value = "deepseek";
pub const config_limit: usize = 64 << 20;

/// Hardware-aware default serving budget for DeepSeek-V4.1 handoff.
pub const AutoFitDefaults = struct { parallel: u32, context: u32, prompt_cache_gib: u32 };

/// Selects conservative KV and prefix-cache defaults scaled to usable GPU/unified memory.
pub fn autoFitDefaults(usable_bytes: u64) AutoFitDefaults {
    const gib: u64 = 1 << 30;
    if (usable_bytes >= 192 * gib) return .{ .parallel = 1, .context = 65536, .prompt_cache_gib = 4 };
    if (usable_bytes >= 112 * gib) return .{ .parallel = 1, .context = 32768, .prompt_cache_gib = 2 };
    return .{ .parallel = 1, .context = 32768, .prompt_cache_gib = 1 };
}

/// Child environment prepared for sibling `tensorfold-dsv41` handoff.
pub const HandoffEnv = struct {
    environ_map: std.process.Environ.Map,
    bridged_experimental: bool,

    pub fn deinit(self: *HandoffEnv) void {
        self.environ_map.deinit();
    }
};

/// Clones `env`, adding `TF_EXPERIMENTAL=deepseek` when it is absent, unless `flagged`: the child reads --experimental.
pub fn buildHandoffEnv(a: Allocator, env: ?*const std.process.Environ.Map, flagged: bool) !HandoffEnv {
    var environ_map: std.process.Environ.Map = .init(a);
    errdefer environ_map.deinit();
    if (env) |src| {
        var it = src.iterator();
        while (it.next()) |entry| try environ_map.put(entry.key_ptr.*, entry.value_ptr.*);
    }
    if (!flagged and environ_map.get(experimental_env_key) == null) {
        try environ_map.put(experimental_env_key, experimental_env_value);
        return .{ .environ_map = environ_map, .bridged_experimental = true };
    }
    return .{ .environ_map = environ_map, .bridged_experimental = false };
}

test {
    _ = @import("dsv41_handoff_identity_test.zig");
}

pub const Decision = union(enum) {
    passthrough,
    handoff: []u8,
    missing: []u8,

    pub fn deinit(self: Decision, a: Allocator) void {
        switch (self) {
            .passthrough => {},
            .handoff => |p| a.free(p),
            .missing => |m| a.free(m),
        }
    }
};

/// Returns true iff `bytes` is a JSON object whose top-level `model_type` string is `"deepseek_v41"`.
pub fn isDeepSeekV41Config(a: Allocator, bytes: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const mt = parsed.value.object.get("model_type") orelse return false;
    return mt == .string and std.mem.eql(u8, mt.string, "deepseek_v41");
}

/// Reads `dir/config.json` within `config_limit` and checks whether its top-level `model_type` is `deepseek_v41`.
pub fn isDeepSeekV41Dir(a: Allocator, io: std.Io, dir: []const u8) bool {
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return false;
    defer a.free(path);
    const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    if (stat.kind != .file or stat.size > config_limit) return false;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(config_limit)) catch return false;
    defer a.free(bytes);
    return isDeepSeekV41Config(a, bytes);
}

/// Executable filename for `tensorfold-dsv41` on `os_tag`.
pub fn siblingExeName(os_tag: std.Target.Os.Tag) []const u8 {
    return if (os_tag == .windows) binary_name ++ ".exe" else binary_name;
}

const Identity = struct {
    device: u64,
    inode: u64,

    fn read(file: std.Io.File) !Identity {
        switch (builtin.os.tag) {
            .linux => {
                const linux = std.os.linux;
                var stat: linux.Statx = std.mem.zeroes(linux.Statx);
                const rc = linux.statx(file.handle, "", linux.AT.EMPTY_PATH, .{ .INO = true }, &stat);
                if (linux.errno(rc) != .SUCCESS or !stat.mask.INO) return error.ExecutableIdentityUnavailable;
                return .{ .device = (@as(u64, stat.dev_major) << 32) | stat.dev_minor, .inode = stat.ino };
            },
            .macos => {
                var stat: std.c.Stat = undefined;
                if (std.c.fstat(file.handle, &stat) != 0) return error.ExecutableIdentityUnavailable;
                return .{ .device = @as(u32, @bitCast(stat.dev)), .inode = stat.ino };
            },
            else => return error.ExecutableIdentityUnavailable,
        }
    }

    fn same(self: Identity, other: Identity) bool {
        return self.device == other.device and self.inode == other.inode;
    }
};

fn tryDir(a: Allocator, io: std.Io, dir: []const u8, self_identity: Identity) !?[]u8 {
    if (dir.len == 0) return null;
    const candidate = try std.fs.path.join(a, &.{ dir, siblingExeName(builtin.os.tag) });
    if (usable(io, candidate, self_identity)) return candidate;
    a.free(candidate);
    return null;
}

fn usable(io: std.Io, candidate: []const u8, self_identity: Identity) bool {
    const before = std.Io.Dir.cwd().statFile(io, candidate, .{}) catch return false;
    if (before.kind != .file) return false;
    const file = std.Io.Dir.cwd().openFile(io, candidate, .{ .path_only = true }) catch return false;
    defer file.close(io);
    const stat = file.stat(io) catch return false;
    if (stat.kind != .file or (stat.permissions.toMode() & 0o111) == 0) return false;
    std.Io.Dir.cwd().access(io, candidate, .{ .execute = true }) catch return false;
    const identity = Identity.read(file) catch return false;
    return !self_identity.same(identity);
}

/// Resolves `tensorfold-dsv41` beside `self_dir`, `self_exe` realpath, then `PATH`, avoiding self-exec.
pub fn resolveExecutable(a: Allocator, io: std.Io, self_dir: ?[]const u8, self_exe: ?[]const u8, path_env: ?[]const u8) !?[]u8 {
    if (comptime builtin.os.tag == .windows) return null;
    const exe = self_exe orelse return null;
    const self_file = std.Io.Dir.cwd().openFile(io, exe, .{ .path_only = true }) catch return null;
    defer self_file.close(io);
    const stat = self_file.stat(io) catch return null;
    if (stat.kind != .file) return null;
    const self_identity = Identity.read(self_file) catch return null;

    if (self_dir) |d| {
        if (try tryDir(a, io, d, self_identity)) |found| return found;
    }
    if (std.Io.Dir.cwd().realPathFileAlloc(io, exe, a)) |real_exe| {
        defer a.free(real_exe);
        if (std.fs.path.dirname(real_exe)) |real_dir| {
            const same_dir = if (self_dir) |d| std.mem.eql(u8, d, real_dir) else false;
            if (!same_dir) {
                if (try tryDir(a, io, real_dir, self_identity)) |found| return found;
            }
        }
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {},
    }
    if (path_env) |p| {
        var it = std.mem.splitScalar(u8, p, std.fs.path.delimiter);
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            if (try tryDir(a, io, dir, self_identity)) |found| return found;
        }
    }
    return null;
}

/// Builds `[exe_path] ++ user_args` for transparent handoff while preserving every original CLI argument.
pub fn buildArgv(a: Allocator, exe_path: []const u8, user_args: []const []const u8) ![]const []const u8 {
    const out = try a.alloc([]const u8, user_args.len + 1);
    out[0] = exe_path;
    @memcpy(out[1..], user_args);
    return out;
}

fn osKind(os_tag: std.Target.Os.Tag) refusal_hints.OsKind {
    return switch (os_tag) {
        .macos => .macos,
        .linux => .linux,
        .windows => .windows,
        else => .other,
    };
}

/// Actionable platform-aware message when `deepseek_v41` cannot be handed off to `tensorfold-dsv41`.
pub fn missingBinaryMessage(a: Allocator, os_tag: std.Target.Os.Tag, model_arg: []const u8) ![]u8 {
    const quoted_model: ?[]u8 = if (model_arg.len > 0)
        try refusal_hints.shellQuoteAlloc(a, osKind(os_tag), model_arg)
    else
        null;
    defer if (quoted_model) |q| a.free(q);
    const model = quoted_model orelse "<MODEL_DIR>";
    return switch (os_tag) {
        .macos => std.fmt.allocPrint(a, "deepseek_v41 checkpoints are served by tensorfold-dsv41 (not found beside tensorfold or in PATH). Official macOS releases (`packaging/install.sh` or Homebrew) bundle tensorfold-dsv41 beside tensorfold for automatic handoff; or build from source with `zig build dsv41-metal-serve`, then run: TF_EXPERIMENTAL=deepseek tensorfold-dsv41 serve {s} --parallel 1 --context 32768 --prompt-cache-gib 1. See docs/recipes/deepseek-v41-metal.md (Linux CUDA: docs/recipes/deepseek-v41-cuda.md)", .{model}),
        .linux => std.fmt.allocPrint(a, "deepseek_v41 checkpoints are served by tensorfold-dsv41 (not found beside tensorfold or in PATH). Official Linux CUDA releases (`packaging/install.sh` when bundled) install tensorfold-dsv41 beside tensorfold for automatic handoff; or build from source with `zig build dsv41-serve` (macOS Metal: `zig build dsv41-metal-serve`), then run: TF_EXPERIMENTAL=deepseek tensorfold-dsv41 serve {s} --parallel 1 --context 32768 --prompt-cache-gib 1. See docs/recipes/deepseek-v41-cuda.md (macOS Metal: docs/recipes/deepseek-v41-metal.md)", .{model}),
        else => std.fmt.allocPrint(a, "deepseek_v41 checkpoints are served by tensorfold-dsv41 on macOS Metal (`zig build dsv41-metal-serve`) or Linux CUDA (`zig build dsv41-serve`); native serving is not available on this OS. On macOS or Linux run: TF_EXPERIMENTAL=deepseek tensorfold-dsv41 serve {s} --parallel 1 --context 32768 --prompt-cache-gib 1. See docs/recipes/deepseek-v41-metal.md and docs/recipes/deepseek-v41-cuda.md", .{model}),
    };
}

/// Decides whether `serve` passes through, hands off to `tensorfold-dsv41`, or prints a fallback message.
pub fn decide(
    a: Allocator,
    io: std.Io,
    serves_dsv41: bool,
    dir: []const u8,
    model_arg: []const u8,
    self_dir: ?[]const u8,
    self_exe: ?[]const u8,
    path_env: ?[]const u8,
    os_tag: std.Target.Os.Tag,
) !Decision {
    if (serves_dsv41) return .passthrough;
    if (!isDeepSeekV41Dir(a, io, dir)) return .passthrough;
    if (os_tag == .windows) return .{ .missing = try missingBinaryMessage(a, os_tag, model_arg) };
    if (try resolveExecutable(a, io, self_dir, self_exe, path_env)) |exe_path| return .{ .handoff = exe_path };
    return .{ .missing = try missingBinaryMessage(a, os_tag, model_arg) };
}

/// Replaces the current Unix process with `exe_path`, its environment `buildHandoffEnv`'s.
pub fn exec(
    a: Allocator,
    io: std.Io,
    exe_path: []const u8,
    user_args: []const []const u8,
    environ_map: *const std.process.Environ.Map,
    flagged: bool,
) !u8 {
    if (comptime builtin.os.tag == .windows) return error.UnsupportedPlatform;
    const argv = try buildArgv(a, exe_path, user_args);
    var handoff_env = try buildHandoffEnv(a, environ_map, flagged);
    defer handoff_env.deinit();
    return std.process.replace(io, .{ .exe = .{ .path = .cwd() }, .argv = argv, .environ_map = &handoff_env.environ_map });
}

test "dsv41 handoff: isDeepSeekV41Config matches exact top-level model_type only" {
    const a = std.testing.allocator;
    try std.testing.expect(isDeepSeekV41Config(a, "{\"model_type\":\"deepseek_v41\"}"));
    try std.testing.expect(isDeepSeekV41Config(a, "{\n  \"architectures\": [\"DeepseekV41ForCausalLM\"],\n  \"model_type\": \"deepseek_v41\",\n  \"text_config\": {\"model_type\": \"deepseek_v41_text\"}\n}"));
    try std.testing.expect(!isDeepSeekV41Config(a, "{\"model_type\":\"deepseek_v4\"}"));
    try std.testing.expect(!isDeepSeekV41Config(a, "{\"model_type\":\"qwen4_exp\"}"));
    try std.testing.expect(!isDeepSeekV41Config(a, "{\"text_config\":{\"model_type\":\"deepseek_v41\"}}"));
    try std.testing.expect(!isDeepSeekV41Config(a, "{\"model_type\":41}"));
    try std.testing.expect(!isDeepSeekV41Config(a, "[]"));
    try std.testing.expect(!isDeepSeekV41Config(a, "{not json"));
}

test "dsv41 handoff: sibling resolution prefers exe dir, falls back to PATH, skips empty PATH and self" {
    if (comptime builtin.os.tag == .windows) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try tmp.dir.createDir(io, "self_bin", .default_dir);
    try tmp.dir.createDir(io, "path_bin", .default_dir);
    try tmp.dir.createDir(io, "nonexec_bin", .default_dir);
    try tmp.dir.createDir(io, "dir_clash", .default_dir);
    try tmp.dir.createDir(io, "dir_clash/tensorfold-dsv41", .default_dir);

    const self_dir = try std.fs.path.join(a, &.{ root, "self_bin" });
    defer a.free(self_dir);
    const path_dir = try std.fs.path.join(a, &.{ root, "path_bin" });
    defer a.free(path_dir);
    const nonexec_dir = try std.fs.path.join(a, &.{ root, "nonexec_bin" });
    defer a.free(nonexec_dir);
    const dir_clash = try std.fs.path.join(a, &.{ root, "dir_clash" });
    defer a.free(dir_clash);

    try tmp.dir.writeFile(io, .{ .sub_path = "self_bin/tensorfold", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(io, .{ .sub_path = "path_bin/tensorfold-dsv41", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
    try tmp.dir.writeFile(io, .{ .sub_path = "nonexec_bin/tensorfold-dsv41", .data = "not exec\n", .flags = .{ .permissions = .fromMode(0o644) } });

    const self_exe = try std.fs.path.join(a, &.{ self_dir, "tensorfold" });
    defer a.free(self_exe);
    const expected_path = try std.fs.path.join(a, &.{ path_dir, "tensorfold-dsv41" });
    defer a.free(expected_path);

    // Non-executable files, directories, and empty PATH entries are ignored; PATH fallback finds path_bin.
    const bad_path = try std.fmt.allocPrint(a, ":{s}:{s}", .{ nonexec_dir, dir_clash });
    defer a.free(bad_path);
    try std.testing.expectEqual(@as(?[]u8, null), try resolveExecutable(a, io, nonexec_dir, self_exe, bad_path));

    const mixed_path = try std.fmt.allocPrint(a, ":{s}:{s}", .{ dir_clash, path_dir });
    defer a.free(mixed_path);
    const from_path = (try resolveExecutable(a, io, self_dir, self_exe, mixed_path)).?;
    defer a.free(from_path);
    try std.testing.expectEqualStrings(expected_path, from_path);

    // Sibling beside self_dir beats PATH.
    try tmp.dir.writeFile(io, .{ .sub_path = "self_bin/tensorfold-dsv41", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
    const expected_sib = try std.fs.path.join(a, &.{ self_dir, "tensorfold-dsv41" });
    defer a.free(expected_sib);
    const from_sib = (try resolveExecutable(a, io, self_dir, self_exe, mixed_path)).?;
    defer a.free(from_sib);
    try std.testing.expectEqualStrings(expected_sib, from_sib);

    // Self-exec guard: when candidate resolves to self_exe itself, skip it.
    try std.testing.expectEqual(@as(?[]u8, null), try resolveExecutable(a, io, self_dir, expected_sib, null));
}

test "dsv41 handoff: decide passthrough, handoff argv, and missing-binary fallback" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    try tmp.dir.createDir(io, "dsv41_model", .default_dir);
    try tmp.dir.createDir(io, "other_model", .default_dir);
    try tmp.dir.createDir(io, "empty_bin", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "dsv41_model/config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "other_model/config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });

    const dsv41_dir = try std.fs.path.join(a, &.{ root, "dsv41_model" });
    defer a.free(dsv41_dir);
    const other_dir = try std.fs.path.join(a, &.{ root, "other_model" });
    defer a.free(other_dir);
    const empty_bin = try std.fs.path.join(a, &.{ root, "empty_bin" });
    defer a.free(empty_bin);

    // Non-dsv41 checkpoints and binaries that already serve deepseek_v41 always pass through.
    const d_other = try decide(a, io, false, other_dir, other_dir, empty_bin, null, null, .macos);
    defer d_other.deinit(a);
    try std.testing.expect(d_other == .passthrough);

    const d_native = try decide(a, io, true, dsv41_dir, dsv41_dir, empty_bin, null, null, .macos);
    defer d_native.deinit(a);
    try std.testing.expect(d_native == .passthrough);

    // Missing binary produces an actionable, platform-aware fallback on macOS, Linux, and Windows.
    for ([_]std.Target.Os.Tag{ .macos, .linux, .windows }) |os_tag| {
        const d_miss = try decide(a, io, false, dsv41_dir, "/models/DeepSeek-V4.1-Flash-1214-TFQ", empty_bin, null, null, os_tag);
        defer d_miss.deinit(a);
        try std.testing.expect(d_miss == .missing);
        try std.testing.expect(std.mem.indexOf(u8, d_miss.missing, "no TensorFold release serves") == null);
        try std.testing.expect(std.mem.indexOf(u8, d_miss.missing, "tensorfold-dsv41 serve /models/DeepSeek-V4.1-Flash-1214-TFQ --parallel 1 --context 32768 --prompt-cache-gib 1") != null);
        try std.testing.expect(std.mem.indexOf(u8, d_miss.missing, "docs/recipes/deepseek-v41-metal.md") != null);
        try std.testing.expect(std.mem.indexOf(u8, d_miss.missing, "docs/recipes/deepseek-v41-cuda.md") != null);
        if (os_tag == .macos) try std.testing.expect(std.mem.indexOf(u8, d_miss.missing, "zig build dsv41-metal-serve") != null);
        if (os_tag == .linux) try std.testing.expect(std.mem.indexOf(u8, d_miss.missing, "zig build dsv41-serve") != null);
    }

    if (comptime builtin.os.tag != .windows) {
        try tmp.dir.writeFile(io, .{ .sub_path = "tensorfold", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
        const self_exe = try std.fs.path.join(a, &.{ root, "tensorfold" });
        defer a.free(self_exe);
        try tmp.dir.writeFile(io, .{ .sub_path = "empty_bin/tensorfold-dsv41", .data = "#!/bin/sh\n", .flags = .{ .permissions = .fromMode(0o755) } });
        const d_ok = try decide(a, io, false, dsv41_dir, dsv41_dir, empty_bin, self_exe, null, .macos);
        defer d_ok.deinit(a);
        try std.testing.expect(d_ok == .handoff);
        const user_args = [_][]const u8{ "serve", dsv41_dir, "--parallel", "1", "--context", "32768", "--prompt-cache-gib", "1" };
        const full = try buildArgv(a, d_ok.handoff, &user_args);
        defer a.free(full);
        try std.testing.expectEqualStrings(d_ok.handoff, full[0]);
        try std.testing.expectEqualStrings("serve", full[1]);
        try std.testing.expectEqualStrings("--prompt-cache-gib", full[7]);
    }
}

test "dsv41 identity: device and inode both participate in identity" {
    const identity = Identity{ .device = 1, .inode = 7 };
    try std.testing.expect(identity.same(.{ .device = 1, .inode = 7 }));
    try std.testing.expect(!identity.same(.{ .device = 2, .inode = 7 }));
    try std.testing.expect(!identity.same(.{ .device = 1, .inode = 8 }));
}

test "dsv41 identity: failed filesystem identity syscall refuses" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    const invalid = std.Io.File{ .handle = -1, .flags = .{ .nonblocking = false } };
    try std.testing.expectError(error.ExecutableIdentityUnavailable, Identity.read(invalid));
}

test "dsv41 handoff: buildHandoffEnv bridges unset TF_EXPERIMENTAL and preserves explicit values" {
    const a = std.testing.allocator;
    var env: std.process.Environ.Map = .init(a);
    defer env.deinit();
    try env.put("PATH", "/usr/bin:/bin");

    var bridged = try buildHandoffEnv(a, &env, false);
    defer bridged.deinit();
    try std.testing.expect(bridged.bridged_experimental);
    try std.testing.expectEqualStrings("deepseek", bridged.environ_map.get(experimental_env_key).?);
    try std.testing.expectEqualStrings("/usr/bin:/bin", bridged.environ_map.get("PATH").?);

    var flagged = try buildHandoffEnv(a, &env, true);
    defer flagged.deinit();
    try std.testing.expect(!flagged.bridged_experimental);
    try std.testing.expect(flagged.environ_map.get(experimental_env_key) == null);

    try env.put(experimental_env_key, "bogus");
    var preserved = try buildHandoffEnv(a, &env, false);
    defer preserved.deinit();
    try std.testing.expect(!preserved.bridged_experimental);
    try std.testing.expectEqualStrings("bogus", preserved.environ_map.get(experimental_env_key).?);

    try env.put(experimental_env_key, "");
    var empty_val = try buildHandoffEnv(a, &env, false);
    defer empty_val.deinit();
    try std.testing.expect(!empty_val.bridged_experimental);
    try std.testing.expectEqualStrings("", empty_val.environ_map.get(experimental_env_key).?);
}

test "dsv41 handoff: autoFitDefaults scales KV context and prompt cache by usable memory" {
    const gib: u64 = 1 << 30;
    const small = autoFitDefaults(96 * gib);
    try std.testing.expectEqual(@as(u32, 1), small.parallel);
    try std.testing.expectEqual(@as(u32, 32768), small.context);
    try std.testing.expectEqual(@as(u32, 1), small.prompt_cache_gib);

    const spark = autoFitDefaults(128 * gib);
    try std.testing.expectEqual(@as(u32, 1), spark.parallel);
    try std.testing.expectEqual(@as(u32, 32768), spark.context);
    try std.testing.expectEqual(@as(u32, 2), spark.prompt_cache_gib);

    const ultra = autoFitDefaults(256 * gib);
    try std.testing.expectEqual(@as(u32, 1), ultra.parallel);
    try std.testing.expectEqual(@as(u32, 65536), ultra.context);
    try std.testing.expectEqual(@as(u32, 4), ultra.prompt_cache_gib);
}
