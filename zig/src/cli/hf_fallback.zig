//! Explicit unsupported-architecture handoff to a local Hugging Face Transformers bridge.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
pub const isNativeSupportedModelType = @import("hf_native_types.zig").isNativeSupportedModelType;

pub const Decision = enum { passthrough, disabled, handoff };

pub fn enabled(flag: bool, env: ?[]const u8) bool {
    return flag or (if (env) |value| std.mem.eql(u8, value, "1") else false);
}

pub fn decide(model_type: []const u8, native_supported: bool, opt_in: bool) Decision {
    if (native_supported or isNativeSupportedModelType(model_type) or model_type.len == 0 or
        std.mem.eql(u8, model_type, "unknown")) return .passthrough;
    return if (opt_in) .handoff else .disabled;
}

pub fn distributed(tp: u32, rank: u32, environ: *const std.process.Environ.Map) bool {
    if (tp != 1 or rank > 0) return true;
    return environ.get("TF_STAGE_RANK") != null or environ.get("TF_STAGE_WORLD") != null or
        environ.get("TF_TP_RANK") != null or environ.get("TF_TP_WORLD") != null or
        environ.get("TF_GLM_RANK") != null or environ.get("TF_GLM_WORLD") != null or
        environ.get("TF_MINIMAX_RANK") != null or environ.get("TF_MINIMAX_WORLD") != null or
        environ.get("TF_NEMOTRON_RANK") != null or environ.get("TF_NEMOTRON_WORLD") != null;
}

pub fn disabledMessage(a: Allocator, model_type: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "Unknown architecture '{s}'. Pass --hf-fallback (or TF_HF_FALLBACK=1) to run via the experimental Hugging Face Transformers bridge on CUDA/MPS/ROCm/CPU.", .{model_type});
}

fn clean(text: []const u8) bool {
    if (text.len == 0) return false;
    for (text) |c| if (c < 32 or c == 127) return false;
    return true;
}

pub const Options = struct {
    model: []const u8,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    device: []const u8 = "auto",
    cache_dir: ?[]const u8 = null,
    api_key_file: ?[]const u8 = null,
};

pub fn buildArgv(a: Allocator, python: []const u8, script: []const u8, options: Options) ![]const []const u8 {
    for ([_][]const u8{ python, script, options.model, options.host }) |value| {
        if (!clean(value)) return error.InvalidArgument;
    }
    const devices = [_][]const u8{ "auto", "cuda", "mps", "rocm", "cpu" };
    const valid = for (devices) |value| {
        if (std.mem.eql(u8, value, options.device)) break true;
    } else false;
    if (!valid) return error.InvalidDevice;
    var out: std.ArrayList([]const u8) = .empty;
    errdefer out.deinit(a);
    const port = try std.fmt.allocPrint(a, "{d}", .{options.port});
    errdefer a.free(port);
    try out.appendSlice(a, &.{ python, script, "--model", options.model, "--host", options.host, "--port", port, "--device", options.device });
    if (options.cache_dir) |dir| {
        if (!clean(dir)) return error.InvalidArgument;
        try out.appendSlice(a, &.{ "--cache-dir", dir });
    }
    if (options.api_key_file) |path| {
        if (!clean(path)) return error.InvalidArgument;
        try out.appendSlice(a, &.{ "--api-key-file", path });
    }
    return out.toOwnedSlice(a);
}

fn executable(io: std.Io, path: []const u8) bool {
    const st = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    if (st.kind != .file) return false;
    std.Io.Dir.cwd().access(io, path, .{ .execute = true }) catch return false;
    return true;
}

pub fn resolvePython(a: Allocator, io: std.Io, override: ?[]const u8, path: ?[]const u8) !?[:0]u8 {
    const name = override orelse "python3";
    if (!clean(name)) return error.InvalidPython;
    if (std.mem.indexOfAny(u8, name, "/\\") != null) {
        return if (executable(io, name)) try std.Io.Dir.cwd().realPathFileAlloc(io, name, a) else null;
    }
    var dirs = std.mem.splitScalar(u8, path orelse "", std.fs.path.delimiter);
    while (dirs.next()) |dir| {
        if (dir.len == 0) continue;
        const candidate = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(candidate);
        if (executable(io, candidate)) return try std.Io.Dir.cwd().realPathFileAlloc(io, candidate, a);
    }
    return null;
}

pub fn scriptInRoot(a: Allocator, io: std.Io, root: []const u8) !?[:0]u8 {
    const real_root = std.Io.Dir.cwd().realPathFileAlloc(io, root, a) catch return null;
    defer a.free(real_root);
    const candidate = try std.fs.path.join(a, &.{ real_root, "tools", "hf_fallback", "server.py" });
    defer a.free(candidate);
    const real = std.Io.Dir.cwd().realPathFileAlloc(io, candidate, a) catch return null;
    errdefer a.free(real);
    const relative = try std.fs.path.relativeAlloc(a, real_root, null, real_root, real);
    defer a.free(relative);
    if (std.fs.path.isAbsolute(relative) or std.mem.eql(u8, relative, "..") or
        std.mem.startsWith(u8, relative, "../") or std.mem.startsWith(u8, relative, "..\\"))
    {
        a.free(real);
        return null;
    }
    const st = std.Io.Dir.cwd().statFile(io, real, .{}) catch {
        a.free(real);
        return null;
    };
    if (st.kind != .file) {
        a.free(real);
        return null;
    }
    return real;
}

pub fn resolveScript(a: Allocator, io: std.Io, self_dir: ?[]const u8, repo_root: []const u8) !?[:0]u8 {
    if (self_dir) |dir| {
        var current: ?[]const u8 = dir;
        var depth: usize = 0;
        while (current) |root| : (depth += 1) {
            if (depth > 3) break;
            if (try scriptInRoot(a, io, root)) |script| return script;
            current = std.fs.path.dirname(root);
        }
    }
    return scriptInRoot(a, io, repo_root);
}

pub fn exec(io: std.Io, argv: []const []const u8, environ: *const std.process.Environ.Map) !u8 {
    if (comptime builtin.os.tag == .windows) return error.UnsupportedPlatform;
    return std.process.replace(io, .{ .exe = .{ .path = .cwd() }, .argv = argv, .environ_map = environ });
}
