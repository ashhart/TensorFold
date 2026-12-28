//! Live CLI wrapper wiring `tensorfold update` to `update.zig` planning and formatting.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const cli_build_options = @import("cli_build_options");
const sys = @import("sys");
const update = @import("update.zig");

/// Returns the packaged build version reported by `build.zig.zon`.
pub fn currentVersion() []const u8 {
    return cli_build_options.version;
}

/// Returns the sticky release edition baked into this binary (standard zero-Myelin vs opt-in Myelin).
pub fn currentEdition() update.Edition {
    return if (cli_build_options.myelin) .myelin else .standard;
}

/// Maps the host OS, CPU architecture, and probed machine backend to an `update.Target`.
pub fn detectTarget(a: Allocator, io: std.Io) update.Target {
    const os: update.Os = switch (builtin.os.tag) {
        .macos => .macos,
        .windows => .windows,
        else => .linux,
    };
    const arch: update.Arch = switch (builtin.cpu.arch) {
        .aarch64 => .arm64,
        else => .x86_64,
    };
    const mc = sys.machine.detect(a, io);
    const backend: update.Backend = switch (mc.backend) {
        .metal => .metal,
        .cuda => .cuda,
        .none => .cpu,
    };
    return .{ .os = os, .arch = arch, .backend = backend, .edition = currentEdition() };
}

/// Inspects the running executable path, symlink resolution, and adjacent archive markers.
pub fn probeLocalInstall(a: Allocator, io: std.Io) update.InstallProbe {
    const exe_path = std.process.executablePathAlloc(io, a) catch return .{ .exe_path = "tensorfold" };
    const resolved = std.Io.Dir.cwd().realPathFileAlloc(io, exe_path, a) catch null;
    const base_path = resolved orelse exe_path;
    const bin_dir = std.fs.path.dirname(base_path) orelse ".";
    const parent = std.fs.path.dirname(bin_dir) orelse ".";
    const has_markers = hasSibling(io, a, bin_dir, "tensorfold-native") or
        hasSibling(io, a, bin_dir, "tensorfold-native.exe") or
        hasSibling(io, a, parent, "lib");
    return .{
        .exe_path = exe_path,
        .resolved_path = resolved,
        .has_archive_markers = has_markers,
    };
}

fn hasSibling(io: std.Io, a: Allocator, dir: []const u8, name: []const u8) bool {
    const joined = std.fs.path.join(a, &.{ dir, name }) catch return false;
    defer a.free(joined);
    _ = std.Io.Dir.cwd().statFile(io, joined, .{}) catch return false;
    return true;
}

/// Runs `tensorfold update` against an injected install probe, target, and current version.
pub fn runWithProbe(
    a: Allocator,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    args: []const []const u8,
    probe: update.InstallProbe,
    target: update.Target,
    current_version: []const u8,
) !u8 {
    const opts = update.parseArgs(args) orelse {
        try err.writeAll(update.usage);
        return 2;
    };
    if (opts.help) {
        try out.writeAll(update.usage);
        return 0;
    }
    const latest = opts.version orelse return writeNotChecked(out, opts.json, current_version);
    var plan = update.planUpdate(a, .{
        .current_version = current_version,
        .latest_version = latest,
        .probe = probe,
        .target = target,
        .base_url = opts.base_url,
        .allow_prerelease = opts.allow_prerelease,
        .check_only = opts.check_only,
    }) catch |e| switch (e) {
        error.InvalidVersion, error.LeadingZero, error.Overflow => {
            try err.print("tensorfold update: invalid version '{s}'\n{s}", .{ latest, update.usage });
            return 2;
        },
        else => return e,
    };
    defer plan.deinit(a);
    if (opts.json) try update.writeJson(plan, out) else try update.writeHuman(plan, out);
    return plan.exitCode();
}

pub const releases_url = "https://github.com/ashhart/TensorFold/releases";
pub const not_checked_detail = "tensorfold update does not fetch or verify a signed release manifest, so it did not check for a newer release.";
pub const installer_hint = "sh install.sh --version VER (packaging/install.sh verifies the release's Ed25519 signature)";

/// Without `--version`, says plainly that no remote release was checked instead of claiming the build is current.
fn writeNotChecked(out: *std.Io.Writer, json: bool, current_version: []const u8) !u8 {
    if (json) {
        try out.print("{{\"action\":\"not_checked\",\"current_version\":\"{s}\",\"target_version\":null,\"checked_remote\":false,", .{current_version});
        try out.print("\"message\":\"{s}\",\"releases_url\":\"{s}\",\"command_hint\":\"{s}\"}}\n", .{ not_checked_detail, releases_url, installer_hint });
    } else {
        try out.print("Current:  v{s}\nStatus:   not_checked\nDetail:   {s}\nReleases: {s}\nRun:      {s}\n", .{ current_version, not_checked_detail, releases_url, installer_hint });
    }
    return 0;
}

/// Production entry point invoked from `zig/src/cli/cli.zig` for `tensorfold update`.
pub fn run(
    a: Allocator,
    io: std.Io,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    env: ?*const std.process.Environ.Map,
    args: []const []const u8,
) !u8 {
    _ = env;
    const probe = probeLocalInstall(a, io);
    return runWithProbe(a, out, err, args, probe, detectTarget(a, io), currentVersion());
}
