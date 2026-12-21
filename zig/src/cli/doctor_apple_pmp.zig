//! Linux Apple Silicon `apple_pmp` memory DVFS availability check for `tensorfold doctor`.
const std = @import("std");
const builtin = @import("builtin");
const checks = @import("doctor_checks.zig");
const Allocator = std.mem.Allocator;

pub const check_id = "apple_pmp_dvfs";
pub const check_title = "Apple PMP DVFS";

pub const ApplePmpInfo = struct {
    os: checks.OsKind = .linux,
    dt_compatible: []const u8 = "",
    pmp_driver_bound: bool = false,
    pmp_devfreq_present: bool = false,
    pmp_module_loaded: bool = false,
};

pub const Check = struct {
    id: []const u8,
    title: []const u8,
    status: checks.Status,
    summary: []const u8,
    detail: ?[]const u8 = null,
    fix: ?[]const u8 = null,

    pub fn deinit(self: *Check, a: Allocator) void {
        a.free(self.summary);
        if (self.detail) |d| a.free(d);
        if (self.fix) |f| a.free(f);
        self.* = undefined;
    }
};

pub const OwnedProbe = struct {
    info: ApplePmpInfo,
    dt_buf: ?[]u8 = null,

    pub fn deinit(self: *OwnedProbe, a: Allocator) void {
        if (self.dt_buf) |b| a.free(b);
        self.* = undefined;
    }
};

fn hostOs() checks.OsKind {
    return switch (builtin.os.tag) {
        .macos => .macos,
        .linux => .linux,
        .windows => .windows,
        else => .other,
    };
}

fn isSocCode(token: []const u8) bool {
    if (token.len < 5 or token[0] != 't') return false;
    for (token[1..]) |ch| {
        if (!std.ascii.isDigit(ch)) return false;
    }
    return true;
}

/// Detects an Apple Silicon Linux Device Tree `compatible` string and returns the SoC tag (e.g. `t6001`).
pub fn detectAppleSiliconSoc(dt_compatible: []const u8) ?[]const u8 {
    var generic_apple = false;
    var it = std.mem.tokenizeAny(u8, dt_compatible, "\x00, \t\r\n");
    var prev_apple = false;
    while (it.next()) |tok| {
        if (std.mem.eql(u8, tok, "apple")) {
            prev_apple = true;
            continue;
        }
        if (prev_apple) {
            prev_apple = false;
            if (isSocCode(tok)) return tok;
            if (std.mem.eql(u8, tok, "arm-platform")) {
                generic_apple = true;
            } else if (tok.len >= 3 and tok[0] == 'j' and std.ascii.isDigit(tok[1])) {
                generic_apple = true;
            }
        }
    }
    return if (generic_apple) "apple-silicon" else null;
}

/// True when `dt_compatible` describes a Linux Apple Silicon board or SoC (e.g. `apple,t6001`).
pub fn isAppleSiliconLinuxDt(dt_compatible: []const u8) bool {
    return detectAppleSiliconSoc(dt_compatible) != null;
}

/// Evaluates `apple_pmp` memory DVFS availability; returns null outside Linux Apple Silicon hosts.
pub fn evaluate(a: Allocator, info: ApplePmpInfo) Allocator.Error!?Check {
    if (info.os != .linux) return null;
    const soc = detectAppleSiliconSoc(info.dt_compatible) orelse return null;

    if (info.pmp_driver_bound or info.pmp_devfreq_present or info.pmp_module_loaded) {
        const summary = try std.fmt.allocPrint(
            a,
            "Apple PMP memory DVFS active on Linux Apple Silicon ({s})",
            .{soc},
        );
        errdefer a.free(summary);
        const detail = try formatSignalsAlloc(a, info);
        return .{
            .id = check_id,
            .title = check_title,
            .status = .ok,
            .summary = summary,
            .detail = detail,
            .fix = null,
        };
    }

    const summary = try std.fmt.allocPrint(
        a,
        "Linux Apple Silicon ({s}) detected without apple_pmp memory DVFS",
        .{soc},
    );
    errdefer a.free(summary);
    const detail = try a.dupe(
        u8,
        "Memory controller clocks may stay capped at boot frequency (~9-11% lower decode bandwidth).",
    );
    errdefer a.free(detail);
    const fix = try a.dupe(
        u8,
        "Enable the apple_pmp memory DVFS driver (CONFIG_APPLE_PMP / modprobe apple_pmp) and verify " ++
            "/sys/bus/platform/drivers/apple-pmp or /sys/class/devfreq pmp entries.",
    );
    return .{
        .id = check_id,
        .title = check_title,
        .status = .warn,
        .summary = summary,
        .detail = detail,
        .fix = fix,
    };
}

fn formatSignalsAlloc(a: Allocator, info: ApplePmpInfo) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "Detected signals: ");
    var first = true;
    if (info.pmp_driver_bound) {
        try out.appendSlice(a, "platform driver");
        first = false;
    }
    if (info.pmp_devfreq_present) {
        if (!first) try out.appendSlice(a, ", ");
        try out.appendSlice(a, "devfreq");
        first = false;
    }
    if (info.pmp_module_loaded) {
        if (!first) try out.appendSlice(a, ", ");
        try out.appendSlice(a, "kernel module");
    }
    return out.toOwnedSlice(a);
}

fn pathExists(io: std.Io, root: std.Io.Dir, rel: []const u8) bool {
    if (root.openDir(io, rel, .{})) |d| {
        var dir = d;
        dir.close(io);
        return true;
    } else |_| {}
    if (root.openFile(io, rel, .{})) |f| {
        f.close(io);
        return true;
    } else |_| {}
    return false;
}

fn readSmallFileAlloc(a: Allocator, io: std.Io, root: std.Io.Dir, rel: []const u8, max_bytes: usize) !?[]u8 {
    const file = root.openFile(io, rel, .{}) catch return null;
    defer file.close(io);
    const buf = try a.alloc(u8, max_bytes);
    errdefer a.free(buf);
    const n = file.readPositionalAll(io, buf, 0) catch {
        a.free(buf);
        return null;
    };
    const exact = try a.dupe(u8, buf[0..n]);
    a.free(buf);
    return exact;
}

fn procModulesHasPmp(text: []const u8) bool {
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t\r");
        const mod = cols.next() orelse continue;
        if (std.mem.eql(u8, mod, "apple_pmp") or std.mem.eql(u8, mod, "apple-pmp")) return true;
    }
    return false;
}

fn hasDevfreqPmp(io: std.Io, root: std.Io.Dir) bool {
    var dir = root.openDir(io, "sys/class/devfreq", .{ .iterate = true }) catch return false;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (std.mem.indexOf(u8, entry.name, "pmp") != null) return true;
    }
    return false;
}

/// Probes Device Tree and sysfs/procfs under `root` for Apple Silicon Linux `apple_pmp` memory DVFS.
pub fn probeFromRoot(a: Allocator, io: std.Io, root: std.Io.Dir, os: checks.OsKind) Allocator.Error!OwnedProbe {
    if (os != .linux) return .{ .info = .{ .os = os } };

    const dt_buf = (try readSmallFileAlloc(a, io, root, "proc/device-tree/compatible", 4096)) orelse
        (try readSmallFileAlloc(a, io, root, "sys/firmware/devicetree/base/compatible", 4096));
    errdefer if (dt_buf) |b| a.free(b);
    const dt_slice: []const u8 = dt_buf orelse "";

    if (!isAppleSiliconLinuxDt(dt_slice)) {
        return .{
            .info = .{ .os = .linux, .dt_compatible = dt_slice },
            .dt_buf = dt_buf,
        };
    }

    const driver_bound = pathExists(io, root, "sys/bus/platform/drivers/apple-pmp") or
        pathExists(io, root, "sys/bus/platform/drivers/apple_pmp");
    const devfreq_present = hasDevfreqPmp(io, root);
    var module_loaded = pathExists(io, root, "sys/module/apple_pmp");
    if (!module_loaded) {
        if (try readSmallFileAlloc(a, io, root, "proc/modules", 65536)) |mods| {
            defer a.free(mods);
            module_loaded = procModulesHasPmp(mods);
        }
    }

    return .{
        .info = .{
            .os = .linux,
            .dt_compatible = dt_slice,
            .pmp_driver_bound = driver_bound,
            .pmp_devfreq_present = devfreq_present,
            .pmp_module_loaded = module_loaded,
        },
        .dt_buf = dt_buf,
    };
}

/// Probes the local host for Linux Apple Silicon `apple_pmp` availability; zero-cost no-op off Linux.
pub fn probeLocal(a: Allocator, io: std.Io) Allocator.Error!OwnedProbe {
    if (comptime builtin.os.tag != .linux) {
        return .{ .info = .{ .os = hostOs() } };
    }
    var root = std.Io.Dir.openDirAbsolute(io, "/", .{}) catch return .{ .info = .{ .os = .linux } };
    defer root.close(io);
    return probeFromRoot(a, io, root, .linux);
}

test "doctor_apple_pmp: Device Tree compatible parser detects t6001 and rejects non-Apple boards" {
    const t = std.testing;
    const t6001_dt = "apple,j316c\x00apple,t6001\x00apple,arm-platform\x00";
    try t.expectEqualStrings("t6001", detectAppleSiliconSoc(t6001_dt).?);
    try t.expect(isAppleSiliconLinuxDt(t6001_dt));

    const m2_dt = "apple,j414s\x00apple,t6020\x00apple,arm-platform\x00";
    try t.expectEqualStrings("t6020", detectAppleSiliconSoc(m2_dt).?);

    const generic_dt = "apple,arm-platform\x00";
    try t.expectEqualStrings("apple-silicon", detectAppleSiliconSoc(generic_dt).?);

    try t.expectEqual(@as(?[]const u8, null), detectAppleSiliconSoc("raspberrypi,5-model-b\x00brcm,bcm2712\x00"));
    try t.expectEqual(@as(?[]const u8, null), detectAppleSiliconSoc("nvidia,p3768-0000\x00nvidia,tegra234\x00"));
    try t.expectEqual(@as(?[]const u8, null), detectAppleSiliconSoc(""));
}

test "doctor_apple_pmp: evaluator warns on Linux t6001 without apple_pmp and stays silent elsewhere" {
    const t = std.testing;
    const a = t.allocator;

    try t.expectEqual(@as(?Check, null), try evaluate(a, .{
        .os = .macos,
        .dt_compatible = "apple,t6001\x00apple,arm-platform\x00",
    }));
    try t.expectEqual(@as(?Check, null), try evaluate(a, .{
        .os = .linux,
        .dt_compatible = "nvidia,tegra234\x00",
    }));

    var warned = (try evaluate(a, .{
        .os = .linux,
        .dt_compatible = "apple,j316c\x00apple,t6001\x00apple,arm-platform\x00",
    })).?;
    defer warned.deinit(a);
    try t.expectEqual(checks.Status.warn, warned.status);
    try t.expectEqualStrings(check_id, warned.id);
    try t.expect(std.mem.indexOf(u8, warned.summary, "t6001") != null);
    try t.expect(std.mem.indexOf(u8, warned.fix.?, "apple_pmp") != null);

    var ok = (try evaluate(a, .{
        .os = .linux,
        .dt_compatible = "apple,j316c\x00apple,t6001\x00apple,arm-platform\x00",
        .pmp_driver_bound = true,
        .pmp_devfreq_present = true,
    })).?;
    defer ok.deinit(a);
    try t.expectEqual(checks.Status.ok, ok.status);
    try t.expect(ok.fix == null);
    try t.expect(std.mem.indexOf(u8, ok.detail.?, "platform driver, devfreq") != null);
}

test "doctor_apple_pmp: probeFromRoot reads DT and sysfs/procfs signals on synthetic Linux tree" {
    const t = std.testing;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(t.io, "proc/device-tree");
    {
        var f = try tmp.dir.createFile(t.io, "proc/device-tree/compatible", .{ .truncate = true });
        defer f.close(t.io);
        try f.writeStreamingAll(t.io, "apple,j316c\x00apple,t6001\x00apple,arm-platform\x00");
    }

    var absent = try probeFromRoot(a, t.io, tmp.dir, .linux);
    defer absent.deinit(a);
    try t.expect(isAppleSiliconLinuxDt(absent.info.dt_compatible));
    try t.expect(!absent.info.pmp_driver_bound);
    try t.expect(!absent.info.pmp_devfreq_present);
    try t.expect(!absent.info.pmp_module_loaded);

    try tmp.dir.createDirPath(t.io, "sys/bus/platform/drivers/apple-pmp");
    try tmp.dir.createDirPath(t.io, "sys/class/devfreq/23bc00000.pmp");
    {
        var mf = try tmp.dir.createFile(t.io, "proc/modules", .{ .truncate = true });
        defer mf.close(t.io);
        try mf.writeStreamingAll(t.io, "apple_pmp 24576 1 - Live 0x0000000000000000\n");
    }

    var present = try probeFromRoot(a, t.io, tmp.dir, .linux);
    defer present.deinit(a);
    try t.expect(present.info.pmp_driver_bound);
    try t.expect(present.info.pmp_devfreq_present);
    try t.expect(present.info.pmp_module_loaded);
}

test "doctor_apple_pmp: doctor report integrates apple_pmp cleanly in human and JSON output" {
    const t = std.testing;
    const a = t.allocator;
    const doctor = @import("doctor.zig");

    const snap: checks.Snapshot = .{
        .os = .linux,
        .gpu = .{ .os = .linux, .vulkan_available = true, .vulkan_device_name = "Apple M1 Max (Honeykrisp)" },
        .grammar = .{ .os = .linux, .library_name = "libtfgrammar.so", .state = .usable },
        .memory = .{ .os = .linux, .total_ram_bytes = 64 * checks.gib, .available_ram_bytes = 56 * checks.gib },
        .storage = .{
            .os = .linux,
            .cache_dir = "/var/cache/tf",
            .cache_fs = .nvme_ssd,
            .cache_free_bytes = 256 * checks.gib,
            .spill_dir = "/var/cache/tf/spill",
            .spill_fs = .nvme_ssd,
            .spill_free_bytes = 256 * checks.gib,
        },
        .env = .{ .os = .linux, .backend = .vulkan, .port = 8080, .port_available = true },
    };

    var rep = try doctor.evaluateWithApplePmp(a, snap, .{
        .os = .linux,
        .dt_compatible = "apple,j316c\x00apple,t6001\x00apple,arm-platform\x00",
        .pmp_driver_bound = false,
    });
    defer rep.deinit();
    try t.expect(rep.apple_pmp_check != null);
    try t.expectEqual(checks.Status.warn, rep.apple_pmp_check.?.status);
    try t.expectEqual(@as(u8, 0), rep.exitCode());

    var human: std.Io.Writer.Allocating = .init(a);
    defer human.deinit();
    try doctor.renderHuman(rep, &human.writer);
    try t.expect(std.mem.indexOf(u8, human.written(), "Apple PMP DVFS:") != null);
    try t.expect(std.mem.indexOf(u8, human.written(), "apple_pmp") != null);

    const json = try doctor.renderJsonAlloc(a, rep);
    defer a.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    const list = parsed.value.object.get("checks").?.array.items;
    try t.expectEqual(@as(usize, 6), list.len);
    try t.expectEqualStrings(check_id, list[5].object.get("id").?.string);
    try t.expectEqualStrings("warn", list[5].object.get("status").?.string);
}
