//! Linux NVIDIA inventory in CUDA-visible order. Never create a context or expose a UUID.
const std = @import("std");
const builtin = @import("builtin");
const Lib = @import("sys.zig").DynLib;

pub const Device = struct {
    label: [256]u8 = @splat(0),
    unified: bool = false,
    total: ?u64 = null,
    free: ?u64 = null,

    pub fn name(self: *const Device) []const u8 {
        return std.mem.sliceTo(&self.label, 0);
    }
};

pub const Inventory = struct {
    devices: []Device,
    api: c_int,
    init_error: ?c_int = null,
    release: [96]u8 = @splat(0),

    pub fn driver(self: *const Inventory) []const u8 {
        return std.mem.sliceTo(&self.release, 0);
    }
};

const Init = *const fn (c_uint) callconv(.c) c_int;
const ReadInt = *const fn (*c_int) callconv(.c) c_int;
const Get = *const fn (*c_int, c_int) callconv(.c) c_int;
const Name = *const fn ([*]u8, c_int, c_int) callconv(.c) c_int;
const Total = *const fn (*usize, c_int) callconv(.c) c_int;
const Attribute = *const fn (*c_int, c_int, c_int) callconv(.c) c_int;
const Uuid = *const fn (*[16]u8, c_int) callconv(.c) c_int;

/// Caller owns devices; null allows CLI fallback, while an empty slice is authoritative (never rediscover via NVML).
pub fn discover(a: std.mem.Allocator) ?Inventory {
    if (comptime builtin.os.tag != .linux or !builtin.link_libc) return null;
    var lib = Lib.open("libcuda.so.1") catch return null;
    defer lib.close();
    const init = lib.lookup(Init, "cuInit") orelse return null;
    const count = lib.lookup(ReadInt, "cuDeviceGetCount") orelse return null;
    const version = lib.lookup(ReadInt, "cuDriverGetVersion") orelse return null;
    const get = lib.lookup(Get, "cuDeviceGet") orelse return null;
    const name = lib.lookup(Name, "cuDeviceGetName") orelse return null;
    const total = lib.lookup(Total, "cuDeviceTotalMem_v2") orelse return null;
    const attr = lib.lookup(Attribute, "cuDeviceGetAttribute") orelse return null;
    var api: c_int = 0;
    var n: c_int = 0;
    const rc = init(0);
    if (rc == 100) return .{ .devices = &.{}, .api = 0 }; // CUDA_ERROR_NO_DEVICE
    if (rc != 0) return .{ .devices = &.{}, .api = 0, .init_error = rc };
    if (count(&n) != 0 or n < 0 or version(&api) != 0) return null;
    const devices = a.alloc(Device, @intCast(n)) catch return null;
    var result: Inventory = .{ .devices = devices, .api = api };
    for (devices, 0..) |*gpu, i| {
        gpu.* = .{};
        var dev: c_int = undefined;
        if (get(&dev, @intCast(i)) != 0 or name(&gpu.label, gpu.label.len, dev) != 0) {
            a.free(devices);
            return null;
        }
        var integrated: c_int = 0;
        gpu.unified = (attr(&integrated, 18, dev) == 0 and integrated != 0) or
            std.mem.indexOf(u8, gpu.name(), "GB10") != null;
        var bytes: usize = 0;
        if (!gpu.unified and total(&bytes, dev) == 0 and bytes > 0) gpu.total = bytes;
    }
    if (n > 0) enrich(&result, &lib, get);
    return result;
}

const Handle = *opaque {};
const Memory = extern struct { total: u64, free: u64, used: u64 };
const Simple = *const fn () callconv(.c) c_int;
const Driver = *const fn ([*]u8, c_uint) callconv(.c) c_int;
const ByUuid = *const fn ([*:0]const u8, *Handle) callconv(.c) c_int;
const Info = *const fn (Handle, *Memory) callconv(.c) c_int;

/// Enrich with NVML driver release and memory via UUID, never ordinal (CUDA_VISIBLE_DEVICES may reorder devices).
fn enrich(result: *Inventory, cuda: *Lib, get: Get) void {
    var lib = Lib.open("libnvidia-ml.so.1") catch return;
    defer lib.close();
    const init = lib.lookup(Simple, "nvmlInit_v2") orelse return;
    const shutdown = lib.lookup(Simple, "nvmlShutdown") orelse return;
    if (init() != 0) return;
    defer _ = shutdown();
    if (lib.lookup(Driver, "nvmlSystemGetDriverVersion")) |version| {
        if (version(&result.release, result.release.len) != 0) result.release[0] = 0;
    }
    const uuid = cuda.lookup(Uuid, "cuDeviceGetUuid_v2") orelse cuda.lookup(Uuid, "cuDeviceGetUuid") orelse return;
    const lookup = lib.lookup(ByUuid, "nvmlDeviceGetHandleByUUID") orelse return;
    const memory = lib.lookup(Info, "nvmlDeviceGetMemoryInfo") orelse return;
    for (result.devices, 0..) |*gpu, i| {
        if (gpu.unified) continue;
        var dev: c_int = undefined;
        var raw: [16]u8 = undefined;
        if (get(&dev, @intCast(i)) != 0 or uuid(&raw, dev) != 0) continue;
        var buf: [41]u8 = undefined;
        const id = formatUuid(raw, &buf);
        var handle: Handle = undefined;
        var mem: Memory = undefined;
        if (lookup(id, &handle) == 0 and memory(handle, &mem) == 0 and mem.total > 0 and mem.free <= mem.total) {
            gpu.total = mem.total;
            gpu.free = mem.free;
        }
    }
}

/// Whether `visible` matches the process's CUDA_VISIBLE_DEVICES that cuInit reads.
pub fn matchesProcessVisibility(visible: ?[]const u8) bool {
    const proc: ?[]const u8 = if (comptime builtin.os.tag == .linux and builtin.link_libc) @import("sys.zig").getenv("CUDA_VISIBLE_DEVICES") else null;
    return if (visible) |v| (if (proc) |p| std.mem.eql(u8, v, p) else false) else proc == null;
}

test "NVIDIA inventory: optional driver and management libraries" {
    const inv = discover(std.testing.allocator) orelse return;
    defer std.testing.allocator.free(inv.devices);
    for (inv.devices) |*gpu| {
        try std.testing.expect(gpu.name().len != 0);
        if (gpu.unified) try std.testing.expect(gpu.total == null and gpu.free == null);
    }
}

test "process visibility check matches current CUDA_VISIBLE_DEVICES" {
    const current: ?[]const u8 = if (comptime builtin.os.tag == .linux and builtin.link_libc) @import("sys.zig").getenv("CUDA_VISIBLE_DEVICES") else null;
    try std.testing.expect(matchesProcessVisibility(current));
    try std.testing.expect(!matchesProcessVisibility("__tensorfold_mismatch_sentinel__"));
}

fn formatUuid(raw: [16]u8, buf: *[41]u8) [:0]const u8 {
    return std.fmt.bufPrintSentinel(buf, "GPU-{x}-{x}-{x}-{x}-{x}", .{
        raw[0..4], raw[4..6], raw[6..8], raw[8..10], raw[10..16],
    }, 0) catch unreachable;
}

test "NVML lookup uses a terminated canonical GPU UUID" {
    var buf: [41]u8 = undefined;
    const id = formatUuid(.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }, &buf);
    try std.testing.expectEqualStrings("GPU-00010203-0405-0607-0809-0a0b0c0d0e0f", id);
    try std.testing.expectEqual(@as(u8, 0), buf[40]);
}
