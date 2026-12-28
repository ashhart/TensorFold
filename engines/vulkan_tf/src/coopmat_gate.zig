//! Cooperative matrices a pre-Xe2 Intel integrated GPU reports run without a matrix engine; keep the SIMD path.
const std = @import("std");

pub const intel_vendor_id: u32 = 0x8086;
/// `VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`.
pub const integrated_gpu: i32 = 1;
/// Opt-in name: `1` keeps the reported cooperative matrices on a gated device.
pub const env_name = "VULKAN_TF_INTEL_IGPU_COOPMAT";

/// The device facts the gate reads, as `vkGetPhysicalDeviceProperties2` reports them.
pub const Device = struct {
    vendor_id: u32,
    device_type: i32,
    has_subgroup_size_ctrl: bool,
    min_subgroup_size: u32,
};

/// An Intel integrated GPU that still runs SIMD8 (minimum subgroup below 16) has no Xe2 matrix engine.
pub fn likelyEmulated(d: Device) bool {
    if (d.vendor_id != intel_vendor_id or d.device_type != integrated_gpu) return false;
    return d.has_subgroup_size_ctrl and d.min_subgroup_size < 16;
}

/// Whether to keep the driver's cooperative matrices: every other device as before; a gated one only with `1`.
pub fn trusted(d: Device, env_raw: ?[]const u8) bool {
    if (!likelyEmulated(d)) return true;
    const raw = env_raw orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "1");
}

/// Drops every WMMA capability, so the device enables no cooperative matrix and builds the SIMD pipelines.
pub fn clear(caps: anytype) void {
    caps.has_wmma_fp16_f32 = false;
    caps.has_wmma_fp16_f16 = false;
    caps.has_wmma_bf16_f32 = false;
    caps.has_wmma_i8_i32 = false;
}

const t = std.testing;

const tiger_lake: Device = .{ .vendor_id = 0x8086, .device_type = 1, .has_subgroup_size_ctrl = true, .min_subgroup_size = 8 };

test "coopmat gate: a SIMD8 Intel integrated GPU is gated unless opted in with 1" {
    try t.expect(likelyEmulated(tiger_lake));
    try t.expect(!trusted(tiger_lake, null));
    try t.expect(!trusted(tiger_lake, ""));
    try t.expect(!trusted(tiger_lake, "0"));
    try t.expect(!trusted(tiger_lake, "true"));
    try t.expect(!trusted(tiger_lake, "11"));
    try t.expect(trusted(tiger_lake, "1"));
    try t.expect(trusted(tiger_lake, " 1\n"));
}

test "coopmat gate: every other device keeps its cooperative matrices whatever the variable says" {
    const cases = [_]Device{
        .{ .vendor_id = 0x8086, .device_type = 1, .has_subgroup_size_ctrl = true, .min_subgroup_size = 16 },
        .{ .vendor_id = 0x8086, .device_type = 2, .has_subgroup_size_ctrl = true, .min_subgroup_size = 8 },
        .{ .vendor_id = 0x8086, .device_type = 1, .has_subgroup_size_ctrl = false, .min_subgroup_size = 8 },
        .{ .vendor_id = 0x1002, .device_type = 1, .has_subgroup_size_ctrl = true, .min_subgroup_size = 8 },
        .{ .vendor_id = 0x10de, .device_type = 2, .has_subgroup_size_ctrl = true, .min_subgroup_size = 32 },
        .{ .vendor_id = 0x1002, .device_type = 2, .has_subgroup_size_ctrl = true, .min_subgroup_size = 32 },
    };
    for (cases) |d| {
        try t.expect(!likelyEmulated(d));
        for ([_]?[]const u8{ null, "", "0", "1" }) |env| try t.expect(trusted(d, env));
    }
    var edge = tiger_lake;
    edge.min_subgroup_size = 15;
    try t.expect(likelyEmulated(edge));
    edge.min_subgroup_size = 16;
    try t.expect(!likelyEmulated(edge));
}

test "coopmat gate: clear drops all four WMMA capabilities and nothing else" {
    const Caps = struct {
        has_wmma_fp16_f32: bool = true,
        has_wmma_fp16_f16: bool = true,
        has_wmma_bf16_f32: bool = true,
        has_wmma_i8_i32: bool = true,
        has_bf16: bool = true,
    };
    var caps: Caps = .{};
    clear(&caps);
    try t.expectEqual(Caps{ .has_wmma_fp16_f32 = false, .has_wmma_fp16_f16 = false, .has_wmma_bf16_f32 = false, .has_wmma_i8_i32 = false, .has_bf16 = true }, caps);
}

fn countOf(hay: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, hay, needle);
}

test "coopmat gate: device init clears untrusted WMMA before enabling the extension" {
    const src = @embedFile("gpu_init.zig");
    const gate = "if (!coopmat_gate.trusted(.{ .vendor_id = caps.vendor_id, .device_type = props2.properties.deviceType, " ++
        ".has_subgroup_size_ctrl = caps.has_subgroup_size_ctrl, .min_subgroup_size = caps.min_subgroup_size }, " ++
        "os.getEnv(coopmat_gate.env_name))) {";
    try t.expectEqual(@as(usize, 1), countOf(src, gate));
    try t.expectEqual(@as(usize, 1), countOf(src, "coopmat_gate.clear(&caps);"));
    const at = std.mem.indexOf(u8, src, gate).?;
    const detect = std.mem.lastIndexOf(u8, src, "caps.has_wmma_i8_i32 = true;").?;
    const enable = std.mem.indexOf(u8, src, "const enable_coop = caps.has_wmma_fp16_f32").?;
    try t.expect(detect < at and at < enable);
    try t.expect(std.mem.indexOf(u8, src[at..enable], "coopmat_gate.clear(&caps);") != null);
}

test "coopmat gate: Nemotron pipelines refuse a device without matrix capabilities before building any" {
    const src = @embedFile("nemochonk_pipes.zig");
    const guard = "if (!ctx.caps.has_wmma_fp16_f32 and !ctx.caps.has_wmma_bf16_f32) return error.Unsupported;";
    try t.expectEqual(@as(usize, 1), countOf(src, guard));
    const init_at = std.mem.indexOf(u8, src, "pub fn init(a: std.mem.Allocator, ctx: *gpu.Context) !Pipelines {").?;
    const first_pipe = std.mem.indexOfPos(u8, src, init_at, "buildPipe(ctx").?;
    const at = std.mem.indexOf(u8, src, guard).?;
    try t.expect(init_at < at and at < first_pipe);
}
