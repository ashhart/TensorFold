//! Qwen4 exact indexed NVFP4 routed experts on Vulkan (reference 64-slice / 32-lane unfused schedule).
const std = @import("std");
const dispatch = @import("dispatch.zig");
const Device = @import("device.zig").Device;
const Buffer = @import("memory.zig").Buffer;
const subgroup = @import("subgroup.zig");
const c = @import("vk");
const Commands = @import("commands.zig").Commands;
const Region = @import("tfq6_a8.zig").Region;

pub const abi = @import("qwen4_nvfp4_abi.zig");
pub const Params = abi.Params;
pub const Limits = abi.Limits;
pub const Plan = abi.Plan;
pub const unmapped_slot = abi.unmapped_slot;
pub const flag_use_map = abi.flag_use_map;
pub const flag_use_gs_buf = abi.flag_use_gs_buf;
pub const reference = abi.reference;
pub const widenBf16 = abi.widenBf16;
pub const narrowBf16 = abi.narrowBf16;
pub const decodeFp4 = abi.decodeFp4;
pub const decodeFp8E4m3 = abi.decodeFp8E4m3;

pub const Error = dispatch.Error;

pub const Buffers = struct {
    x: Region,
    w: Region,
    s: Region,
    global_scales: ?Region = null,
    ids: Region,
    slot_map: ?Region = null,
    out: Region,
};

/// Names the first Vulkan capability this device lacks for NVFP4 routed experts, or null when supported.
pub fn missingFeature(d: *const Device) ?[]const u8 {
    if (!d.features.storage16) return "vulkan: NVFP4 experts require 16-bit storage (storage16)";
    if (!d.features.int16) return "vulkan: NVFP4 experts require 16-bit integers (int16)";
    if (d.v11.subgroupSupportedStages & c.VK_SHADER_STAGE_COMPUTE_BIT == 0)
        return "vulkan: NVFP4 experts require compute-stage subgroup operations";
    const subgroup_ops = d.v11.subgroupSupportedOperations;
    const subgroup_want = c.VK_SUBGROUP_FEATURE_BASIC_BIT | c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    if (subgroup_ops & subgroup_want != subgroup_want)
        return "vulkan: NVFP4 experts require subgroup basic and shuffle operations";
    if (!subgroup.lanes32(d.features, d.v11, d.v13, .{ 128, 1, 1 }))
        return "vulkan: NVFP4 experts require 32-lane compute subgroups";
    return null;
}

pub const Experts = struct {
    dev: *const Device,
    pipe: dispatch.Pipeline,
    dummy: Buffer,

    pub fn init(d: *const Device, code: []align(4) const u8) Error!Experts {
        if (missingFeature(d) != null) return error.MissingFeature;
        const local = try dispatch.localSize(code);
        if (local[0] != 128 or local[1] != 1 or local[2] != 1) return error.BadWorkgroup;

        var dummy = try Buffer.init(d, .device, 4);
        errdefer dummy.deinit();
        const pipe = try dispatch.Pipeline.init(d, code, .{
            .bindings = 7,
            .push_bytes = @sizeOf(Params),
            .writes = 1 << 6,
        });
        return .{ .dev = d, .pipe = pipe, .dummy = dummy };
    }

    pub fn deinit(e: *Experts) void {
        e.pipe.deinit();
        e.dummy.deinit();
    }

    pub fn run(e: *Experts, cmd: *Commands, params: Params, limits: Limits, b: Buffers, timeout_ns: u64) Error!void {
        const d = e.dev;
        if (cmd.dev != d) return error.BadBindings;
        const planned = try params.plan(limits);
        const use_map = (params.flags & flag_use_map) != 0;
        const use_gs = (params.flags & flag_use_gs_buf) != 0;
        if (use_map != (b.slot_map != null)) return error.BadBindings;
        if (use_gs != (b.global_scales != null)) return error.BadBindings;

        const x_b = try b.x.bind(d, planned.input, 2);
        const w_b = try b.w.bind(d, planned.weights, 4);
        const s_b = try b.s.bind(d, planned.scales, 2);
        const gs_b = try (b.global_scales orelse Region{ .buffer = &e.dummy }).bind(d, planned.global_scales, 4);
        const ids_b = try b.ids.bind(d, planned.ids, 4);
        const map_b = try (b.slot_map orelse Region{ .buffer = &e.dummy }).bind(d, planned.slot_map, 4);
        const out_b = try b.out.bind(d, planned.output, 2);

        var push = params;
        push.x_offset = x_b.element_offset;
        push.w_offset = w_b.element_offset;
        push.s_offset = s_b.element_offset;
        push.gs_offset = gs_b.element_offset;
        push.ids_offset = ids_b.element_offset;
        push.map_offset = map_b.element_offset;
        push.out_offset = out_b.element_offset;

        try e.pipe.bind(&.{ x_b.binding, w_b.binding, s_b.binding, gs_b.binding, ids_b.binding, map_b.binding, out_b.binding });
        try e.pipe.run(cmd, std.mem.asBytes(&push), planned.groups, timeout_ns);
    }
};
