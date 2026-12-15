//! The shared Qwen4 BF16 weight-only projection's exact reduction schedule on Vulkan.
const std = @import("std");
const dispatch = @import("dispatch.zig");
const Device = @import("device.zig").Device;
const subgroup = @import("subgroup.zig");
const c = @import("vk");
const Commands = @import("commands.zig").Commands;
const Region = @import("tfq6_a8.zig").Region;
const Error = dispatch.Error;

pub const Params = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    input_offset: u32 = 0,
    weight_offset: u32 = 0,
    output_offset: u32 = 0,

    pub fn plan(p: Params) Error!struct { input: u32, weights: u32, output: u32, groups: [3]u32 } {
        if (p.rows < 1 or p.rows > 128 or p.k == 0 or p.n == 0 or p.k > std.math.maxInt(u32) - 63)
            return error.Invalid;
        return .{
            .input = try count(@as(u64, p.rows) * p.k),
            .weights = try count(@as(u64, p.n) * p.k),
            .output = try count(@as(u64, p.rows) * p.n),
            .groups = .{ @intCast((@as(u64, p.n) + 3) / 4), p.rows, 1 },
        };
    }
};

fn count(n: u64) Error!u32 {
    return std.math.cast(u32, n) orelse error.TooLarge;
}

pub const Projection = struct {
    pipe: dispatch.Pipeline,

    pub fn init(d: *const Device, code: []align(4) const u8) Error!Projection {
        if (!d.features.storage16 or !d.features.int16) return error.MissingFeature;
        const local = try dispatch.localSize(code);
        if (local[0] != 128 or local[1] != 1 or local[2] != 1) return error.BadWorkgroup;
        // Each 32-lane slice's dot folds with an xor butterfly, so the workgroup's four spans need one subgroup each.
        const subgroup_ops = d.v11.subgroupSupportedOperations;
        const subgroup_want = c.VK_SUBGROUP_FEATURE_BASIC_BIT | c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        if (d.v11.subgroupSupportedStages & c.VK_SHADER_STAGE_COMPUTE_BIT == 0) return error.MissingFeature;
        if (subgroup_ops & subgroup_want != subgroup_want) return error.MissingFeature;
        if (!subgroup.lanes32(d.features, d.v11, d.v13, .{ 128, 1, 1 })) return error.MissingFeature;
        return .{ .pipe = try dispatch.Pipeline.init(d, code, .{
            .bindings = 3,
            .push_bytes = @sizeOf(Params),
            .writes = 1 << 2,
        }) };
    }

    pub fn deinit(p: *Projection) void {
        p.pipe.deinit();
    }

    pub fn run(p: *Projection, cmd: *Commands, params: Params, x: Region, w: Region, y: Region, timeout_ns: u64) Error!void {
        const d = p.pipe.dev;
        if (cmd.dev != d) return error.BadBindings;
        const plan = try params.plan();
        const x_b = try x.bind(d, plan.input, 2);
        const w_b = try w.bind(d, plan.weights, 2);
        const y_b = try y.bind(d, plan.output, 2);
        var push = params;
        push.input_offset = x_b.element_offset;
        push.weight_offset = w_b.element_offset;
        push.output_offset = y_b.element_offset;
        try p.pipe.bind(&.{ x_b.binding, w_b.binding, y_b.binding });
        try p.pipe.run(cmd, std.mem.asBytes(&push), plan.groups, timeout_ns);
    }
};

test "dense Vulkan weight-only shape permits scalar shared gate and refuses oversized rows or extents" {
    const p: Params = .{ .rows = 3, .n = 1, .k = 2048 };
    const plan = try p.plan();
    try std.testing.expectEqual([3]u32{ 1, 3, 1 }, plan.groups);
    try std.testing.expectEqual(@as(u32, 6144), plan.input);
    try std.testing.expectEqual(@as(u32, 3), plan.output);
    var bad = p;
    bad.rows = 129;
    try std.testing.expectError(error.Invalid, bad.plan());
    bad.rows = 1;
    bad.n = std.math.maxInt(u32);
    try std.testing.expectError(error.TooLarge, bad.plan());
}

test "dense Vulkan projection folds each slice with a register butterfly under the same 32-lane gate" {
    const t = std.testing;
    // The butterfly is register-only: no shared sums array and one barrier per 512-input round.
    const src = @import("vulkan_comp_sources").qwen4_bf16_projection;
    try t.expect(std.mem.indexOf(u8, src, "shared float sums") == null);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, src, "barrier()"));
    try t.expect(std.mem.indexOf(u8, src, "subgroupShuffleXor(partial, stride)") != null);
    try t.expect(std.mem.indexOf(u8, src, "for (uint stride = 16u; stride > 0u; stride >>= 1u)") != null);
    // The butterfly keeps the serial xor order the stride tree used, lane zero at root.
    try t.expect(std.mem.indexOf(u8, src, "if (lane == 0u) total += partial;") != null);
    // The projection needs BASIC+SHUFFLE and a 32-lane subgroup at local 128, like the family's other folds.
    try t.expect(std.mem.indexOf(u8, src, "#extension GL_KHR_shader_subgroup_shuffle : require") != null);
}
