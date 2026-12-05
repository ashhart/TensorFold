//! Record the production prompt encoder without loading a GPU, allocating scratch or running any arithmetic.
const std = @import("std");
const prompt = @import("tfq3_prompt.zig");
const grouped = @import("grouped.zig");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;

const Record = struct {
    tag: usize,
    grid: [3]u32,
    threads: u32,
    args: [17]u64 = @splat(0),
};
const Trace = struct {
    var calls: [12]Record = undefined;
    var count: usize = 0;
    var fail_at: usize = 0;
    var symbols: usize = 0;
    var unlaunchable: usize = 0;

    fn resolve(out: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
        const names = [_][]const u8{ "tf_tfq3_moe_prompt_gu", "tf_tfq3_moe_prompt_down", "tf_tfq3_moe_prompt_gu_4b", "tf_tfq3_moe_prompt_down_4b" };
        for (names, 6..) |symbol, tag| if (std.mem.eql(u8, std.mem.span(name), symbol)) {
            out.* = @ptrFromInt(tag);
            symbols += 1;
            return 0;
        };
        return 500;
    }

    fn attribute(out: *c_int, attr: abi.FunctionAttribute, f: abi.Function) callconv(.c) abi.Result {
        std.debug.assert(attr == .max_threads_per_block);
        out.* = if (@intFromPtr(f) == unlaunchable) 128 else 256;
        return abi.success;
    }

    fn launch(f: abi.Function, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: abi.Stream, params: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) abi.Result {
        std.debug.assert(count < calls.len and by == 1 and bz == 1 and shared == 0);
        std.debug.assert(@intFromPtr(stream) == 0x1234 and extra == null);
        const tag = @intFromPtr(f);
        const widths: []const u8 = switch (tag) {
            1 => &.{ 8, 4, 4, 4, 8, 8, 8 },
            2 => &.{ 8, 4, 4, 8, 8 },
            3 => &.{ 4, 4, 4, 8, 8, 8 },
            4 => &.{ 8, 4, 4, 8, 8, 8 },
            5 => &.{ 8, 8, 4, 4 },
            6, 8 => &.{ 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4 },
            7, 9 => &.{ 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4 },
            else => unreachable,
        };
        var record: Record = .{ .tag = tag, .grid = .{ gx, gy, gz }, .threads = bx };
        for (widths, 0..) |width, i| {
            const p: [*]const u8 = @ptrCast(params.?[i].?);
            record.args[i] = if (width == 8) std.mem.readInt(u64, p[0..8], .little) else std.mem.readInt(u32, p[0..4], .little);
        }
        calls[count] = record;
        count += 1;
        return if (count == fail_at) abi.error_not_ready else abi.success;
    }
};

fn function(d: *const Driver, tag: usize) Function {
    return .{ .d = d, .handle = @ptrFromInt(tag) };
}

fn run(rows: usize, failure: usize, bits: u32) !void {
    var d: Driver = undefined;
    d.api.cuLaunchKernel = Trace.launch;
    d.api.cuModuleGetFunction = Trace.resolve;
    d.api.cuFuncGetAttribute = Trace.attribute;
    Trace.count = 0;
    Trace.fail_at = failure;
    Trace.symbols = 0;
    const kernels = (try prompt.Kernels.resolve(.{ .d = &d, .handle = null })).?;
    try std.testing.expectEqual(@as(usize, 4), Trace.symbols);
    const router: grouped.Router = .{
        .plan_small = function(&d, 1),
        .plan_rows = function(&d, 1),
        .plan_rank = function(&d, 2),
        .plan_offsets = function(&d, 3),
        .plan_scatter = function(&d, 4),
        .plan_rank_rows = function(&d, 2),
        .plan_scatter_rows = function(&d, 4),
    };
    const layer = .{ .weights = @as(u64, 0x100000001), .scales = @as(u64, 0x200000002), .metas = @as(u64, 0x300000003), .tables = @as(u64, 0x400000004), .experts = @as(u32, 256), .dims = @as(u32, 4096), .inter = @as(u32, 512), .uniform_bits = bits };
    const plan: grouped.Plan = .{ .members = 0x500000005, .items = 0x600000006, .counts = 0x700000007, .rank = 0x800000008, .hist = 0x900000009 };
    const sc: prompt.Scratch = .{ .xrot = 0xa0000000a, .xrot_elems = 2048 * 4096, .act_rot = 0xb0000000b, .act_rot_elems = 2048 * 8 * 512 };
    const call: prompt.Call = .{ .x_bf16 = 0xc0000000c, .x_stride_bf16 = 4112, .picks = 0xd0000000d, .pick_stride = 9, .out = 0xe0000000e, .out_slot_stride = 10, .rows = rows, .top_k = 8, .limit = 7, .act_mode = 0, .out_f32 = true };
    const outcome = kernels.run(function(&d, 5), router, .{ .d = &d, .handle = @ptrFromInt(0x1234) }, layer, plan, sc, call);
    if (failure != 0) {
        try std.testing.expectError(error.NotReady, outcome);
        try std.testing.expectEqual(failure, Trace.count);
        return;
    }
    try outcome;
    const take: usize = @min(rows, 2048);
    const prefix: []const usize = if (take * 9 <= grouped.small) &.{1} else &.{ 2, 3, 4 };
    try std.testing.expectEqual(prefix.len + 3 + @as(usize, if (rows > take) 4 else 0), Trace.count);
    for (prefix, 0..) |tag, i| try std.testing.expectEqual(tag, Trace.calls[i].tag);
    const first = Trace.calls[0];
    try std.testing.expectEqual(call.picks, first.args[0]);
    try std.testing.expectEqual(@as(u64, take * 9), first.args[1]);
    try std.testing.expectEqual(@as(u64, 256), first.args[2]);
    var chunk = call;
    chunk.rows = take;
    const g = try prompt.geometry(layer, sc, chunk);
    const rot = Trace.calls[prefix.len];
    try std.testing.expectEqual(@as(usize, 5), rot.tag);
    try std.testing.expectEqual([3]u32{ 32, @intCast(take), 1 }, rot.grid);
    try std.testing.expectEqualSlices(u64, &.{ call.x_bf16, sc.xrot, 4096, 4112 }, rot.args[0..4]);
    const gu = Trace.calls[prefix.len + 1];
    try std.testing.expectEqual(@as(usize, if (bits == 4) 8 else 6), gu.tag);
    try std.testing.expectEqual([3]u32{ 4, 4, @intCast(g.items) }, gu.grid);
    try std.testing.expectEqual(@as(u32, 256), gu.threads);
    const limit: u32 = @bitCast(@as(f32, 7));
    try std.testing.expectEqualSlices(u64, &.{ layer.weights, layer.scales, layer.metas, layer.tables, sc.xrot, plan.items, plan.counts, plan.members, sc.act_rot, 4096, 512, 256, 8, 9, limit, 0 }, gu.args[0..16]);
    const down = Trace.calls[prefix.len + 2];
    try std.testing.expectEqual(@as(usize, if (bits == 4) 9 else 7), down.tag);
    try std.testing.expectEqual([3]u32{ 32, 4, @intCast(g.items) }, down.grid);
    try std.testing.expectEqualSlices(u64, &.{ layer.weights, layer.scales, layer.metas, layer.tables, sc.act_rot, plan.items, plan.counts, plan.members, call.out, 4096, 512, 256, 8, 9, 10, 1 }, down.args[0..16]);
    if (rows > take) {
        const next = Trace.calls[prefix.len + 3 ..][0..4];
        try std.testing.expectEqual(@as(usize, 1), next[0].tag);
        try std.testing.expectEqual(@as(u64, call.picks + take * 9 * 4), next[0].args[0]);
        try std.testing.expectEqual(@as(u64, call.x_bf16 + take * call.x_stride_bf16 * @sizeOf(u16)), next[1].args[0]);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, next[1].grid);
        try std.testing.expectEqual(@as(u64, call.out + take * @as(usize, call.out_slot_stride) * 4096 * 4), next[3].args[8]);
    }
}

test "CUDA TFQ3: prompt native encoder keeps borrowed buffers, complete C ABI and prompt chunk offsets" {
    try run(64, 0, 0);
    try run(64, 0, 4);
    try run(64, 0, 3);
    try run(64, 0, 5);
    try run(2048, 0, 4);
    try run(2049, 0, 4);
}

test "CUDA TFQ3: prompt native encoder propagates every failed launch before sending later work" {
    for (1..7) |failure| try run(2048, failure, 0);
    for (1..7) |failure| try run(2048, failure, 4);
}

test "CUDA TFQ3: prompt kernels fall back if a live image cannot run the configured block" {
    var d: Driver = undefined;
    d.api.cuModuleGetFunction = Trace.resolve;
    d.api.cuFuncGetAttribute = Trace.attribute;
    Trace.unlaunchable = 8;
    defer Trace.unlaunchable = 0;
    try std.testing.expect((try prompt.Kernels.resolve(.{ .d = &d, .handle = null })) == null);
}

test "CUDA TFQ3: prompt uniform-width guard rejects missing, invalid and mixed expert descriptors" {
    const fmt = @import("tfq3_format.zig");
    var m: [3]fmt.TfpwExpertMeta = @splat(std.mem.zeroes(fmt.TfpwExpertMeta));
    try std.testing.expectEqual(@as(u32, 0), fmt.uniformBits(&.{}));
    try std.testing.expectEqual(@as(u32, 0), fmt.uniformBits(&m));
    for (&m) |*v| v.b_bits = 4;
    try std.testing.expectEqual(@as(u32, 4), fmt.uniformBits(&m));
    m[2].b_bits = 5;
    try std.testing.expectEqual(@as(u32, 0), fmt.uniformBits(&m));
    for (&m) |*v| v.b_bits = 7;
    try std.testing.expectEqual(@as(u32, 0), fmt.uniformBits(&m));
}
