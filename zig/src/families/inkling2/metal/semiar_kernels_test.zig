//! Semi-AR BF16 Metal kernels: symbols, argument sizes, launch limits and block-causal attention plans.
const std = @import("std");
const t = std.testing;
const mtl = @import("metal");
const sources = @import("inkling2_metal");
const records = @import("core").contract.inkling2_semiar_metal_records;
const abi = @import("semiar_abi.zig");
const mask = @import("semiar_mask.zig");
const k = @import("semiar_kernels.zig");

/// The shader declares `fun` once, reserving `threads` per threadgroup.
fn expectReserved(text: []const u8, fun: []const u8, threads: u32) !void {
    const declaration = try std.fmt.allocPrint(t.allocator, "max_total_threads_per_threadgroup({d})]] void {s}(", .{ threads, fun });
    defer t.allocator.free(declaration);
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, declaration));
}

/// The shader asserts the size the host's argument struct has.
fn expectSize(text: []const u8, comptime T: type, name: []const u8) !void {
    const asserted = try std.fmt.allocPrint(t.allocator, "sizeof({s}) == {d}", .{ name, @sizeOf(T) });
    defer t.allocator.free(asserted);
    try t.expect(std.mem.indexOf(u8, text, asserted) != null);
}

fn expectLimits(pipeline: mtl.Pipeline, record: @import("core").contract.limits.MetalLaunch) !void {
    try t.expectEqual(@as(usize, record.threads), pipeline.maxThreads());
    try t.expectEqual(@as(usize, record.tg_memory), pipeline.staticThreadgroupBytes());
}

test "Semi-AR symbols, records, reservations and threadgroup bytes agree" {
    const shader = sources.inkling2_semiar;
    try t.expectEqual(std.enums.values(k.Op).len, records.main.len);
    for (std.enums.values(k.Op), records.main) |op, record| {
        try t.expectEqualStrings(op.label(), record.name);
        try expectReserved(shader, op.symbol(), op.threads());
        try t.expectEqual(op.threads(), record.threads);
        try t.expectEqual(record.threads, record.reserved);
        try t.expectEqual(op.threadgroup_bytes(), record.tg_memory);
    }
    try t.expectEqual(std.enums.values(k.Op).len, std.mem.count(u8, shader, "]] void tf_ink2_semiar_"));
    try t.expect(std.mem.indexOf(u8, shader, "#pragma METAL fp contract(off)") != null);
}

test "Semi-AR argument structs have the sizes their shaders assert" {
    const shader = sources.inkling2_semiar;
    try expectSize(shader, abi.Args, "SemiARArgs");
    try expectSize(shader, abi.DraftKey, "SemiARKey");
    try expectSize(shader, abi.CalibrationHeader, "SemiARHeader");
    try expectSize(shader, k.NormArgs, "SemiARNormArgs");
    try expectSize(shader, k.GemmArgs, "SemiARGemmArgs");
    try expectSize(shader, k.ActArgs, "SemiARActArgs");
    try expectSize(shader, k.RopeArgs, "SemiARRopeArgs");
    try expectSize(shader, k.CtxArgs, "SemiARCtxArgs");
    try expectSize(shader, k.AttnArgs, "SemiARAttnArgs");
    try expectSize(shader, k.TopArgs, "SemiARTopArgs");
    try expectSize(shader, k.MergeArgs, "SemiARMergeArgs");
}

test "a pass's attention arguments follow the block-causal mask" {
    for (0..3) |pass| {
        const step: u32 = @intCast(pass);
        const a = k.AttnArgs.forPass(step, 1000, 20, 3, pass == 1);
        try t.expectEqual(@as(u32, @intCast(mask.passRows(step))), a.rows);
        try t.expectEqual(@as(u32, @intCast(mask.committedRows(step))), a.committed);
        try t.expectEqual(@as(u32, 1000), a.anchor);
        try t.expectEqual(@as(u32, 20), a.from);
        try t.expectEqual(@as(u32, 3), a.layer);
        try t.expectEqual(@as(u32, @intFromBool(pass == 1)), a.save);
    }
    try t.expectEqual(@as(u32, 8), k.AttnArgs.forPass(0, 0, 0, 0, false).rows);
    try t.expectEqual(@as(u32, 16), k.AttnArgs.forPass(1, 0, 0, 0, false).rows);
    try t.expectEqual(@as(u32, 0), k.AttnArgs.forPass(1, 0, 0, 0, false).committed);
    try t.expectEqual(@as(u32, 8), k.AttnArgs.forPass(2, 0, 0, 0, false).committed);
}

test "Semi-AR BF16 Metal pipelines load and take exactly the threads and threadgroup bytes recorded" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    var pipes = try k.Pipelines.load(device);
    defer pipes.deinit();
    for (std.enums.values(k.Op), records.main) |op, record| try expectLimits(pipes.get(op), record);
}
