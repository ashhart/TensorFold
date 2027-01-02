//! Flash Next's TP2 RoCE FP32 rank sum: its launch record, contract cases, oracle and controls, without a GPU.
const std = @import("std");
const core = @import("core");
const sum = @import("contract_roce_sum.zig");
const c = core.contract.spec;
const t = std.testing;

test "Flash Next TP2 sum contract: roce_sum_f32 has its launch record and its cases join the runner's set" {
    var found: usize = 0;
    for (core.contract.registry.cuda_pending) |r| if (std.mem.eql(u8, r.launch.symbol, "roce_sum_f32")) {
        found += 1;
        try t.expectEqualStrings("roce_gather", r.launch.image);
        try t.expectEqual(@as(u32, 512), r.launch.threads); // roce_launch.zig's block and __launch_bounds__(512)
        try t.expectEqual(@as(u32, 0), r.launch.dynamic);
    };
    try t.expectEqual(@as(usize, 1), found);
    try t.expect(@hasField(@import("contract_elementwise.zig").Set, "roce_sum"));
}

test "Flash Next TP2 sum contract: every rank, stripe and planted peer control is registered" {
    try t.expectEqual(@as(usize, 8), @typeInfo(@FieldType(sum.Set, "cases")).array.len);
    var seen: [8]bool = @splat(false);
    for (sum.entries) |e| {
        const at = @as(usize, e.rank) * 4 + (e.stripes - 1) * 2 + @intFromBool(e.bad);
        try t.expect(!seen[at]);
        seen[at] = true;
    }
    for (seen) |v| try t.expect(v);
    var x: sum.Case = .{ .rig = undefined, .sum_fn = undefined, .rank = 0, .bad_peer = false, .stripes = 1, .name = "inventory" };
    const spec = x.kernel().spec;
    try t.expect(spec.replaces != null);
    try t.expect(spec.in_place);
    try t.expectEqual(c.Elem.f32, spec.out);
    try t.expectEqual(@as(usize, 6), spec.served.len);
    for (spec.served) |s| try t.expect(s.k == 2 and s.n == 2560 and s.rows % 11 == 0 and s.rows * s.n * 4 <= 4 << 20);
    try t.expectEqual(@as(?core.contract.gates.Gate, null), x.kernel().control);
    x.bad_peer = true;
    try t.expectEqual(core.contract.gates.Gate.shapes, x.kernel().control.?);
}

test "Flash Next TP2 sum contract: the oracle is one fp32 add in rank order, and a wrong peer misses it" {
    var prng = std.Random.DefaultPrng.init(6490);
    const rng = prng.random();
    var parts: [2 * 64]f32 = undefined;
    for (&parts) |*v| v.* = rng.float(f32) * 4 - 2;
    parts[1] = -0.0;
    parts[64 + 1] = 0.0;
    parts[2] = @bitCast(@as(u32, 0x00010000));
    parts[64 + 2] = 0;
    var oracle: [64]f32 = undefined;
    sum.Case.rankSum(&parts, 64, &oracle);
    var own_twice: [64]f32 = undefined;
    var differs: usize = 0;
    for (0..64) |i| {
        const exact = @as(f64, parts[i]) + @as(f64, parts[64 + i]);
        try t.expectEqual(@as(f32, @floatCast(exact)), oracle[i]); // one rounding of the exact sum
        own_twice[i] = parts[i] + parts[i];
        if (@as(u32, @bitCast(own_twice[i])) != @as(u32, @bitCast(oracle[i]))) differs += 1;
    }
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(oracle[1]))); // -0 + +0 is +0
    try t.expectEqual(@as(u32, 0x00010000), @as(u32, @bitCast(oracle[2]))); // the subnormal survives
    try t.expect(differs > 60);
}

test "Flash Next TP2 sum contract: its stress inputs reject BF16 and FP16 sums by over 100 bounds" {
    var parts: [16]f32 = undefined;
    @memset(parts[0..8], 1048576);
    @memset(parts[8..], -1047552);
    var want: [8]f64 = undefined;
    var mag: [8]f64 = undefined;
    var bad: [8]f64 = undefined;
    var x: sum.Case = .{ .rig = undefined, .sum_fn = undefined, .rank = 0, .bad_peer = false, .stripes = 1, .name = "stress", .shape = .{ .rows = 1, .n = 8, .k = 2 }, .parts = &parts };
    try x.reference(&want, &mag);
    try t.expectEqual(@as(f64, 1024), want[0]);
    try x.simulate(.f32, .sequential, &bad);
    try t.expectEqual(@as(f64, 1024), bad[0]);
    for ([_]c.Accum{ .bf16, .f16 }) |acc| {
        try x.simulate(acc, .sequential, &bad);
        try t.expect(!std.math.isFinite(bad[0]) or @abs(want[0] - bad[0]) > 100 * c.boundExact(x.kernel().spec, want[0]));
    }
}

test "RoCE gather multi-CTA memory ordering uses acq_rel arrival and sys-scoped staging and doorbell" {
    const src = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/kernels/cuda/roce_gather.cu", t.allocator, .limited(1 << 20));
    defer t.allocator.free(src);
    try t.expect(std.mem.indexOf(u8, src, "atom.acq_rel.gpu.global.add.u32") != null);
    try t.expect(std.mem.indexOf(u8, src, "atom.relaxed.gpu.global.add.u32") == null);
    try t.expect(std.mem.indexOf(u8, src, "ld_acquire_gpu(counters + K_EPOCH)") != null);
    try t.expect(std.mem.indexOf(u8, src, "st_relaxed_sys4(mine + i, in[i])") != null);
    try t.expect(std.mem.indexOf(u8, src, "st_release_sys(ctrl + C_SEQ, seq)") != null);
    try t.expect(std.mem.indexOf(u8, src, "st_relaxed_sys(ctrl + C_SEQ, seq)") == null);
    const door = std.mem.indexOf(u8, src, "(arrive(stage) + 1u) % gridDim.x == 0u") orelse return error.TestUnexpectedResult;
    const f_pos = std.mem.indexOfPos(u8, src, door, "fence_sys();") orelse return error.TestUnexpectedResult;
    const n_pos = std.mem.indexOfPos(u8, src, door, "st_relaxed_sys(ctrl + C_NBYTES + slot") orelse return error.TestUnexpectedResult;
    const s_pos = std.mem.indexOfPos(u8, src, door, "st_release_sys(ctrl + C_SEQ, seq)") orelse return error.TestUnexpectedResult;
    try t.expect(f_pos < n_pos and n_pos < s_pos);
}

// An exported compile-only root forces analysis of the device hooks even when the runner has no embedded fatbins.
export fn roce_sum_hook_types(x: *sum.Case) void {
    _ = x.prepare(sum.served[0], .random, 1) catch return;
    x.run() catch return;
    _ = x.replaced() catch return;
}
