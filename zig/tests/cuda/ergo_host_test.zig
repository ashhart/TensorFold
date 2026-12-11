//! Host evidence for Ergo references, stress witnesses and every real wrapper's CUDA launch ABI.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fake = @import("ergo_host_driver.zig");
const Set = @import("contract_ergo.zig").Set;
const c = core.contract.spec;
const g = core.contract.gates;

test {
    _ = @import("contract_ergo_relu.zig");
    _ = @import("contract_ergo_router.zig");
    _ = @import("contract_ergo_qk.zig");
    _ = @import("contract_ergo_tfq_ref.zig");
}

fn ratio(got: []const f64, want: []const f64, allow: []const f64) f64 {
    var q: f64 = 0;
    for (got, want, allow) |v, w, a| {
        if (v == w) continue;
        if (!std.math.isFinite(v)) return std.math.inf(f64);
        q = @max(q, @abs(v - w) / a);
    }
    return q;
}

test "Ergo contract: host stress witnesses use actual prepared inputs for every numerical entry" {
    var d = fake.driver();
    const a = std.testing.allocator;
    const gpu: @import("check.zig").Gpu = .{ .d = &d, .ctx = undefined, .gpa = a, .io = undefined };
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    const set = try a.create(Set);
    defer a.destroy(set);
    set.* = .{};
    defer set.deinit();
    const image: [8]u8 align(16) = @splat(0);
    try set.addImages(gpu, stream, &list, &image, &image);
    try std.testing.expectEqual(@as(usize, 37), list.items.len);
    var checked: usize = 0;
    for (list.items) |k| {
        if (k.control != null or k.spec.accum != .f32) continue;
        var shape = k.spec.served[0];
        shape.rows = 1;
        try std.testing.expect(try k.vt.prepare(k.ctx, shape, .stress, g.inputSeed(0x4552474f, k.spec.name, null)));
        const n = k.vt.count(k.ctx);
        const all = try a.alloc(f64, 4 * n);
        defer a.free(all);
        const want = all[0..n];
        const mag = all[n .. 2 * n];
        const allow = all[2 * n .. 3 * n];
        const out = all[3 * n ..];
        try k.vt.reference(k.ctx, want, mag);
        for (want, mag, allow) |w, m, *v| v.* = if (k.spec.sums.exact) c.boundExact(k.spec, w) else c.bound(k.spec, shape, w, m);
        if (k.vt.bounds) |bounds| try bounds(k.ctx, want, mag, allow);
        var margins: [2]f64 = @splat(std.math.inf(f64));
        for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
            try k.vt.simulate.?(k.ctx, .f32, order, out);
            const q = ratio(out, want, allow);
            if (!(q <= 1)) std.debug.print("FAIL host stress {s}: f32 {t} {d:.4} bounds\n", .{ k.spec.name, order, q });
            try std.testing.expect(q <= 1);
            for ([_]c.Accum{ .f16, .bf16 }, &margins) |acc, *m| {
                try k.vt.simulate.?(k.ctx, acc, order, out);
                m.* = @min(m.*, ratio(out, want, allow));
            }
        }
        std.debug.print("Ergo host stress {s}: f16 {d:.2}x, bf16 {d:.2}x\n", .{ k.spec.name, margins[0], margins[1] });
        try std.testing.expect(margins[0] >= k.spec.sums.f16);
        try std.testing.expect(margins[1] >= k.spec.sums.bf16);
        k.vt.release.?(k.ctx);
        checked += 1;
    }
    try std.testing.expectEqual(@as(usize, 28), checked);
    try std.testing.expectEqual(@as(usize, 0), fake.live);
}

fn geometry(symbol: usize, grid: [3]u32, block: u32) !void {
    try std.testing.expectEqual(symbol, fake.last.symbol);
    try std.testing.expectEqual(grid, fake.last.grid);
    try std.testing.expectEqual([3]u32{ block, 1, 1 }, fake.last.block);
    try std.testing.expectEqual(@as(u32, 0), fake.last.shared);
    var i: usize = 0;
    for (core.contract.registry.all_cuda) |r| {
        if (!std.mem.startsWith(u8, r.launch.name, "ergo ")) continue;
        if (i == symbol) {
            try std.testing.expectEqual(block, r.launch.threads);
            try std.testing.expectEqual(fake.last.shared, r.launch.dynamic);
            for (r.usage) |u| try std.testing.expect(u.regs > 0 and u.bound == block);
            return;
        }
        i += 1;
    }
    return error.MissingErgoRegistration;
}

test "Ergo launch ABI: all eight real wrappers retain C widths, shape geometry, flags and refusal controls" {
    var d = fake.driver();
    const module: cuda.Module = .{ .d = &d, .handle = null };
    const e = try cuda.ergo.ErgoKernels.fromModule(&d, module);
    var t = try cuda.tfq5.Kernels.fromModule(&d, module);
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    fake.launches = 0;
    const p: cuda.ergo.ErgoKernels.ResidualNormArgs = .{ .branch_bf16 = 0x1010, .residual_in = 0x2020, .post_w = 0x3030, .residual_scale = 0x4040, .residual_out = 0x5050, .num_tokens = 17, .hidden = 8192, .post_w_bf16 = true, .next_w_bf16 = true };
    try e.residualNorm(stream, p);
    try geometry(0, .{ 17, 1, 1 }, 256);
    try std.testing.expectEqual(@as(u64, 8192), fake.last.args[10]);
    try std.testing.expectEqual(@as(u64, 7), fake.last.args[15]);
    try e.qkNormInterleavedRope(stream, 1, 2, 3, 4, 5, 17, 64, 8, 128, 8192, 1024, 1e-12, 1e6, true, false);
    try geometry(1, .{ 72, 17, 1 }, 32);
    try std.testing.expectEqual(@as(u64, 1), fake.last.args[12]);
    try e.qkNormNope(stream, 1, 2, 3, 4, 17, 64, 8, 128, 8192, 1024, 1e-12, 0.5, false, true);
    try geometry(2, .{ 72, 17, 1 }, 32);
    try std.testing.expectEqual(@as(u64, @as(u32, @bitCast(@as(f32, 0.5)))), fake.last.args[10]); // qk_scale's f32 bits
    try std.testing.expectEqual(@as(u64, 2), fake.last.args[11]);
    try e.sigmoidTopkRouter(stream, 1, 2, 3, 4, 17, 256, 8, 256, 8, 2);
    try geometry(3, .{ 17, 1, 1 }, 32);
    try std.testing.expectEqual(@as(u64, @as(u32, @bitCast(@as(f32, 2)))), fake.last.args[9]);
    try e.relu2Bf16(stream, 1, 2, 257);
    try geometry(4, .{ 2, 1, 1 }, 256);
    try std.testing.expectEqual(@as(u64, 257), fake.last.args[2]);
    try e.expertRmsNormWeightedSum(stream, 1, 2, 3, 4, 5, 17, 8192, 256, 8, 8, 8, 8, 8192, 1e-12, true, true, true);
    try geometry(5, .{ 17, 1, 1 }, 256);
    try std.testing.expectEqual(@as(u64, 7), fake.last.args[13]);
    const l: cuda.tfq5.MoeLayer = .{ .words = 1, .scales = 2, .su_sv = 3, .metas = 4, .lut_fp16 = 5, .dims = 8192, .inter = 4096, .experts = 256, .has_gate = false };
    try t.moeErgoUpRelu2(stream, l, 6, 8192, 7, 8, 8, 17, 8, true, true);
    try geometry(6, .{ 32, 136, 1 }, 256);
    try std.testing.expectEqual(@as(u64, 5), fake.last.args[14]);
    try t.moeErgoDownRmsNormSum(stream, l, 6, 7, 8, 8, 9, 8, 10, 8192, 17, 8, 1e-12, true, true, true);
    try geometry(7, .{ 17, 1, 1 }, 256);
    try std.testing.expectEqual(@as(u64, 14), fake.last.args[18]);
    const first_chunk = fake.launches;
    t.moe_act = .{ .d = &d, .ptr = 0x100000, .len = 5 * 8 * 4096 * 2 };
    t.moe_act_floats = 5 * 8 * 4096 / 2;
    try t.moeErgo(stream, l, 0x200000, 8192, 0x300000, 0x400000, 8, 0x500000, 8, 0x600000, 8192, 17, 8, 1e-12, false, false, false);
    try std.testing.expectEqual(first_chunk + 8, fake.launches);
    for ([_]u32{ 5, 5, 5, 2 }, 0..) |take, i| {
        const up = fake.history[first_chunk + 2 * i];
        const down = fake.history[first_chunk + 2 * i + 1];
        try std.testing.expectEqual(@as(usize, 6), up.symbol);
        try std.testing.expectEqual(@as(u32, take * 8), up.grid[1]);
        try std.testing.expectEqual(@as(usize, 7), down.symbol);
        try std.testing.expectEqual(take, down.grid[0]);
        try std.testing.expectEqual(@as(u64, 0x200000 + i * 5 * 8192 * 2), up.args[5]);
        try std.testing.expectEqual(@as(u64, 0x600000 + i * 5 * 8192 * 2), down.args[9]);
    }
    const count = fake.launches;
    try std.testing.expectError(error.InvalidErgoConfig, e.qkNormInterleavedRope(stream, 1, 2, 3, 4, 5, 17, 64, 8, 127, 8192, 1024, 1e-12, 1e6, false, false));
    try std.testing.expectError(error.InvalidTfq5Geometry, t.moeErgoUpRelu2(stream, l, 6, 8191, 7, 8, 8, 17, 8, true, true));
    try e.relu2Bf16(stream, 1, 2, 0);
    try std.testing.expectEqual(count, fake.launches);
}

test "Ergo routing reference: the CUDA NaN rule differs from serial top-k selection" {
    var logits: [256]f32 = @splat(0);
    const bias: [256]f32 = @splat(0);
    logits[1] = std.math.nan(f32);
    var serial: [8]i32 = undefined;
    var weights: [8]f32 = undefined;
    try cuda.ergo.ErgoRouter.routeTokenRef(&logits, &bias, 8, 1, &serial, &weights);
    var warp: [8]i32 = undefined;
    var probabilities: [8]f64 = undefined;
    @import("contract_ergo_router.zig").select(&logits, &bias, &warp, &probabilities);
    try std.testing.expectEqual(@as(i32, 1), serial[1]);
    try std.testing.expectEqual(@as(i32, 2), warp[1]);
    try std.testing.expect(!std.mem.eql(i32, &serial, &warp));
}

test "Ergo sources: the embedded glue copy is the code nvcc compiles into the ergo image" {
    const k = cuda.ergo_kernels;
    const files = @import("ergo_compiled_sources");
    const a = std.testing.allocator;
    try k.sameAsCompiled(a, k.glue_source, files.ergo_cu);
    // a one-token change the compiled file does not have is refused
    const glue = try std.mem.replaceOwned(u8, a, k.glue_source, "__fdiv_rn(p_lane, denom)", "__fdiv_rn(p_lane, denom + 1)");
    defer a.free(glue);
    try std.testing.expectError(error.GlueDiffersFromCompiled, k.sameAsCompiled(a, glue, files.ergo_cu));
}
