//! Metal WSP readout_only host tests: Inkling-2-Mini/Qwen4 plans, parity, OOM, and shader anchors.
const std = @import("std");
const wsp = @import("lanes").wsp;
const wr = @import("wsp_readout.zig");
const wm = @import("wsp_metal.zig");
const t = std.testing;

fn bf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u +% (0x7FFF + lsb)) >> 16);
}

test "Metal WSP dispatch plan admits Inkling-2-Mini and Qwen4 profiles and refuses invalid geometry" {
    const a = t.allocator;
    for ([_]wm.Profile{ wm.Profile.inkling2_mini, wm.Profile.qwen4_moe }) |prof| {
        const w = try a.alloc(f32, prof.hidden);
        defer a.free(w);
        @memset(w, 0.25);
        const probes = [_]wsp.Probe{ .{ .weights = w, .bias = 0.5 }, .{ .weights = w, .bias = -0.25 } };
        const plan = try wr.Plan.init(.{ .readout_only = true, .mode = .dot, .readout = .{ .layer = prof.layers - 1, .probes = &probes } }, prof.layers, prof.hidden);
        const dp = try wm.DispatchPlan.init(&plan, 8, 64);
        try t.expectEqual([3]u32{ 2, 8, 1 }, dp.grid);
        try t.expectEqual([3]u32{ wm.threads_per_group, 1, 1 }, dp.threadgroup);
        try t.expectEqual(@as(usize, 16), dp.out_elems);
        try t.expectEqual(@as(usize, 64), dp.out_bytes);
        try t.expectEqual(prof.hidden, dp.params.width);
        try t.expectEqual(@as(u32, 1), dp.params.readout_only);
        try t.expectError(error.WspRowCount, wm.DispatchPlan.init(&plan, 0, 64));
        try t.expectError(error.WspRowCount, wm.DispatchPlan.init(&plan, 65, 64));
        try t.expectError(error.WspLayer, wr.Plan.init(.{ .readout_only = true, .mode = .dot, .readout = .{ .layer = prof.layers, .probes = &probes } }, prof.layers, prof.hidden));
    }
}

test "Metal WSP host emulator matches f64 core readout across modes, keeps rows const, and catches planted fault" {
    const a = t.allocator;
    const width: u32 = 320;
    const rows_n: u32 = 4;
    var prng = std.Random.DefaultPrng.init(769803);
    const rnd = prng.random();

    const w0 = try a.alloc(f32, width);
    defer a.free(w0);
    const w1 = try a.alloc(f32, width);
    defer a.free(w1);
    for (w0, w1) |*a0, *a1| {
        a0.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -8, 8))) * 0.125;
        a1.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -8, 8))) * 0.125;
    }

    const bf_rows = try a.alloc(u16, rows_n * width);
    defer a.free(bf_rows);
    const f32_rows = try a.alloc(f32, rows_n * width);
    defer a.free(f32_rows);
    for (bf_rows, f32_rows) |*b, *f| {
        const v = @as(f32, @floatFromInt(rnd.intRangeAtMost(i32, -16, 16))) * 0.25;
        b.* = bf16Bits(v);
        f.* = @bitCast(@as(u32, b.*) << 16);
    }
    const bf_snap = try a.dupe(u16, bf_rows);
    defer a.free(bf_snap);

    for ([_]wr.Mode{ .dot, .cosine, .projection }) |mode| {
        const probes = [_]wsp.Probe{
            .{ .weights = w0, .bias = if (mode == .dot) 0.5 else 0 },
            .{ .weights = w1, .bias = if (mode == .dot) -1.25 else 0 },
        };
        const plan = try wr.Plan.init(.{ .readout_only = true, .mode = mode, .readout = .{ .layer = 12, .probes = &probes } }, 32, width);
        var out_bf: [rows_n * 2]f32 = @splat(0);
        var out_f32: [rows_n * 2]f32 = @splat(0);

        // Null plan, readout_only=false, and untapped layers are zero-work no-ops.
        try t.expect(!(try wm.emulateBf16(null, 12, bf_rows, rows_n, &out_bf, true)));
        try t.expect(!(try wm.emulateBf16(&plan, 12, bf_rows, rows_n, &out_bf, false)));
        try t.expect(!(try wm.emulateBf16(&plan, 11, bf_rows, rows_n, &out_bf, true)));

        try t.expect(try wm.emulateBf16(&plan, 12, bf_rows, rows_n, &out_bf, true));
        try t.expect(try wm.emulateF32(&plan, 12, f32_rows, rows_n, &out_f32, true));
        try t.expectEqualSlices(u16, bf_snap, bf_rows);

        for (0..rows_n) |r| {
            var ref: [2]f64 = undefined;
            try wr.readRowBf16(&plan, bf_rows[r * width ..][0..width], &ref);
            for (0..2) |pi| {
                try t.expectEqual(@as(u32, @bitCast(out_bf[r * 2 + pi])), @as(u32, @bitCast(out_f32[r * 2 + pi])));
                const tol: f64 = if (mode == .dot) 1e-5 else 1e-6;
                try t.expectApproxEqAbs(ref[pi], @as(f64, out_bf[r * 2 + pi]), tol);
            }
        }
    }

    // Planted control: perturbing one hidden channel must change the dot readout immediately.
    const dot_probes = [_]wsp.Probe{.{ .weights = w0, .bias = 0 }};
    const dot_plan = try wr.Plan.init(.{ .readout_only = true, .mode = .dot, .readout = .{ .layer = 12, .probes = &dot_probes } }, 32, width);
    var clean: [rows_n]f32 = undefined;
    var faulty: [rows_n]f32 = undefined;
    try t.expect(try wm.emulateBf16(&dot_plan, 12, bf_rows, rows_n, &clean, true));
    var mut_idx: usize = 0;
    while (mut_idx < width and w0[mut_idx] == 0) : (mut_idx += 1) {}
    const orig = bf_rows[mut_idx];
    bf_rows[mut_idx] = bf16Bits(@as(f32, @bitCast(@as(u32, orig) << 16)) + 2.0);
    defer bf_rows[mut_idx] = orig;
    try t.expect(try wm.emulateBf16(&dot_plan, 12, bf_rows, rows_n, &faulty, true));
    try t.expect(clean[0] != faulty[0]);
}

test "Metal WSP tapBatchBf16 populates bounded Sink cleanly and handles OOM without leaks" {
    const a = t.allocator;
    const w = [_]f32{ 1.0, -2.0, 0.5, 4.0 };
    const probes = [_]wsp.Probe{.{ .weights = &w, .bias = 0.25 }};
    const plan = try wr.Plan.init(.{ .readout_only = true, .mode = .dot, .readout = .{ .layer = 5, .probes = &probes } }, 16, 4);
    const rows = [_]u16{
        bf16Bits(1.0), bf16Bits(2.0), bf16Bits(4.0), bf16Bits(0.5),
        bf16Bits(2.0), bf16Bits(1.0), bf16Bits(0.0), bf16Bits(1.0),
        bf16Bits(0.0), bf16Bits(0.0), bf16Bits(2.0), bf16Bits(0.0),
    };

    var slots: [2]wr.Reading = undefined;
    var sink = try wr.Sink.init(&slots);
    try t.expectEqual(@as(usize, 0), try wm.tapBatchBf16(a, null, &sink, 100, 5, &rows, 3));
    try t.expectEqual(@as(u64, 0), sink.pushed);

    const written = try wm.tapBatchBf16(a, &plan, &sink, 100, 5, &rows, 3);
    try t.expectEqual(@as(usize, 3), written);
    try t.expectEqual(@as(u64, 3), sink.pushed);
    try t.expectEqual(@as(u64, 1), sink.dropped());
    try t.expectEqual(@as(u64, 101), sink.get(0).?.token);
    try t.expectEqual(@as(u64, 102), sink.get(1).?.token);
    try t.expectApproxEqAbs(@as(f64, 4.25), sink.get(0).?.value, 1e-6);
    try t.expectApproxEqAbs(@as(f64, 1.25), sink.get(1).?.value, 1e-6);

    // Explicit OOM check compatible with ReleaseSafe (.resize_fail_index = 0).
    var fail = std.testing.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    var oom_sink = try wr.Sink.init(&slots);
    try t.expectError(error.OutOfMemory, wm.tapBatchBf16(fail.allocator(), &plan, &oom_sink, 200, 5, &rows, 3));
    try t.expectEqual(@as(u64, 0), oom_sink.pushed);
    try t.expectEqual(fail.allocated_bytes, fail.freed_bytes);
}

test "Metal WSP shader source anchors enforce const hidden rows and readout_only guard" {
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/kernels/metal/core/wsp_readout.metal", t.allocator, .limited(32 * 1024));
    defer t.allocator.free(src);
    try t.expect(std.mem.indexOf(u8, src, "[[kernel]] void tf_wsp_readout_bf16(") != null);
    try t.expect(std.mem.indexOf(u8, src, "[[kernel]] void tf_wsp_readout_f32(") != null);
    try t.expect(std.mem.indexOf(u8, src, "const device bfloat* rows [[buffer(0)]]") != null);
    try t.expect(std.mem.indexOf(u8, src, "const device float* rows [[buffer(0)]]") != null);
    try t.expect(std.mem.indexOf(u8, src, "if (!p.readout_only || gid.x >= p.probe_count || gid.y >= p.row_count) return;") != null);
}
