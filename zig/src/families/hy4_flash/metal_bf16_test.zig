//! Live Metal GPU numerical parity and fail-closed refusal tests for Hy4-flash lossless BF16 kernels.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const bf16 = @import("metal_bf16.zig");
const toBf16 = core.quant.convert.bf16;

fn wide(bits: u16) f64 {
    return @as(f32, @bitCast(@as(u32, bits) << 16));
}

fn randBf16(rng: std.Random, slice: []u16, scale: f32) void {
    for (slice) |*v| {
        const u: f32 = (rng.float(f32) * 2.0 - 1.0) * scale;
        v.* = toBf16(u);
    }
}

fn refSwiglu(g_sum: f64, u_sum: f64, limit: f32) u16 {
    var gate: f64 = wide(toBf16(@floatCast(g_sum)));
    var val: f64 = wide(toBf16(@floatCast(u_sum)));
    if (limit > 0) {
        gate = @min(gate, @as(f64, limit));
        val = std.math.clamp(val, -@as(f64, limit), @as(f64, limit));
    }
    const act: f64 = wide(toBf16(@floatCast(gate / (1.0 + @exp(-gate)))));
    return toBf16(@floatCast(act * val));
}

fn expectNearBf16(got_bits: u16, ref_bits: u16, tol: f64, rel: f64) !void {
    const g = wide(got_bits);
    const r = wide(ref_bits);
    const err = @abs(g - r);
    const bound = @max(tol, @abs(r) * rel);
    if (err > bound) {
        std.debug.print("bf16 mismatch: got={d} (0x{x}) ref={d} (0x{x}) err={d} bound={d}\n", .{ g, got_bits, r, ref_bits, err, bound });
        return error.TestExpectedApproxEqAbs;
    }
}

test "Hy4 BF16 metal: default linear matvec is bit-exact across all row counts 1..65" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels = try bf16.Kernels.load(device);
    defer kernels.deinit();
    try std.testing.expect(kernels.nax == null);

    var prng = std.Random.DefaultPrng.init(0x41424344);
    const rng = prng.random();

    for ([_][2]u32{ .{ 128, 128 }, .{ 640, 256 } }) |nk| {
        const n = nk[0];
        const k = nk[1];
        const max_r: u32 = 65;
        const w_host = try a.alloc(u16, @as(usize, n) * k);
        defer a.free(w_host);
        const x_host = try a.alloc(u16, @as(usize, max_r) * k);
        defer a.free(x_host);
        randBf16(rng, w_host, 0.5);
        randBf16(rng, x_host, 0.5);

        const w_buf = try device.buffer(w_host.len * 2, mtl.ResourceOptions.shared);
        defer w_buf.deinit();
        @memcpy(w_buf.slice(u16, w_host.len), w_host);
        const x_buf = try device.buffer(x_host.len * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        @memcpy(x_buf.slice(u16, x_host.len), x_host);
        const y_buf = try device.buffer(@as(usize, max_r) * n * 2, mtl.ResourceOptions.shared);
        defer y_buf.deinit();

        const w_mat: bf16.Matrix = .{ .w = w_buf, .n = n, .k = k };

        // Row-0 output from rows=1 must match bit-for-bit across every batch size (decode, verify, and prompt).
        const solo = try a.alloc(u16, n);
        defer a.free(solo);

        for ([_]u32{ 1, 2, 4, 6, 8, 9, 16, 32, 65 }) |rows| {
            @memset(y_buf.slice(u16, @as(usize, rows) * n), 0);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            try kernels.linear(enc, w_mat, .{ .buffer = x_buf }, .{ .buffer = y_buf }, rows);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);

            const got = y_buf.slice(u16, @as(usize, rows) * n);
            if (rows == 1) @memcpy(solo, got[0..n]);
            try std.testing.expectEqualSlices(u16, solo, got[0..n]);

            for (0..rows) |r| {
                for (0..n) |c| {
                    var sum: f64 = 0;
                    for (0..k) |j| sum += wide(x_host[r * k + j]) * wide(w_host[c * k + j]);
                    try expectNearBf16(got[r * n + c], toBf16(@floatCast(sum)), 0.005, 0.005);
                }
            }
        }
    }
}

test "Hy4 BF16 metal: opt-in NAX GEMM is row-invariant and matches FP64 within tight bounds" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var kernels = try bf16.Kernels.loadWithOptions(device, .{ .use_nax = true });
    defer kernels.deinit();
    try std.testing.expect(kernels.nax != null);

    var prng = std.Random.DefaultPrng.init(0x51525354);
    const rng = prng.random();

    for ([_][2]u32{ .{ 128, 128 }, .{ 640, 256 } }) |nk| {
        const n = nk[0];
        const k = nk[1];
        const max_r: u32 = 65;
        const w_host = try a.alloc(u16, @as(usize, n) * k);
        defer a.free(w_host);
        const x_host = try a.alloc(u16, @as(usize, max_r) * k);
        defer a.free(x_host);
        randBf16(rng, w_host, 0.5);
        randBf16(rng, x_host, 0.5);

        const w_buf = try device.buffer(w_host.len * 2, mtl.ResourceOptions.shared);
        defer w_buf.deinit();
        @memcpy(w_buf.slice(u16, w_host.len), w_host);
        const x_buf = try device.buffer(x_host.len * 2, mtl.ResourceOptions.shared);
        defer x_buf.deinit();
        @memcpy(x_buf.slice(u16, x_host.len), x_host);
        const y_buf = try device.buffer(@as(usize, max_r) * n * 2, mtl.ResourceOptions.shared);
        defer y_buf.deinit();

        const w_mat: bf16.Matrix = .{ .w = w_buf, .n = n, .k = k };
        const solo = try a.alloc(u16, n);
        defer a.free(solo);

        for ([_]u32{ 1, 2, 4, 8, 9, 16, 32, 65 }) |rows| {
            @memset(y_buf.slice(u16, @as(usize, rows) * n), 0);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            try kernels.linear(enc, w_mat, .{ .buffer = x_buf }, .{ .buffer = y_buf }, rows);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);

            const got = y_buf.slice(u16, @as(usize, rows) * n);
            if (rows == 1) @memcpy(solo, got[0..n]);
            try std.testing.expectEqualSlices(u16, solo, got[0..n]);

            for (0..rows) |r| {
                for (0..n) |c| {
                    var sum: f64 = 0;
                    for (0..k) |j| sum += wide(x_host[r * k + j]) * wide(w_host[c * k + j]);
                    try expectNearBf16(got[r * n + c], toBf16(@floatCast(sum)), 0.005, 0.005);
                }
            }
        }
    }
}

test "Hy4 BF16 metal: embed and GPU Engram gather are bit-exact" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels = try bf16.Kernels.load(device);
    defer kernels.deinit();

    const vocab: u32 = 16;
    const hidden: u32 = 128;
    const rows: u32 = 4;
    const table_host = try a.alloc(u16, vocab * hidden);
    defer a.free(table_host);
    for (table_host, 0..) |*v, i| v.* = @truncate(0x3f80 +% (i * 17));

    const ids_host = [rows]u32{ 3, 15, 0, 99 }; // id=99 out of range -> must zero-fill
    const w_buf = try device.buffer(table_host.len * 2, mtl.ResourceOptions.shared);
    defer w_buf.deinit();
    @memcpy(w_buf.slice(u16, table_host.len), table_host);
    const ids_buf = try device.buffer(rows * 4, mtl.ResourceOptions.shared);
    defer ids_buf.deinit();
    @memcpy(ids_buf.slice(u32, rows), &ids_host);
    const out_buf = try device.buffer(rows * hidden * 2, mtl.ResourceOptions.shared);
    defer out_buf.deinit();
    @memset(out_buf.slice(u16, rows * hidden), 0xaaaa);

    // Engram gather: 20 rows x 96 width, gather 3 cells (including one OOB row -> 0)
    const erows: u32 = 20;
    const etab = try a.alloc(u16, erows * 96);
    defer a.free(etab);
    for (etab, 0..) |*v, i| v.* = @truncate(0x4000 +% (i * 13));
    const etab_buf = try device.buffer(etab.len * 2, mtl.ResourceOptions.shared);
    defer etab_buf.deinit();
    @memcpy(etab_buf.slice(u16, etab.len), etab);
    const ridx = [3]u32{ 5, 19, 999 };
    const ridx_buf = try device.buffer(ridx.len * 4, mtl.ResourceOptions.shared);
    defer ridx_buf.deinit();
    @memcpy(ridx_buf.slice(u32, ridx.len), &ridx);
    const eout_buf = try device.buffer(ridx.len * 96 * 2, mtl.ResourceOptions.shared);
    defer eout_buf.deinit();

    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        try kernels.embed(enc, .{ .w = w_buf, .vocab = vocab, .hidden = hidden }, .{ .buffer = ids_buf }, .{ .buffer = out_buf }, rows);
        try kernels.engramGather(enc, etab_buf, erows, ridx_buf, eout_buf, ridx.len * 96);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
    }

    const got_emb = out_buf.slice(u16, rows * hidden);
    for (ids_host, 0..) |id, r| {
        for (0..hidden) |c| {
            const want: u16 = if (id < vocab) table_host[@as(usize, id) * hidden + c] else 0;
            try std.testing.expectEqual(want, got_emb[r * hidden + c]);
        }
    }
    const got_eng = eout_buf.slice(u16, ridx.len * 96);
    for (ridx, 0..) |row, idx| {
        for (0..96) |c| {
            const want: u16 = if (row < erows) etab[@as(usize, row) * 96 + c] else 0;
            try std.testing.expectEqual(want, got_eng[idx * 96 + c]);
        }
    }
}

test "Hy4 BF16 metal: grouped experts decode and opt-in NAX prompt match FP64 with SwiGLU clamp" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels = try bf16.Kernels.load(device);
    defer kernels.deinit();
    var nax_kernels = try bf16.Kernels.loadWithOptions(device, .{ .use_nax = true });
    defer nax_kernels.deinit();

    const width: u32 = 128;
    const inner: u32 = 128;
    const experts: u32 = 12;
    const picks: u32 = 4;
    const rows: u32 = 96;
    const pairs: u32 = rows * picks;
    const limit: f32 = 1.5;

    var prng = std.Random.DefaultPrng.init(0x99887766);
    const rng = prng.random();

    const gu_host = try a.alloc(u16, @as(usize, experts) * 2 * inner * width);
    defer a.free(gu_host);
    const dn_host = try a.alloc(u16, @as(usize, experts) * width * inner);
    defer a.free(dn_host);
    const x_host = try a.alloc(u16, @as(usize, rows) * width);
    defer a.free(x_host);
    randBf16(rng, gu_host, 0.8);
    randBf16(rng, dn_host, 0.5);
    randBf16(rng, x_host, 0.8);

    const pick_host = try a.alloc(i32, pairs);
    defer a.free(pick_host);
    for (0..rows) |r| {
        // Route every row's slot 0 to expert 0 (cnt=96 > 32) to stress multi-tile r0 barriers in NAX experts.
        pick_host[r * picks] = 0;
        for (1..picks) |p| pick_host[r * picks + p] = @intCast(1 + (r * 3 + p * 2) % (experts - 1));
    }

    const gu_buf = try device.buffer(gu_host.len * 2, mtl.ResourceOptions.shared);
    defer gu_buf.deinit();
    @memcpy(gu_buf.slice(u16, gu_host.len), gu_host);
    const dn_buf = try device.buffer(dn_host.len * 2, mtl.ResourceOptions.shared);
    defer dn_buf.deinit();
    @memcpy(dn_buf.slice(u16, dn_host.len), dn_host);
    const x_buf = try device.buffer(x_host.len * 2, mtl.ResourceOptions.shared);
    defer x_buf.deinit();
    @memcpy(x_buf.slice(u16, x_host.len), x_host);
    const pick_buf = try device.buffer(pairs * 4, mtl.ResourceOptions.shared);
    defer pick_buf.deinit();
    @memcpy(pick_buf.slice(i32, pairs), pick_host);
    const ids_buf = try device.buffer(experts * 4, mtl.ResourceOptions.shared);
    defer ids_buf.deinit();
    const act_buf = try device.buffer(@as(usize, pairs) * inner * 2, mtl.ResourceOptions.shared);
    defer act_buf.deinit();
    const out_buf = try device.buffer(@as(usize, pairs) * width * 4, mtl.ResourceOptions.shared);
    defer out_buf.deinit();

    var scratch = try bf16.ExpertScratch.init(device, rows, picks);
    defer scratch.deinit();
    const ew: bf16.ExpertWeights = .{ .gate_up = gu_buf, .down = dn_buf, .experts = experts, .width = width, .inner = inner };

    // Reference FP64 for every pair.
    const ref_out = try a.alloc(f32, @as(usize, pairs) * width);
    defer a.free(ref_out);
    const act_ref = try a.alloc(u16, inner);
    defer a.free(act_ref);
    for (0..pairs) |pr| {
        const row = pr / picks;
        const eid: usize = @intCast(pick_host[pr]);
        const gu_e = gu_host[eid * 2 * inner * width ..];
        const dn_e = dn_host[eid * width * inner ..];
        for (0..inner) |c| {
            var sg: f64 = 0;
            var su: f64 = 0;
            for (0..width) |k| {
                const xv = wide(x_host[row * width + k]);
                sg += xv * wide(gu_e[c * width + k]);
                su += xv * wide(gu_e[(inner + c) * width + k]);
            }
            act_ref[c] = refSwiglu(sg, su, limit);
        }
        for (0..width) |c| {
            var sd: f64 = 0;
            for (0..inner) |k| sd += wide(act_ref[k]) * wide(dn_e[c * inner + k]);
            ref_out[pr * width + c] = @floatCast(sd);
        }
    }

    // Run portable (default, bit-exact) once and opt-in NAX (prompt=true) 10x to verify multi-tile determinism vs FP64.
    const first_nax = try a.alloc(f32, @as(usize, pairs) * width);
    defer a.free(first_nax);
    for ([_]bool{ false, true }) |use_nax| {
        const active = if (use_nax) &nax_kernels else &kernels;
        const reps: usize = if (use_nax) 10 else 1;
        for (0..reps) |rep| {
            @memset(out_buf.slice(f32, @as(usize, pairs) * width), 0);
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            const cb = queue.commandBuffer();
            const enc = cb.compute(.concurrent);
            const jobs = try active.group(enc, &scratch, .{ .buffer = pick_buf }, .{ .buffer = ids_buf }, rows, pairs, experts);
            enc.barrier();
            try active.expertsForward(enc, ew, jobs, .{ .buffer = x_buf }, .{ .buffer = act_buf }, .{ .buffer = out_buf }, rows, pairs, experts, picks, limit, use_nax);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(cb.failure() == null);

            const got = out_buf.slice(f32, @as(usize, pairs) * width);
            if (use_nax and rep == 0) @memcpy(first_nax, got);
            if (use_nax and rep > 0) try std.testing.expectEqualSlices(f32, first_nax, got);
            if (rep == 0) {
                for (got, ref_out, 0..) |g, r, idx| {
                    const diff = @abs(g - r);
                    const bound: f32 = @max(0.01, @abs(r) * 0.008);
                    if (diff > bound) {
                        std.debug.print("expert mismatch use_nax={} idx={d}: got={d} ref={d} diff={d}\n", .{ use_nax, idx, g, r, diff });
                        return error.TestExpectedApproxEqAbs;
                    }
                }
            }
        }
    }

    // Row-0 decode (rows=1, prepare identity) must be bit-identical to row-0 of portable grouped batch!
    const solo_out = try a.alloc(f32, @as(usize, picks) * width);
    defer a.free(solo_out);
    {
        @memset(out_buf.slice(f32, @as(usize, pairs) * width), 0);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        const jobs = try kernels.group(enc, &scratch, .{ .buffer = pick_buf }, .{ .buffer = ids_buf }, rows, pairs, experts);
        enc.barrier();
        try kernels.expertsForward(enc, ew, jobs, .{ .buffer = x_buf }, .{ .buffer = act_buf }, .{ .buffer = out_buf }, rows, pairs, experts, picks, limit, false);
        enc.end();
        cb.commit();
        cb.wait();
        @memcpy(solo_out, out_buf.slice(f32, @as(usize, picks) * width));
    }
    {
        @memset(out_buf.slice(f32, @as(usize, picks) * width), 0);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const enc = cb.compute(.concurrent);
        const jobs = try kernels.prepare(enc, &scratch, .{
            .pick = .{ .buffer = pick_buf },
            .ids = .{ .buffer = ids_buf },
            .members = .{ .buffer = pick_buf },
            .count = .{ .buffer = ids_buf },
        }, 1, picks, 16);
        try kernels.expertsForward(enc, ew, jobs, .{ .buffer = x_buf }, .{ .buffer = act_buf }, .{ .buffer = out_buf }, 1, picks, picks, picks, limit, false);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(cb.failure() == null);
        try std.testing.expectEqualSlices(f32, solo_out, out_buf.slice(f32, @as(usize, picks) * width));
    }
}

test "Hy4 BF16 metal: host bounds and shape validators fail closed" {
    const device = try mtl.Device.init();
    defer device.deinit();
    const tiny = try device.buffer(16, mtl.ResourceOptions.shared);
    defer tiny.deinit();
    const big = try device.buffer(4096, mtl.ResourceOptions.shared);
    defer big.deinit();

    // Linear refusals: zero rows, non-multiple-of-8 k, short weight/output, misaligned offset.
    try std.testing.expectError(error.BadHy4Bf16Shape, bf16.checkLinear(.{ .w = big, .n = 8, .k = 8 }, .{ .buffer = big }, .{ .buffer = big }, 0));
    try std.testing.expectError(error.BadHy4Bf16Shape, bf16.checkLinear(.{ .w = big, .n = 8, .k = 12 }, .{ .buffer = big }, .{ .buffer = big }, 1));
    try std.testing.expectError(error.BadHy4Bf16Buffer, bf16.checkLinear(.{ .w = tiny, .n = 8, .k = 8 }, .{ .buffer = big }, .{ .buffer = big }, 1));
    try std.testing.expectError(error.BadHy4Bf16Buffer, bf16.checkLinear(.{ .w = big, .n = 8, .k = 8 }, .{ .buffer = big, .offset = 1 }, .{ .buffer = big }, 1));

    // Embed refusals.
    try std.testing.expectError(error.BadHy4Bf16Shape, bf16.checkEmbed(.{ .w = big, .vocab = 0, .hidden = 8 }, .{ .buffer = big }, .{ .buffer = big }, 1));
    try std.testing.expectError(error.BadHy4Bf16Buffer, bf16.checkEmbed(.{ .w = tiny, .vocab = 8, .hidden = 8 }, .{ .buffer = big }, .{ .buffer = big }, 1));

    // Experts refusals: negative/NaN limit, mismatched pairs, short job buffers.
    const ew: bf16.ExpertWeights = .{ .gate_up = big, .down = big, .experts = 1, .width = 8, .inner = 8 };
    const jobs: bf16.Jobs = .{ .offsets = .{ .buffer = big }, .order = .{ .buffer = big }, .ids = .{ .buffer = big } };
    try std.testing.expectError(error.BadHy4Bf16Shape, bf16.checkExperts(ew, jobs, .{ .buffer = big }, .{ .buffer = big }, .{ .buffer = big }, 1, 2, 2, 2, -1.0));
    try std.testing.expectError(error.BadHy4Bf16Shape, bf16.checkExperts(ew, jobs, .{ .buffer = big }, .{ .buffer = big }, .{ .buffer = big }, 1, 2, 2, 2, std.math.nan(f32)));
    try std.testing.expectError(error.BadHy4Bf16Shape, bf16.checkExperts(ew, jobs, .{ .buffer = big }, .{ .buffer = big }, .{ .buffer = big }, 1, 3, 2, 2, 0.0));
    const bad_jobs: bf16.Jobs = .{ .offsets = .{ .buffer = tiny, .offset = 12 }, .order = .{ .buffer = big }, .ids = .{ .buffer = big } };
    try std.testing.expectError(error.BadHy4Bf16Buffer, bf16.checkExperts(ew, bad_jobs, .{ .buffer = big }, .{ .buffer = big }, .{ .buffer = big }, 1, 2, 2, 2, 0.0));
}
