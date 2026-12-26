//! Metal TFQ5 parity (all 8 rates 1.5..5.0 bpw, Split-K decode, BM=64 NAX prefill, TP=2/4) and EXLR8 bench.
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("tfq3_format");
const tf5 = fmt.tfq5;
const tp = fmt.tfq_tp;
const m5 = @import("exlr8_metal").tfq5;
const mixed_check = @import("tfq5_metal_mixed_check.zig");
const rows_check = @import("tfq5_metal_rows_check.zig");
const grouped_check = @import("tfq5_metal_grouped_check.zig");
const ex_op = @import("exlr8_metal").projection;
const ex_pr = @import("exlr8_metal").prompt;

fn uploadBytes(device: mtl.Device, raw: []const u8) !mtl.Buffer {
    const b = try device.buffer(@max(raw.len, 16), mtl.ResourceOptions.shared);
    if (raw.len > 0) @memcpy(b.contents()[0..raw.len], raw);
    return b;
}

fn allocZeros(device: mtl.Device, len: usize) !mtl.Buffer {
    const b = try device.buffer(@max(len, 16), mtl.ResourceOptions.shared);
    @memset(b.contents()[0..b.length()], 0);
    return b;
}

fn submit(cb: mtl.CommandBuffer) !f64 {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU failure: {s}\n", .{msg});
        return error.GpuFailure;
    }
    return cb.gpuSeconds();
}

fn cosine(a: []const f64, b: []const f64) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    return if (na == 0 or nb == 0) 0 else dot / (@sqrt(na) * @sqrt(nb));
}

fn median(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    return vals[vals.len / 2];
}

fn readF32Row(buf: mtl.Buffer, row: usize, stride: usize, n: usize, out: []f64) void {
    const s = buf.slice(f32, (row + 1) * stride);
    for (0..n) |i| out[i] = @floatCast(s[row * stride + i]);
}

fn readBf16Row(buf: mtl.Buffer, row: usize, stride: usize, n: usize, out: []f64) void {
    const s = buf.slice(u16, (row + 1) * stride);
    for (0..n) |i| out[i] = @floatCast(@as(f32, @bitCast(@as(u32, s[row * stride + i]) << 16)));
}

fn checkRateParity(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const m5.Pipelines,
    lut_buf: mtl.Buffer,
    pw: *const tf5.PwV5Tables,
    rate_x2: u32,
) !void {
    const n: u32 = 256;
    const k: u32 = 512;
    const rows: u32 = 129;
    const ldo: u32 = n + 64;
    var prng = std.Random.DefaultPrng.init(0x54465135 +% rate_x2 * 97);
    const rng = prng.random();

    const nw: usize = @intCast(try tf5.tensorU32Words(n, k, rate_x2));
    const ns: usize = @intCast(tf5.matScales(n, k));
    const words = try gpa.alloc(u32, nw);
    defer gpa.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try gpa.alloc(u16, ns);
    defer gpa.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.04 + rng.float(f32) * 0.16)));
    const su = try gpa.alloc(u16, k);
    defer gpa.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const sv = try gpa.alloc(u16, n);
    defer gpa.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.5 + rng.float(f32) * 1.0)));
    const x_f32 = try gpa.alloc(f32, @as(usize, rows) * @as(usize, k));
    defer gpa.free(x_f32);
    const x_bf16 = try gpa.alloc(u16, x_f32.len);
    defer gpa.free(x_bf16);
    for (0..x_f32.len) |i| {
        const v = (rng.float(f32) * 2.0 - 1.0) * 1.25;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast((bits +% 0x7FFF +% ((bits >> 16) & 1)) >> 16);
        x_bf16[i] = bf;
        x_f32[i] = @bitCast(@as(u32, bf) << 16);
    }

    const check_rows = [_]usize{ 0, 3, 16, 31, 32, 63, 64, 128 };
    var ref_rows: [check_rows.len][256]f64 = undefined;
    for (check_rows, 0..) |r_idx, ci| {
        try tf5.matvecRef(words, scales, n, k, rate_x2, &pw.lut_fp16, su, sv, x_f32[r_idx * k ..][0..k], &ref_rows[ci]);
    }

    const bw = try uploadBytes(device, std.mem.sliceAsBytes(words));
    defer bw.deinit();
    const bs = try uploadBytes(device, std.mem.sliceAsBytes(scales));
    defer bs.deinit();
    const bsu = try uploadBytes(device, std.mem.sliceAsBytes(su));
    defer bsu.deinit();
    const bsv = try uploadBytes(device, std.mem.sliceAsBytes(sv));
    defer bsv.deinit();
    const bx_f32 = try uploadBytes(device, std.mem.sliceAsBytes(x_f32));
    defer bx_f32.deinit();
    const bx_bf16 = try uploadBytes(device, std.mem.sliceAsBytes(x_bf16));
    defer bx_bf16.deinit();
    const bxrot = try allocZeros(device, @as(usize, rows) * @as(usize, k) * 2);
    defer bxrot.deinit();
    const bpart = try allocZeros(device, 4 * @as(usize, n) * 4 * 4);
    defer bpart.deinit();
    const by_f32 = try allocZeros(device, @as(usize, rows) * @as(usize, ldo) * 4);
    defer by_f32.deinit();
    const by_bf16 = try allocZeros(device, @as(usize, rows) * @as(usize, ldo) * 2);
    defer by_bf16.deinit();

    const w: m5.Weight = .{
        .words = .{ .buf = bw },
        .scales = .{ .buf = bs },
        .lut_fp16 = .{ .buf = lut_buf },
        .su = .{ .buf = bsu },
        .sv = .{ .buf = bsv },
        .n = n,
        .k = k,
        .rate_x2 = rate_x2,
    };

    var got: [256]f64 = undefined;
    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx_f32 }, .{ .buf = by_f32 }, null, 1, k, ldo, 1, true, true);
        e.end();
        _ = try submit(cb);
    }
    readF32Row(by_f32, 0, ldo, n, &got);
    const cos_d1 = cosine(&got, &ref_rows[0]);
    if (cos_d1 < 0.999999) return error.Tfq5MetalParityFailed;

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx_f32 }, .{ .buf = by_f32 }, .{ .buf = bpart }, 4, k, ldo, 4, true, true);
        e.end();
        _ = try submit(cb);
    }
    readF32Row(by_f32, 3, ldo, n, &got);
    const cos_d4 = cosine(&got, &ref_rows[1]);
    if (cos_d4 < 0.999999) return error.Tfq5MetalParityFailed;

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodeDecode(pipes, e, w, .{ .buf = bx_bf16 }, .{ .buf = by_bf16 }, .{ .buf = bpart }, 4, k, ldo, 4, false, false);
        e.end();
        _ = try submit(cb);
    }
    readBf16Row(by_bf16, 0, ldo, n, &got);
    const cos_bf = cosine(&got, &ref_rows[0]);
    if (cos_bf < 0.9998) return error.Tfq5MetalParityFailed;

    {
        const cb = queue.commandBuffer();
        const e = cb.compute(.serial);
        try m5.encodePromptNax(pipes, e, w, .{ .buf = bx_f32 }, .{ .buf = bxrot }, .{ .buf = by_f32 }, rows, k, ldo, true, true);
        e.end();
        _ = try submit(cb);
    }
    var min_nax: f64 = 1.0;
    for (check_rows, 0..) |r_idx, ci| {
        readF32Row(by_f32, r_idx, ldo, n, &got);
        min_nax = @min(min_nax, cosine(&got, &ref_rows[ci]));
    }
    if (min_nax < 0.99999) return error.Tfq5MetalParityFailed;

    std.debug.print(
        "PASS Metal TFQ5 r={d} ({d:.1}bpw): dec1={d:.7} dec4_sk4={d:.7} bf16={d:.6} nax_bm64={d:.7}\n",
        .{ rate_x2, @as(f64, @floatFromInt(rate_x2)) * 0.5, cos_d1, cos_d4, cos_bf, min_nax },
    );
}

fn checkMetalTpParity(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    pipes: *const m5.Pipelines,
    lut_buf: mtl.Buffer,
    pw: *const tf5.PwV5Tables,
) !void {
    const n: u32 = 512;
    const k: u32 = 512;
    const rate_x2: u32 = 6;
    var prng = std.Random.DefaultPrng.init(0x54503500);
    const rng = prng.random();
    const nw: usize = @intCast(try tf5.tensorU32Words(n, k, rate_x2));
    const ns: usize = @intCast(tf5.matScales(n, k));
    const words = try gpa.alloc(u32, nw);
    defer gpa.free(words);
    for (words) |*w| w.* = rng.int(u32);
    const scales = try gpa.alloc(u16, ns);
    defer gpa.free(scales);
    for (scales) |*s| s.* = @bitCast(@as(f16, @floatCast(0.05 + rng.float(f32) * 0.15)));
    const su = try gpa.alloc(u16, k);
    defer gpa.free(su);
    for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8)));
    const sv = try gpa.alloc(u16, n);
    defer gpa.free(sv);
    for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(0.6 + rng.float(f32) * 0.8)));
    const x = try gpa.alloc(f32, k);
    defer gpa.free(x);
    for (x) |*v| v.* = rng.float(f32) * 2.0 - 1.0;

    var ref_y: [512]f64 = undefined;
    try tf5.matvecRef(words, scales, n, k, rate_x2, &pw.lut_fp16, su, sv, x, &ref_y);

    const bx = try uploadBytes(device, std.mem.sliceAsBytes(x));
    defer bx.deinit();
    const bpart = try allocZeros(device, @as(usize, n) * 4 * 4);
    defer bpart.deinit();

    for ([_]u32{ 2, 4 }) |world| {
        var col_y: [512]f64 = undefined;
        var row_y: [512]f64 = @splat(0.0);
        for (0..world) |rk| {
            const rr = try tp.computeEvenRange(n, world, @intCast(rk));
            var cs = try tp.sliceTfq5Col(gpa, words, scales, su, sv, n, k, rate_x2, rr);
            defer cs.deinit(gpa);
            const cw = try uploadBytes(device, std.mem.sliceAsBytes(cs.words));
            defer cw.deinit();
            const csc = try uploadBytes(device, std.mem.sliceAsBytes(cs.scales));
            defer csc.deinit();
            const csu = try uploadBytes(device, std.mem.sliceAsBytes(cs.su.?));
            defer csu.deinit();
            const csv = try uploadBytes(device, std.mem.sliceAsBytes(cs.sv.?));
            defer csv.deinit();
            const cy = try allocZeros(device, @as(usize, cs.r) * 4);
            defer cy.deinit();
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try m5.encodeDecode(pipes, e, .{
                    .words = .{ .buf = cw },
                    .scales = .{ .buf = csc },
                    .lut_fp16 = .{ .buf = lut_buf },
                    .su = .{ .buf = csu },
                    .sv = .{ .buf = csv },
                    .n = cs.r,
                    .k = cs.c,
                    .rate_x2 = rate_x2,
                }, .{ .buf = bx }, .{ .buf = cy }, .{ .buf = bpart }, 1, k, cs.r, 2, true, true);
                e.end();
                _ = try submit(cb);
            }
            readF32Row(cy, 0, cs.r, cs.r, col_y[rr.start..][0..rr.count]);

            const cr = try tp.computeEvenRange(k, world, @intCast(rk));
            var rs = try tp.sliceTfq5Row(gpa, words, scales, su, sv, n, k, rate_x2, cr);
            defer rs.deinit(gpa);
            const rw = try uploadBytes(device, std.mem.sliceAsBytes(rs.words));
            defer rw.deinit();
            const rsc = try uploadBytes(device, std.mem.sliceAsBytes(rs.scales));
            defer rsc.deinit();
            const rsu = try uploadBytes(device, std.mem.sliceAsBytes(rs.su.?));
            defer rsu.deinit();
            const rsv = try uploadBytes(device, std.mem.sliceAsBytes(rs.sv.?));
            defer rsv.deinit();
            const ry = try allocZeros(device, @as(usize, n) * 4);
            defer ry.deinit();
            {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try m5.encodeDecode(pipes, e, .{
                    .words = .{ .buf = rw },
                    .scales = .{ .buf = rsc },
                    .lut_fp16 = .{ .buf = lut_buf },
                    .su = .{ .buf = rsu },
                    .sv = .{ .buf = rsv },
                    .n = n,
                    .k = cr.count,
                    .rate_x2 = rate_x2,
                }, .{ .buf = bx, .off = @as(usize, cr.start) * 4 }, .{ .buf = ry }, null, 1, cr.count, n, 1, true, true);
                e.end();
                _ = try submit(cb);
            }
            var tmp: [512]f64 = undefined;
            readF32Row(ry, 0, n, n, &tmp);
            for (0..n) |i| row_y[i] += tmp[i];
        }
        const cc = cosine(&col_y, &ref_y);
        const cr = cosine(&row_y, &ref_y);
        if (cc < 0.999999 or cr < 0.999999) return error.Tfq5MetalTpParityFailed;
        std.debug.print("PASS Metal TFQ5 TP={d} [512,512]: Col-TP cos={d:.7}, Row-TP cos={d:.7}\n", .{ world, cc, cr });
    }
}

fn benchVsExlr8(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    p5: *const m5.Pipelines,
    lut_buf: mtl.Buffer,
) !void {
    var ex_p = try ex_op.Pipelines.load(device);
    defer ex_p.deinit();
    var ex_pm = try ex_pr.Pipelines.load(gpa, device);
    defer ex_pm.deinit();

    const Shape = struct { name: []const u8, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .name = "down_4096x14336", .n = 4096, .k = 14336 },
        .{ .name = "gate_14336x4096", .n = 14336, .k = 4096 },
        .{ .name = "sq_4096x4096", .n = 4096, .k = 4096 },
    };
    const ks = [_]u32{ 2, 3, 4 };
    const pf_m: u32 = 128;
    const max_dim: usize = 14336;

    const bx = try allocZeros(device, @as(usize, pf_m) * max_dim * 2);
    defer bx.deinit();
    @memset(bx.contents()[0..bx.length()], 0x3c);
    const by = try allocZeros(device, @as(usize, pf_m) * max_dim * 2);
    defer by.deinit();
    const bxrot5 = try allocZeros(device, @as(usize, pf_m) * max_dim * 2);
    defer bxrot5.deinit();
    const bxrot_ex = try allocZeros(device, @as(usize, pf_m) * max_dim * 4);
    defer bxrot_ex.deinit();
    const bpart = try allocZeros(device, 4 * max_dim * 8 * 4);
    defer bpart.deinit();
    const bsu = try allocZeros(device, max_dim * 2);
    defer bsu.deinit();
    @memset(bsu.contents()[0..bsu.length()], 0x3c);
    const bsv = try allocZeros(device, max_dim * 2);
    defer bsv.deinit();
    @memset(bsv.contents()[0..bsv.length()], 0x3c);
    const ex_signs = try allocZeros(device, max_dim * 2);
    defer ex_signs.deinit();
    @memset(ex_signs.contents()[0..ex_signs.length()], 1);

    for (shapes) |sh| {
        const nbr = sh.n >> 7;
        const nbc = sh.k >> 7;
        const ex_halves = try allocZeros(device, (@as(usize, nbr) * nbc + sh.n + sh.k + 256) * 2);
        defer ex_halves.deinit();
        @memset(ex_halves.contents()[0..ex_halves.length()], 0x3c);

        for (ks) |kbits| {
            const rate_x2 = kbits * 2;
            const nw: usize = @intCast(try tf5.tensorU32Words(sh.n, sh.k, rate_x2));
            const ns: usize = @intCast(tf5.matScales(sh.n, sh.k));
            const bw = try allocZeros(device, nw * 4);
            defer bw.deinit();
            @memset(bw.contents()[0..bw.length()], 0x55);
            const bsc = try allocZeros(device, ns * 2);
            defer bsc.deinit();
            @memset(bsc.contents()[0..bsc.length()], 0x30);

            const w5: m5.Weight = .{
                .words = .{ .buf = bw },
                .scales = .{ .buf = bsc },
                .lut_fp16 = .{ .buf = lut_buf },
                .su = .{ .buf = bsu },
                .sv = .{ .buf = bsv },
                .n = sh.n,
                .k = sh.k,
                .rate_x2 = rate_x2,
            };

            const bases_h = try gpa.alloc(u64, @as(usize, nbr) * nbc);
            defer gpa.free(bases_h);
            const run_bytes: u64 = 64 * 32 * kbits;
            for (bases_h, 0..) |*b, idx| b.* = @as(u64, idx) * run_bytes;
            const jobs_h = try gpa.alloc(ex_op.Job, nbr);
            defer gpa.free(jobs_h);
            for (jobs_h, 0..) |*j, br| {
                j.* = .{
                    .k = kbits,
                    .blocks = nbc,
                    .base = @intCast(br * nbc),
                    .in_scale = @intCast(br * nbc),
                    .out_scale = @intCast(nbr * nbc + br * 128),
                    .out_sign = @intCast(br * 128),
                    .out_block = ex_op.none,
                    .x_col = 0,
                    .y_col = @intCast(br * 128),
                    .raw = 0,
                    .members = 0,
                    .count = 0,
                };
            }
            const ex_bases = try uploadBytes(device, std.mem.sliceAsBytes(bases_h));
            defer ex_bases.deinit();
            const ex_jobs = try uploadBytes(device, std.mem.sliceAsBytes(jobs_h));
            defer ex_jobs.deinit();
            const ex_tbl: ex_op.Tables = .{
                .weights = bw,
                .bases = ex_bases,
                .halves = ex_halves,
                .signs = ex_signs,
                .jobs = ex_jobs,
                .count = nbr,
                .blocks = nbc,
            };

            const iters = 15;
            var t5_d1: [iters]f64 = undefined;
            var te_d1: [iters]f64 = undefined;
            var t5_pf: [iters]f64 = undefined;
            var te_pf: [iters]f64 = undefined;
            const sk = m5.pickSplitK(sh.n, sh.k);
            const rot1: ex_op.Rotate = .{
                .rows = 1,
                .x_stride = sh.k,
                .x_col = 0,
                .x_f32 = 0,
                .r_stride = sh.k,
                .r_col = 0,
                .sign = 0,
                .scale = 0,
                .slot_cols = 0,
                .scales = 0,
                .row_slots = 0,
            };
            var rot_pf = rot1;
            rot_pf.rows = pf_m;

            for (0..3) |_| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try m5.encodeDecode(p5, e, w5, .{ .buf = bx }, .{ .buf = by }, .{ .buf = bpart }, 1, sh.k, sh.n, sk, false, false);
                e.end();
                _ = try submit(cb);
            }
            for (0..iters) |it| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try m5.encodeDecode(p5, e, w5, .{ .buf = bx }, .{ .buf = by }, .{ .buf = bpart }, 1, sh.k, sh.n, sk, false, false);
                e.end();
                t5_d1[it] = try submit(cb);
            }

            for (0..3) |_| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try ex_op.encodeRotate(&ex_p, e, .{ .buf = bx }, ex_signs, ex_halves, .{ .buf = bxrot_ex }, rot1, nbc, 1, null);
                e.barrier();
                try ex_op.encodeProject(&ex_p, e, .{ .buf = bxrot_ex }, ex_tbl, .{ .buf = by }, 1, sh.k, sh.n, false, null);
                e.end();
                _ = try submit(cb);
            }
            for (0..iters) |it| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try ex_op.encodeRotate(&ex_p, e, .{ .buf = bx }, ex_signs, ex_halves, .{ .buf = bxrot_ex }, rot1, nbc, 1, null);
                e.barrier();
                try ex_op.encodeProject(&ex_p, e, .{ .buf = bxrot_ex }, ex_tbl, .{ .buf = by }, 1, sh.k, sh.n, false, null);
                e.end();
                te_d1[it] = try submit(cb);
            }

            for (0..3) |_| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try m5.encodePromptNax(p5, e, w5, .{ .buf = bx }, .{ .buf = bxrot5 }, .{ .buf = by }, pf_m, sh.k, sh.n, false, false);
                e.end();
                _ = try submit(cb);
            }
            for (0..iters) |it| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try m5.encodePromptNax(p5, e, w5, .{ .buf = bx }, .{ .buf = bxrot5 }, .{ .buf = by }, pf_m, sh.k, sh.n, false, false);
                e.end();
                t5_pf[it] = try submit(cb);
            }

            for (0..3) |_| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try ex_op.encodeRotate(&ex_p, e, .{ .buf = bx }, ex_signs, ex_halves, .{ .buf = bxrot_ex }, rot_pf, nbc, 1, null);
                e.barrier();
                try ex_pr.encode(&ex_pm, e, .{ .buf = bxrot_ex }, ex_tbl, .{ .buf = by }, pf_m, sh.k, sh.n, false, null);
                e.end();
                _ = try submit(cb);
            }
            for (0..iters) |it| {
                const cb = queue.commandBuffer();
                const e = cb.compute(.serial);
                try ex_op.encodeRotate(&ex_p, e, .{ .buf = bx }, ex_signs, ex_halves, .{ .buf = bxrot_ex }, rot_pf, nbc, 1, null);
                e.barrier();
                try ex_pr.encode(&ex_pm, e, .{ .buf = bxrot_ex }, ex_tbl, .{ .buf = by }, pf_m, sh.k, sh.n, false, null);
                e.end();
                te_pf[it] = try submit(cb);
            }

            const d5_us = median(&t5_d1) * 1e6;
            const de_us = median(&te_d1) * 1e6;
            const p5_ms = median(&t5_pf) * 1e3;
            const pe_ms = median(&te_pf) * 1e3;
            const wt_bytes: f64 = @floatFromInt(nw * 4 + ns * 2);
            const d5_gbs = (wt_bytes / 1e9) / (d5_us / 1e6);
            const flops: f64 = 2.0 * @as(f64, pf_m) * @as(f64, sh.n) * @as(f64, sh.k);
            const p5_tf = (flops / 1e12) / (p5_ms / 1e3);
            std.debug.print(
                "RESULT Metal {s} K={d}: dec(M=1,sk={d}) TFQ5={d:.1}us ({d:.1}GB/s) vs EXLR8={d:.1}us ({d:.2}x) | prefill(M=128) TFQ5={d:.3}ms ({d:.1}TF) vs EXLR8={d:.3}ms ({d:.2}x)\n",
                .{ sh.name, kbits, sk, d5_us, d5_gbs, de_us, de_us / d5_us, p5_ms, p5_tf, pe_ms, pe_ms / p5_ms },
            );
        }
    }
}

pub fn main() !void {
    const gpa = std.heap.page_allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    std.debug.print("Metal TFQ5 check on {s} (NAX={})\n", .{ device.name(), device.tensorUnits() });
    var pipes = try m5.Pipelines.load(gpa, device);
    defer pipes.deinit();
    const pw = tf5.buildCanonicalPwV5();
    const lut_buf = try uploadBytes(device, std.mem.sliceAsBytes(&pw.lut_fp16));
    defer lut_buf.deinit();

    try rows_check.checkRowsParity(gpa, device, queue, &pipes, lut_buf);

    for (3..11) |r_usize| {
        try checkRateParity(gpa, device, queue, &pipes, lut_buf, &pw, @intCast(r_usize));
    }
    try checkMetalTpParity(gpa, device, queue, &pipes, lut_buf, &pw);
    try mixed_check.checkMixedRowblkParity(gpa, device, queue, &pipes, lut_buf, &pw);
    try mixed_check.checkMoeParity(gpa, device, queue, lut_buf, &pw);
    try grouped_check.checkGroupedParity(gpa, device, queue, lut_buf);
    try benchVsExlr8(gpa, device, queue, &pipes, lut_buf);
}
