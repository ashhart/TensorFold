//! Host bounds refusal tests and live Metal 0-ULP row-invariance tests for qwen27 EXL3 MoE and BF16 backbone.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const Frame = @import("gpu_frame.zig").Frame;
const projection = @import("projection.zig");
const has_exl3 = @hasDecl(@import("core"), "exl3_projection");

fn bf16FromF32(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn f32FromBf16(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn fillBf16(dst: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (dst) |*v| v.* = bf16FromF32((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn synthMoeConfig() cfg.Config {
    var c: cfg.Config = .{
        .layers = 4,
        .hidden = 256,
        .intermediate = 256,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 64,
        .k_heads = 2,
        .v_heads = 4,
        .dk = 64,
        .dv = 64,
        .conv_kernel = 4,
        .vocab = 128,
        .eps = 1e-6,
        .rope_dims = 64,
        .rope_theta = 10000000,
        .experts = 8,
        .top_k = 2,
        .moe_intermediate = 256,
        .exl3 = true,
        .shift_norms = true,
    };
    c.kinds[0] = .linear;
    c.kinds[1] = .linear;
    c.kinds[2] = .linear;
    c.kinds[3] = .attention;
    return c;
}

test "qwen27 exl3 host: BF16 projection, SwiGLU, and MoE bounds refuse malformed shapes and OOB buffers" {
    if (comptime !has_exl3) return error.SkipZigTest;
    const exl3 = @import("exl3.zig");
    const moe = @import("exl3_moe.zig");

    // Valid BF16 bounds pass.
    try exl3.checkBf16Mat(256, 1024, 4, 256, 0, 0, 4 * 1024 * 2, 0, 256 * 1024 * 2, 0, 4 * 256 * 2);
    // Refusal cases: zero rows/dims, stride < col_off + n, overflow, OOB x/w/y.
    try std.testing.expectError(error.BadCoreProjectionRows, exl3.checkBf16Mat(256, 1024, 0, 256, 0, 0, 8192, 0, 524288, 0, 2048));
    try std.testing.expectError(error.BadProjectionShape, exl3.checkBf16Mat(0, 1024, 1, 256, 0, 0, 8192, 0, 524288, 0, 2048));
    try std.testing.expectError(error.BadProjectionShape, exl3.checkBf16Mat(256, 0, 1, 256, 0, 0, 8192, 0, 524288, 0, 2048));
    try std.testing.expectError(error.InvalidExl3Stride, exl3.checkBf16Mat(256, 1024, 1, 128, 0, 0, 8192, 0, 524288, 0, 2048));
    try std.testing.expectError(error.InvalidExl3Stride, exl3.checkBf16Mat(256, 1024, 1, 256, 16, 0, 8192, 0, 524288, 0, 2048));
    try std.testing.expectError(error.InvalidExl3Stride, exl3.checkBf16Mat(256, 1024, 1, 256, std.math.maxInt(u32), 0, 8192, 0, 524288, 0, 2048));
    try std.testing.expectError(error.BufferOutOfBounds, exl3.checkBf16Mat(256, 1024, 4, 256, 0, 0, 4 * 1024 * 2 - 2, 0, 256 * 1024 * 2, 0, 4 * 256 * 2));
    try std.testing.expectError(error.BufferOutOfBounds, exl3.checkBf16Mat(256, 1024, 4, 256, 0, 0, 4 * 1024 * 2, 0, 256 * 1024 * 2 - 2, 0, 4 * 256 * 2));
    try std.testing.expectError(error.BufferOutOfBounds, exl3.checkBf16Mat(256, 1024, 4, 256, 0, 0, 4 * 1024 * 2, 0, 256 * 1024 * 2, 0, 4 * 256 * 2 - 2));

    // Fused SwiGLU alignment, mismatch, and OOB refusals.
    try exl3.checkBf16GuSwiglu(256, 1024, 256, 1024, 4, 0, 4 * 1024 * 2, 0, 256 * 1024 * 2, 0, 256 * 1024 * 2, 0, 4 * 256 * 2);
    try std.testing.expectError(error.BadCoreProjectionRows, exl3.checkBf16GuSwiglu(256, 1024, 256, 1024, 0, 0, 8192, 0, 524288, 0, 524288, 0, 2048));
    try std.testing.expectError(error.BadProjectionShape, exl3.checkBf16GuSwiglu(256, 1024, 128, 1024, 1, 0, 8192, 0, 524288, 0, 524288, 0, 2048));
    try std.testing.expectError(error.BadProjectionShape, exl3.checkBf16GuSwiglu(256, 1028, 256, 1028, 1, 0, 8192, 0, 600000, 0, 600000, 0, 2048));
    try std.testing.expectError(error.BadProjectionShape, exl3.checkBf16GuSwiglu(256, 1024, 256, 1024, 1, 8, 8192, 0, 524288, 0, 524288, 0, 2048));
    try std.testing.expectError(error.BufferOutOfBounds, exl3.checkBf16GuSwiglu(256, 1024, 256, 1024, 4, 0, 4 * 1024 * 2, 0, 256 * 1024 * 2, 0, 256 * 1024 * 2 - 2, 0, 4 * 256 * 2));

    // MoE bounds and geometry refusals.
    const c = synthMoeConfig();
    const dummy_buf: mtl.Buffer = undefined;
    var emo: exl3.Exl3Moe = .{
        .router = .{ .weight = dummy_buf, .offset = 0, .n = 8, .k = 256 },
        .shared_gate = .{ .weight = dummy_buf, .offset = 0, .n = 1, .k = 256 },
        .shared_g = .{ .weight = dummy_buf, .offset = 0, .n = 256, .k = 256 },
        .shared_u = .{ .weight = dummy_buf, .offset = 0, .n = 256, .k = 256 },
        .shared_down = .{ .weight = dummy_buf, .offset = 0, .n = 256, .k = 256 },
        .shared_affine = false,
        .slab = dummy_buf,
        .gate_desc = dummy_buf,
        .up_desc = dummy_buf,
        .down_desc = dummy_buf,
        .nax_cb = 2,
    };
    const ok_bounds: moe.MoeBounds = .{
        .x_off = 0,
        .x_len = 20 * 256 * 2,
        .y_off = 0,
        .y_len = 20 * 256 * 2,
        .shared_out_off = 0,
        .shared_out_len = 20 * 256 * 2,
        .router_off = 0,
        .router_len = 16 * 8 * 2,
        .picks_off = 0,
        .picks_len = 16 * 2 * 4,
        .weights_off = 0,
        .weights_len = 16 * 2 * 2,
        .act_off = 0,
        .act_len = 16 * 256 * 2,
    };
    try moe.checkMoe(c, &emo, ok_bounds, 20, 16);
    try std.testing.expectError(error.BadCoreProjectionRows, moe.checkMoe(c, &emo, ok_bounds, 0, 16));
    var bad_c = c;
    bad_c.moe_intermediate = 96;
    try std.testing.expectError(error.UnsupportedExpertShape, moe.checkMoe(bad_c, &emo, ok_bounds, 4, 16));
    bad_c = c;
    bad_c.experts = 257;
    try std.testing.expectError(error.UnsupportedExpertShape, moe.checkMoe(bad_c, &emo, ok_bounds, 4, 16));
    bad_c = c;
    bad_c.top_k = 16;
    try std.testing.expectError(error.UnsupportedExpertShape, moe.checkMoe(bad_c, &emo, ok_bounds, 4, 16));
    var bad_emo = emo;
    bad_emo.nax_cb = 4;
    try std.testing.expectError(error.UnsupportedExpertShape, moe.checkMoe(c, &bad_emo, ok_bounds, 4, 16));
    bad_emo = emo;
    bad_emo.shared_down = null;
    try std.testing.expectError(error.BadProjectionShape, moe.checkMoe(c, &bad_emo, ok_bounds, 4, 16));
    var bad_b = ok_bounds;
    bad_b.shared_out_len -= 2;
    try std.testing.expectError(error.BufferOutOfBounds, moe.checkMoe(c, &emo, bad_b, 20, 16));
    bad_b = ok_bounds;
    bad_b.picks_len -= 4;
    try std.testing.expectError(error.BufferOutOfBounds, moe.checkMoe(c, &emo, bad_b, 20, 16));
}

test "qwen27 exl3 GPU: BF16 GEMV/K-split/SwiGLU maintain 0-ULP parity across rows = 1..32" {
    if (comptime !has_exl3) return error.SkipZigTest;
    const exl3 = @import("exl3.zig");
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const a = std.testing.allocator;
    const c = synthMoeConfig();
    var gpu = try exl3.Gpu.init(dev, c);
    defer gpu.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const max_rows: u32 = 32;
    const Cases = [_]struct { n: u32, k: u32, ldy: u32, col_off: u32 }{
        .{ .n = 256, .k = 1024, .ldy = 256, .col_off = 0 }, // ksplit path (N <= 640, K >= 1024)
        .{ .n = 768, .k = 1024, .ldy = 768, .col_off = 0 }, // gemv path (N > 640)
        .{ .n = 256, .k = 1024, .ldy = 512, .col_off = 128 }, // ksplit with non-zero col_off and ldy > n
        .{ .n = 64, .k = 130, .ldy = 64, .col_off = 0 }, // fallback path (k % 8 != 0)
    };
    for (Cases, 0..) |cs, ci| {
        const xb = try dev.buffer(@as(usize, max_rows) * cs.k * 2, mtl.ResourceOptions.shared);
        defer xb.deinit();
        const wb = try dev.buffer(@as(usize, cs.n) * cs.k * 2, mtl.ResourceOptions.shared);
        defer wb.deinit();
        const y_ref_b = try dev.buffer(@as(usize, max_rows) * cs.ldy * 2, mtl.ResourceOptions.shared);
        defer y_ref_b.deinit();
        const y_bat_b = try dev.buffer(@as(usize, max_rows) * cs.ldy * 2, mtl.ResourceOptions.shared);
        defer y_bat_b.deinit();
        fillBf16(xb.slice(u16, @as(usize, max_rows) * cs.k), 0x100 + ci, 0.5);
        fillBf16(wb.slice(u16, @as(usize, cs.n) * cs.k), 0x200 + ci, 0.25);
        @memset(y_ref_b.slice(u16, @as(usize, max_rows) * cs.ldy), 0);
        const mat: exl3.Bf16Mat = .{ .weight = wb, .offset = 0, .n = cs.n, .k = cs.k };

        // Reference: rows = 1 executed independently for every row.
        const cb1 = q.commandBuffer();
        const e1 = cb1.compute(.serial);
        for (0..max_rows) |r| {
            try gpu.encodeBf16Mat(
                e1,
                mat,
                .{ .buffer = xb, .offset = r * cs.k * 2 },
                .{ .buffer = y_ref_b, .offset = r * cs.ldy * 2 },
                1,
                cs.ldy,
                cs.col_off,
                true,
            );
        }
        e1.end();
        cb1.commit();
        cb1.wait();
        try std.testing.expect(.completed == cb1.status());

        // Check row 0 against FP64 reference.
        const xs = xb.slice(u16, @as(usize, max_rows) * cs.k);
        const ws = wb.slice(u16, @as(usize, cs.n) * cs.k);
        const yref = y_ref_b.slice(u16, @as(usize, max_rows) * cs.ldy);
        for (0..@min(cs.n, 16)) |col| {
            var acc: f64 = 0.0;
            for (0..cs.k) |kk| acc += @as(f64, f32FromBf16(xs[kk])) * @as(f64, f32FromBf16(ws[col * cs.k + kk]));
            const got = f32FromBf16(yref[cs.col_off + col]);
            try std.testing.expect(std.math.isFinite(got));
            try std.testing.expect(@abs(@as(f64, got) - acc) <= @max(0.05, @abs(acc) * 0.02));
        }

        // Batched rows = 4, 8, 16, 17, 32 must be 0-ULP bit-identical to rows = 1.
        for ([_]u32{ 4, 8, 16, 17, 32 }) |rows| {
            @memset(y_bat_b.slice(u16, @as(usize, max_rows) * cs.ldy), 0);
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            try gpu.encodeBf16Mat(enc, mat, .{ .buffer = xb, .offset = 0 }, .{ .buffer = y_bat_b, .offset = 0 }, rows, cs.ldy, cs.col_off, true);
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(.completed == cb.status());
            const ybat = y_bat_b.slice(u16, @as(usize, rows) * cs.ldy);
            for (0..rows) |r| {
                for (0..cs.n) |col| {
                    const idx = r * cs.ldy + cs.col_off + col;
                    try std.testing.expectEqual(yref[idx], ybat[idx]);
                }
            }
        }
    }

    // Fused SwiGLU 0-ULP parity across rows = 1, 4, 8, 16, 17, 32.
    const sw_n: u32 = 256;
    const sw_k: u32 = 1024;
    const xb = try dev.buffer(@as(usize, max_rows) * sw_k * 2, mtl.ResourceOptions.shared);
    defer xb.deinit();
    const gb = try dev.buffer(@as(usize, sw_n) * sw_k * 2, mtl.ResourceOptions.shared);
    defer gb.deinit();
    const ub = try dev.buffer(@as(usize, sw_n) * sw_k * 2, mtl.ResourceOptions.shared);
    defer ub.deinit();
    const aref = try dev.buffer(@as(usize, max_rows) * sw_n * 2, mtl.ResourceOptions.shared);
    defer aref.deinit();
    const abat = try dev.buffer(@as(usize, max_rows) * sw_n * 2, mtl.ResourceOptions.shared);
    defer abat.deinit();
    fillBf16(xb.slice(u16, @as(usize, max_rows) * sw_k), 0x301, 0.4);
    fillBf16(gb.slice(u16, @as(usize, sw_n) * sw_k), 0x302, 0.2);
    fillBf16(ub.slice(u16, @as(usize, sw_n) * sw_k), 0x303, 0.2);
    const gm: exl3.Bf16Mat = .{ .weight = gb, .offset = 0, .n = sw_n, .k = sw_k };
    const um: exl3.Bf16Mat = .{ .weight = ub, .offset = 0, .n = sw_n, .k = sw_k };
    const cb1 = q.commandBuffer();
    const e1 = cb1.compute(.serial);
    for (0..max_rows) |r| {
        try gpu.encodeBf16GuSwiglu(e1, gm, um, .{ .buffer = xb, .offset = r * sw_k * 2 }, .{ .buffer = aref, .offset = r * sw_n * 2 }, 1, true);
    }
    e1.end();
    cb1.commit();
    cb1.wait();
    try std.testing.expect(.completed == cb1.status());
    const ref_s = aref.slice(u16, @as(usize, max_rows) * sw_n);
    for ([_]u32{ 4, 8, 16, 17, 32 }) |rows| {
        @memset(abat.slice(u16, @as(usize, max_rows) * sw_n), 0);
        const cb = q.commandBuffer();
        const enc = cb.compute(.serial);
        try gpu.encodeBf16GuSwiglu(enc, gm, um, .{ .buffer = xb, .offset = 0 }, .{ .buffer = abat, .offset = 0 }, rows, true);
        enc.end();
        cb.commit();
        cb.wait();
        try std.testing.expect(.completed == cb.status());
        try std.testing.expectEqualSlices(u16, ref_s[0 .. @as(usize, rows) * sw_n], abat.slice(u16, @as(usize, rows) * sw_n));
    }
    _ = a;
}

test "qwen27 exl3 GPU: routed EXL3 MoE maintains 0-ULP parity across rows = 1..20 (NAX and fallback)" {
    if (comptime !has_exl3) return error.SkipZigTest;
    const exl3 = @import("exl3.zig");
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const dev = mtl.Device.init() catch return error.SkipZigTest;
    defer dev.deinit();
    const a = std.testing.allocator;
    const c = synthMoeConfig();
    var gpu = try exl3.Gpu.init(dev, c);
    defer gpu.deinit();
    var frame = try Frame.init(dev, c, 32);
    defer frame.deinit();
    const q = try dev.queue();
    defer q.deinit();

    const max_rows: u32 = 20;
    const hidden = c.hidden;
    const inter = c.moe_intermediate;
    const experts = c.experts;

    // Build BF16 router, shared_gate, and shared expert weights.
    const r_buf = try dev.buffer(experts * hidden * 2, mtl.ResourceOptions.shared);
    defer r_buf.deinit();
    const sg_buf = try dev.buffer(hidden * 2, mtl.ResourceOptions.shared);
    defer sg_buf.deinit();
    const shg_buf = try dev.buffer(inter * hidden * 2, mtl.ResourceOptions.shared);
    defer shg_buf.deinit();
    const shu_buf = try dev.buffer(inter * hidden * 2, mtl.ResourceOptions.shared);
    defer shu_buf.deinit();
    const shd_buf = try dev.buffer(hidden * inter * 2, mtl.ResourceOptions.shared);
    defer shd_buf.deinit();
    fillBf16(r_buf.slice(u16, experts * hidden), 0x401, 0.35);
    fillBf16(sg_buf.slice(u16, hidden), 0x402, 0.35);
    fillBf16(shg_buf.slice(u16, inter * hidden), 0x403, 0.2);
    fillBf16(shu_buf.slice(u16, inter * hidden), 0x404, 0.2);
    fillBf16(shd_buf.slice(u16, hidden * inter), 0x405, 0.2);

    // Build synthetic 4.0 bpw (halves = 8) pair-repacked EXL3 expert slab.
    const k_tiles = hidden / 16;
    const n_tiles = inter / 16;
    const tile_b: usize = 128; // halves=8 -> 64 u16 -> 128 bytes per 16x16 tile
    const trellis_b = k_tiles * n_tiles * tile_b;
    const su_b = (hidden / 16) * 2;
    const sv_b = (inter / 16) * 2;
    const entry_b = exl3.align16(trellis_b) + exl3.align16(su_b) + exl3.align16(sv_b);
    const slab_b = experts * 3 * entry_b;
    const slab = try dev.buffer(slab_b, mtl.ResourceOptions.shared);
    defer slab.deinit();
    var prng = std.Random.DefaultPrng.init(0x55AA1234);
    prng.random().bytes(slab.contents()[0..slab_b]);

    const desc_b = experts * @sizeOf(exl3.ExpertDesc);
    const gd_buf = try dev.buffer(desc_b, mtl.ResourceOptions.shared);
    defer gd_buf.deinit();
    const ud_buf = try dev.buffer(desc_b, mtl.ResourceOptions.shared);
    defer ud_buf.deinit();
    const dd_buf = try dev.buffer(desc_b, mtl.ResourceOptions.shared);
    defer dd_buf.deinit();

    const xb = try dev.buffer(@as(usize, max_rows) * hidden * 2, mtl.ResourceOptions.shared);
    defer xb.deinit();
    const y_ref = try dev.buffer(@as(usize, max_rows) * hidden * 2, mtl.ResourceOptions.shared);
    defer y_ref.deinit();
    const y_bat = try dev.buffer(@as(usize, max_rows) * hidden * 2, mtl.ResourceOptions.shared);
    defer y_bat.deinit();
    fillBf16(xb.slice(u16, @as(usize, max_rows) * hidden), 0x601, 0.45);

    const Mode = struct { cb: u32, nax_cb: u8 };
    const modes = [_]Mode{
        .{ .cb = 2, .nax_cb = 2 }, // mul1 4.0 bpw Metal 4 NAX (or fallback on non-NAX chips)
        .{ .cb = 1, .nax_cb = 1 }, // mcg 4.0 bpw Metal 4 NAX
        .{ .cb = 2, .nax_cb = 0 }, // forced Metal 3 fallback path
    };
    const dg = try a.alloc(exl3.ExpertDesc, experts);
    defer a.free(dg);
    const du = try a.alloc(exl3.ExpertDesc, experts);
    defer a.free(du);
    const dd = try a.alloc(exl3.ExpertDesc, experts);
    defer a.free(dd);

    for (modes) |mode| {
        const base_addr = slab.gpuAddress();
        var off: usize = 0;
        for (0..experts) |e| {
            for ([_]*exl3.ExpertDesc{ &dg[e], &du[e], &dd[e] }) |dst| {
                const toff = off;
                off = exl3.align16(toff + trellis_b);
                const uoff = off;
                off = exl3.align16(uoff + su_b);
                const voff = off;
                off = exl3.align16(voff + sv_b);
                dst.* = .{
                    .trellis = base_addr + toff,
                    .su = base_addr + uoff,
                    .sv = base_addr + voff,
                    .tile_k_stride = @as(u64, tile_b * 2),
                    .tile_n_stride = @as(u64, k_tiles * tile_b * 2),
                    .halves = 8,
                    .codebook = mode.cb,
                    .su_signs = 1,
                    .sv_signs = 1,
                    .reserved = 1,
                };
            }
        }
        @memcpy(gd_buf.contents()[0..desc_b], std.mem.sliceAsBytes(dg));
        @memcpy(ud_buf.contents()[0..desc_b], std.mem.sliceAsBytes(du));
        @memcpy(dd_buf.contents()[0..desc_b], std.mem.sliceAsBytes(dd));

        const emo: exl3.Exl3Moe = .{
            .router = .{ .weight = r_buf, .offset = 0, .n = @intCast(experts), .k = @intCast(hidden) },
            .shared_gate = .{ .weight = sg_buf, .offset = 0, .n = 1, .k = @intCast(hidden) },
            .shared_g = .{ .weight = shg_buf, .offset = 0, .n = @intCast(inter), .k = @intCast(hidden) },
            .shared_u = .{ .weight = shu_buf, .offset = 0, .n = @intCast(inter), .k = @intCast(hidden) },
            .shared_down = .{ .weight = shd_buf, .offset = 0, .n = @intCast(hidden), .k = @intCast(inter) },
            .shared_affine = false,
            .slab = slab,
            .gate_desc = gd_buf,
            .up_desc = ud_buf,
            .down_desc = dd_buf,
            .nax_cb = mode.nax_cb,
        };

        // Reference: rows = 1 executed independently for every row 0..max_rows-1.
        @memset(y_ref.slice(u16, @as(usize, max_rows) * hidden), 0);
        const cb1 = q.commandBuffer();
        const e1 = cb1.compute(.serial);
        for (0..max_rows) |r| {
            const roff = r * hidden * 2;
            try gpu.encodeMoe(
                null,
                e1,
                c,
                &emo,
                &frame,
                .{ .buffer = xb, .offset = roff },
                .{ .buffer = y_ref, .offset = roff },
                frame.get(.mixed),
                1,
            );
        }
        e1.end();
        cb1.commit();
        cb1.wait();
        try std.testing.expect(.completed == cb1.status());

        // Confirm finite non-zero output.
        const ref_slice = y_ref.slice(u16, @as(usize, max_rows) * hidden);
        var nonzero: usize = 0;
        for (ref_slice) |bits| {
            const v = f32FromBf16(bits);
            try std.testing.expect(std.math.isFinite(v));
            if (v != 0.0) nonzero += 1;
        }
        try std.testing.expect(nonzero > ref_slice.len / 2);

        // Batched rows = 2, 4, 8, 16, 17, 20 must be 0-ULP bit-identical to rows = 1.
        for ([_]u32{ 2, 4, 8, 16, 17, 20 }) |rows| {
            @memset(y_bat.slice(u16, @as(usize, max_rows) * hidden), 0);
            const cb = q.commandBuffer();
            const enc = cb.compute(.serial);
            try gpu.encodeMoe(
                null,
                enc,
                c,
                &emo,
                &frame,
                .{ .buffer = xb, .offset = 0 },
                .{ .buffer = y_bat, .offset = 0 },
                frame.get(.mixed),
                rows,
            );
            enc.end();
            cb.commit();
            cb.wait();
            try std.testing.expect(.completed == cb.status());
            try std.testing.expectEqualSlices(u16, ref_slice[0 .. @as(usize, rows) * hidden], y_bat.slice(u16, @as(usize, rows) * hidden));
        }

        // Verify shared_affine prompt-tail offset (non-zero shared_out offset matches offset 0).
        if (mode.nax_cb == 2) {
            const sh_buf = try dev.buffer(6 * hidden * 2, mtl.ResourceOptions.shared);
            defer sh_buf.deinit();
            const sh_s = sh_buf.slice(u16, 6 * hidden);
            fillBf16(sh_s[0 .. 2 * hidden], 0x777, 0.3);
            @memcpy(sh_s[4 * hidden .. 6 * hidden], sh_s[0 .. 2 * hidden]);
            var emo_aff = emo;
            emo_aff.shared_affine = true;
            emo_aff.shared_g = null;
            emo_aff.shared_u = null;
            emo_aff.shared_down = null;

            const cb_a = q.commandBuffer();
            const enc_a = cb_a.compute(.serial);
            try gpu.encodeMoe(null, enc_a, c, &emo_aff, &frame, .{ .buffer = xb, .offset = 0 }, .{ .buffer = y_ref, .offset = 0 }, .{ .buffer = sh_buf, .offset = 0 }, 2);
            try gpu.encodeMoe(null, enc_a, c, &emo_aff, &frame, .{ .buffer = xb, .offset = 0 }, .{ .buffer = y_bat, .offset = 0 }, .{ .buffer = sh_buf, .offset = 4 * hidden * 2 }, 2);
            enc_a.end();
            cb_a.commit();
            cb_a.wait();
            try std.testing.expect(.completed == cb_a.status());
            try std.testing.expectEqualSlices(u16, y_ref.slice(u16, 2 * hidden), y_bat.slice(u16, 2 * hidden));
        }
    }
}
