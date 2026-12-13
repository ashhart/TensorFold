//! Bit-exact scalar INT8 reference tests for EXL3 W4A8 kernels (dense, denseGroup, moeDown, moe_exl3.runW4A8).

const std = @import("std");
const core = @import("core");
const rig = @import("rig.zig");
const h = @import("exl3_prefill.zig");
const pre = @import("../launches/exl3_prefill.zig");
const w4a8 = @import("../launches/exl3_w4a8.zig");
const exl3_launch = @import("../launches/exl3.zig");
const Routed = @import("../moe.zig").Routed;
const fmt = core.exl3_format;

const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;

const k_had_scale: f32 = 0.08838834764831845;
const k_mul1_scale: f32 = 0.00676727294921875;
const k_mul1_bias: f32 = -10.3828125;
const k_w8_scale: f32 = 4.0 * k_mul1_scale;
const k_w8_bias: f32 = 1024.0 * k_mul1_scale + k_mul1_bias - 0.5 * k_mul1_scale;

fn bf16Bits(v: f32) u16 {
    if (std.math.isNan(v)) return 0x7fc0;
    const u: u32 = @bitCast(v);
    return @truncate((u +% (((u >> 16) & 1) +% 0x7fff)) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Exact 7-stage radix-2 FWHT matching `exl3_common.hpp::fwht128`.
fn fwht128F32(v: *[128]f32) void {
    var i: usize = 0;
    while (i < 128) : (i += 4) {
        const a = v[i] + v[i + 1];
        const b = v[i] - v[i + 1];
        const c = v[i + 2] + v[i + 3];
        const d = v[i + 2] - v[i + 3];
        v[i] = a + c;
        v[i + 1] = b + d;
        v[i + 2] = a - c;
        v[i + 3] = b - d;
    }
    var stride: usize = 4;
    while (stride < 128) : (stride <<= 1) {
        var base: usize = 0;
        while (base < 128) : (base += stride * 2) {
            for (0..stride) |j| {
                const x = v[base + j];
                const y = v[base + stride + j];
                v[base + j] = x + y;
                v[base + stride + j] = x - y;
            }
        }
    }
}

/// Scalar EXL3 mul1 trellis unpack to uint8 [0..255]: q = (bytesum(state * 0x83DCD12D) + 2) >> 2.
fn unpackMul1U8(w: fmt.Width, trellis: []const i16, k: usize, n: usize, out: []u8) void {
    var placement: [256]fmt.Placement = undefined;
    fmt.tilePlacement(&placement);
    const words = w.tileWords();
    const tiles_k = k / 16;
    const tiles_n = n / 16;
    for (0..tiles_k) |tk| {
        for (0..tiles_n) |tn| {
            const tile = trellis[(tk * tiles_n + tn) * words ..][0..words];
            var states: [256]u32 = undefined;
            fmt.tileStates(w, tile, &states);
            for (0..256) |p| {
                const x: u32 = states[p] *% fmt.Mul1Mul;
                const bsum: u32 = (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + ((x >> 24) & 0xff);
                out[(tk * 16 + placement[p].row) * n + tn * 16 + placement[p].col] = @intCast((bsum + 2) >> 2);
            }
        }
    }
}

/// Pure scalar INT8 reference GEMM (per-token): exact i32 dot + FMA dequant + fwht128 + svh scale.
fn scalarInt8Gemm(
    xq: []const i8,
    x_scale: []const f32,
    x_sum: []const f32,
    w_u8: []const u8,
    svh: []const u16,
    rows: usize,
    k: usize,
    n: usize,
    out_f32: []f32,
) void {
    for (0..rows) |r| {
        const sc: f32 = k_w8_scale * x_scale[r];
        const sm: f32 = k_w8_bias * x_sum[r];
        for (0..n / 128) |nb| {
            var blk: [128]f32 = undefined;
            for (0..128) |c| {
                const col = nb * 128 + c;
                var dot: i32 = 0;
                for (0..k) |kk| dot += @as(i32, xq[r * k + kk]) * @as(i32, w_u8[kk * n + col]);
                blk[c] = @mulAdd(f32, sc, @floatFromInt(dot), sm);
            }
            fwht128F32(&blk);
            for (0..128) |c| {
                const col = nb * 128 + c;
                const sv: f32 = @floatCast(@as(f16, @bitCast(svh[col])));
                out_f32[r * n + col] = (blk[c] * k_had_scale) * sv;
            }
        }
    }
}

fn expectF32BitExact(ref: []const f32, got: []const f32) !void {
    try std.testing.expectEqual(ref.len, got.len);
    for (ref, got, 0..) |a, b, i| {
        const ua: u32 = @bitCast(a);
        const ub: u32 = @bitCast(b);
        if (ua != ub) {
            std.debug.print("  BIT MISMATCH at idx={d}: ref={d} (0x{x:0>8}) got={d} (0x{x:0>8})\n", .{ i, a, ua, b, ub });
            return error.TestExpectedEqual;
        }
    }
}

test "exl3 w4a8 dense, denseGroup, and moeDown match scalar INT8 reference bit-for-bit across all widths" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0xE3C1 };
    const rows: usize = 277; // exercises >256 tail slice on BM=256 dense and >128 on BM=128 MoE
    const k: usize = 256;
    const n: usize = 256;

    const x = try h.randomBf16(&rng, rows * k);
    defer gpa.free(x);
    const suh = try h.randomHalves(&rng, k);
    defer gpa.free(suh);
    const svh = try h.randomHalves(&rng, n);
    defer gpa.free(svh);
    const svh2 = try h.randomHalves(&rng, n);
    defer gpa.free(svh2);
    var dx = try t.upload(x);
    defer dx.free();
    var dsuh = try t.upload(suh);
    defer dsuh.free();
    var dsvh = try t.upload(svh);
    defer dsvh.free();
    var dsvh2 = try t.upload(svh2);
    defer dsvh2.free();

    var dxq = try t.alloc(rows * k);
    defer dxq.free();
    var dxsc = try t.alloc(rows * 4);
    defer dxsc.free();
    var dxsm = try t.alloc(rows * 4);
    defer dxsm.free();
    var dy_f32 = try t.alloc(rows * n * 4);
    defer dy_f32.free();
    var dy_bf16 = try t.alloc(rows * n * 2);
    defer dy_bf16.free();
    var dy2_bf16 = try t.alloc(rows * n * 2);
    defer dy2_bf16.free();

    _ = try w4a8.rotInGroupSubMs(&t.on, .{
        .x = at(dx),
        .x_kind = 2,
        .suh = .{ at(dsuh), 0, 0, 0 },
        .xq = .{ at(dxq), 0, 0, 0 },
        .x_scale = .{ at(dxsc), 0, 0, 0 },
        .x_sum = .{ at(dxsm), 0, 0, 0 },
        .count = 1,
        .m = rows,
        .k = k,
        .m0 = 0,
    }, t.stream.handle);
    try t.stream.synchronize();

    const xq_h = try rig.download(i8, dxq);
    defer gpa.free(xq_h);
    const xsc_h = try rig.download(f32, dxsc);
    defer gpa.free(xsc_h);
    const xsm_h = try rig.download(f32, dxsm);
    defer gpa.free(xsm_h);

    const w_u8 = try gpa.alloc(u8, k * n);
    defer gpa.free(w_u8);
    const ref_f32 = try gpa.alloc(f32, rows * n);
    defer gpa.free(ref_f32);
    const ref_bf16 = try gpa.alloc(u16, rows * n);
    defer gpa.free(ref_bf16);

    // 1. All 6 EXL3 widths: w4a8.dense (f32 and bf16) bit-for-bit vs scalar INT8 reference.
    for (w4a8.widths) |halves| {
        const w = fmt.Width{ .halves = @intCast(halves) };
        const tr = try h.randomTrellis(&rng, w, k, n);
        defer gpa.free(tr);
        unpackMul1U8(w, tr, k, n, w_u8);
        scalarInt8Gemm(xq_h, xsc_h, xsm_h, w_u8, svh, rows, k, n, ref_f32);
        for (ref_f32, ref_bf16) |v, *b| b.* = bf16Bits(v);

        var dt = try t.upload(tr);
        defer dt.free();
        const st = h.stridesOf(w, k, n, false);
        _ = try w4a8.denseSubMs(&t.on, halves, .{
            .mat = .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_f32), .y_kind = 0, .n = n },
            .m = rows,
            .k = k,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        }, t.stream.handle);
        _ = try w4a8.denseSubMs(&t.on, halves, .{
            .mat = .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dt), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_bf16), .y_kind = 2, .n = n },
            .m = rows,
            .k = k,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        }, t.stream.handle);
        try t.stream.synchronize();

        const got_f32 = try rig.download(f32, dy_f32);
        defer gpa.free(got_f32);
        const got_bf16 = try rig.download(u16, dy_bf16);
        defer gpa.free(got_bf16);
        try expectF32BitExact(ref_f32, got_f32);
        try std.testing.expectEqualSlices(u16, ref_bf16, got_bf16);
        std.debug.print("  [W4A8 dense k2={d}] 100% BIT-EXACT vs scalar INT8 ref ({d} f32 + bf16 elems)\n", .{ halves, rows * n });
    }

    // 2. w4a8.denseGroup (2 matrices at 6.0 bpw) bit-for-bit vs scalar INT8 reference.
    {
        const halves: u32 = 12;
        const w = fmt.Width{ .halves = halves };
        const tr1 = try h.randomTrellis(&rng, w, k, n);
        defer gpa.free(tr1);
        const tr2 = try h.randomTrellis(&rng, w, k, n);
        defer gpa.free(tr2);
        var dt1 = try t.upload(tr1);
        defer dt1.free();
        var dt2 = try t.upload(tr2);
        defer dt2.free();
        const st = h.stridesOf(w, k, n, false);
        _ = try w4a8.denseGroupSubMs(&t.on, halves, .{
            .mats = .{
                .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dt1), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh), .y = at(dy_bf16), .y_kind = 2, .n = n },
                .{ .xq = at(dxq), .x_scale = at(dxsc), .x_sum = at(dxsm), .t = at(dt2), .stride_k = st[0], .stride_nb = st[1], .svh = at(dsvh2), .y = at(dy2_bf16), .y_kind = 2, .n = n },
                undefined,
                undefined,
            },
            .count = 2,
            .m = rows,
            .k = k,
            .m0 = 0,
            .m_count = rows,
            .nb0 = 0,
        }, t.stream.handle);
        try t.stream.synchronize();
        const g1 = try rig.download(u16, dy_bf16);
        defer gpa.free(g1);
        const g2 = try rig.download(u16, dy2_bf16);
        defer gpa.free(g2);

        unpackMul1U8(w, tr1, k, n, w_u8);
        scalarInt8Gemm(xq_h, xsc_h, xsm_h, w_u8, svh, rows, k, n, ref_f32);
        for (ref_f32, ref_bf16) |v, *b| b.* = bf16Bits(v);
        try std.testing.expectEqualSlices(u16, ref_bf16, g1);

        unpackMul1U8(w, tr2, k, n, w_u8);
        scalarInt8Gemm(xq_h, xsc_h, xsm_h, w_u8, svh2, rows, k, n, ref_f32);
        for (ref_f32, ref_bf16) |v, *b| b.* = bf16Bits(v);
        try std.testing.expectEqualSlices(u16, ref_bf16, g2);
        std.debug.print("  [W4A8 denseGroup k2=12] 100% BIT-EXACT vs scalar INT8 ref\n", .{});
    }

    // 3. w4a8.moeDown (4 experts, 4.0 & 5.0 bpw, non-trivial routing) bit-for-bit vs scalar INT8 reference.
    for ([_]u16{ 8, 10 }) |halves| {
        const experts: usize = 4;
        const pairs: usize = 173;
        const w = fmt.Width{ .halves = halves };
        const e_words = (k / 16) * (n / 16) * w.tileWords();
        const td = try gpa.alloc(i16, experts * e_words);
        defer gpa.free(td);
        for (td) |*v| v.* = @bitCast(@as(u16, @truncate(rng.next())));
        const svh_e = try h.randomHalves(&rng, experts * n);
        defer gpa.free(svh_e);
        const pick = try gpa.alloc(i32, pairs);
        defer gpa.free(pick);
        for (pick, 0..) |*p, idx| p.* = @intCast((rng.next() + idx) % experts);
        const xd_q = try gpa.alloc(i8, pairs * k);
        defer gpa.free(xd_q);
        for (xd_q) |*q| q.* = @as(i8, @intCast(@as(i32, @intCast(rng.next() % 255)) - 127));
        const xd_sc = try gpa.alloc(f32, pairs);
        defer gpa.free(xd_sc);
        const xd_sm = try gpa.alloc(f32, pairs);
        defer gpa.free(xd_sm);
        for (0..pairs) |r| {
            xd_sc[r] = (@abs(rng.unit()) + 0.05) * 0.02;
            var s: i32 = 0;
            for (0..k) |kk| s += xd_q[r * k + kk];
            xd_sm[r] = xd_sc[r] * @as(f32, @floatFromInt(s));
        }

        const cap = pre.moeCapacity(pairs, experts, w4a8.moe_tile);
        var dpick = try t.upload(pick);
        defer dpick.free();
        var dtd = try t.upload(td);
        defer dtd.free();
        var dsvhe = try t.upload(svh_e);
        defer dsvhe.free();
        var dxdq = try t.upload(xd_q);
        defer dxdq.free();
        var dxdsc = try t.upload(xd_sc);
        defer dxdsc.free();
        var dxdsm = try t.upload(xd_sm);
        defer dxdsm.free();
        var dscr = try t.alloc(w4a8.routeScratchBytes(experts));
        defer dscr.free();
        var dmem = try t.alloc(pairs * 4);
        defer dmem.free();
        var ditm = try t.alloc(cap * 3 * 4);
        defer ditm.free();
        var dicnt = try t.alloc(4);
        defer dicnt.free();
        var dy_moe = try t.alloc(pairs * n * 4);
        defer dy_moe.free();

        try w4a8.moeRouteFast(&t.on, at(dpick), pairs, experts, w4a8.moe_tile, at(dscr), at(dmem), at(ditm), at(dicnt), cap, t.stream.handle);
        const st = exl3_launch.stored(0, halves, n);
        const se = exl3_launch.expertWords(halves, k, n);
        _ = try w4a8.moeDownSubMs(&t.on, halves, .{
            .xd_q = at(dxdq),
            .xd_scale = at(dxdsc),
            .xd_sum = at(dxdsm),
            .td_base = at(dtd),
            .td_ptrs = 0,
            .stride_e = @intCast(se),
            .stride_k = @intCast(st.stride_k),
            .stride_nb = @intCast(st.stride_nb),
            .items = at(ditm),
            .item_count = at(dicnt),
            .members = at(dmem),
            .svh_d = at(dsvhe),
            .y = at(dy_moe),
            .y_kind = 0,
            .k = k,
            .d = n,
            .item_start = 0,
        }, cap, pairs, t.stream.handle);
        try t.stream.synchronize();

        const mem_h = try rig.download(i32, dmem);
        defer gpa.free(mem_h);
        const itm_h = try rig.download(i32, ditm);
        defer gpa.free(itm_h);
        const icnt_h = try rig.download(i32, dicnt);
        defer gpa.free(icnt_h);
        const got_moe = try rig.download(f32, dy_moe);
        defer gpa.free(got_moe);

        const ref_moe = try gpa.alloc(f32, pairs * n);
        defer gpa.free(ref_moe);
        const row_buf = try gpa.alloc(f32, n);
        defer gpa.free(row_buf);
        for (0..@intCast(icnt_h[0])) |it| {
            const e: usize = @intCast(itm_h[3 * it]);
            const first: usize = @intCast(itm_h[3 * it + 1]);
            const cnt: usize = @intCast(itm_h[3 * it + 2]);
            unpackMul1U8(w, td[e * e_words ..][0..e_words], k, n, w_u8);
            for (0..cnt) |r| {
                const slot: usize = first + r;
                const dst: usize = @intCast(mem_h[slot]);
                scalarInt8Gemm(xd_q[slot * k ..][0..k], xd_sc[slot..][0..1], xd_sm[slot..][0..1], w_u8, svh_e[e * n ..][0..n], 1, k, n, row_buf);
                @memcpy(ref_moe[dst * n ..][0..n], row_buf);
            }
        }
        try expectF32BitExact(ref_moe, got_moe);
        std.debug.print("  [W4A8 moeDown k2={d} E=4] 100% BIT-EXACT vs scalar INT8 ref ({d} f32 elems)\n", .{ halves, pairs * n });
    }
}
