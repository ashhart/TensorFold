//! Ozaki-II V2 dense S=6/7/8 + batch + universal rows=1..1024 exact-rounded MoE qualification proofs.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("ozaki_ref.zig");
const sup = @import("metal_dsv41_exl3_ozaki_moe_support.zig");

const c = contract.spec;
const x3 = tf.exl3_projection;
const oz = tf.exl3_ozaki;
const xm = tf.exl3_ozaki_moe;
const lane = tf.dsv41_metal.exl3_lane;
const oml = lane.ozaki_moe_lane;

const Ref = @FieldType(lane.Wave, "in");
const XeRef = @FieldType(lane.ExpertTables, "gate");

fn view(r: rig_.Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn gRef(r: rig_.Ref) Ref {
    return .{ .buf = r.buf, .off = r.off };
}

fn xeRef(r: rig_.Ref) XeRef {
    return .{ .buf = r.buf, .off = r.off };
}

fn offRef(r: rig_.Ref, bytes: usize) rig_.Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

fn eqBytes(got: []const u8, want: []const u8, elem_bytes: usize, label: []const u8) !void {
    try std.testing.expectEqual(want.len, got.len);
    const n = got.len / elem_bytes;
    for (0..n) |i| {
        if (elem_bytes == 4) {
            const g32 = std.mem.readInt(u32, got[4 * i ..][0..4], .little);
            const w32 = std.mem.readInt(u32, want[4 * i ..][0..4], .little);
            const gn = (g32 & 0x7F800000) == 0x7F800000 and (g32 & 0x7FFFFF) != 0;
            const wn = (w32 & 0x7F800000) == 0x7F800000 and (w32 & 0x7FFFFF) != 0;
            if (gn and wn) continue;
            if (g32 != w32) {
                std.debug.print("MISMATCH {s} f32 idx={d} got=0x{x} want=0x{x}\n", .{ label, i, g32, w32 });
                return error.TestExpectedEqual;
            }
        } else {
            const g16 = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
            const w16 = std.mem.readInt(u16, want[2 * i ..][0..2], .little);
            const gn = (g16 & 0x7F80) == 0x7F80 and (g16 & 0x7F) != 0;
            const wn = (w16 & 0x7F80) == 0x7F80 and (w16 & 0x7F) != 0;
            if (gn and wn) continue;
            if (g16 != w16) {
                std.debug.print("MISMATCH {s} bf16 idx={d} got=0x{x} want=0x{x}\n", .{ label, i, g16, w16 });
                return error.TestExpectedEqual;
            }
        }
    }
}

fn fillSpecialRows(x: []u16, k: usize, rng: std.Random) void {
    const rows = x.len / k;
    for (0..rows) |r| {
        const row = x[r * k ..][0..k];
        switch (r % 8) {
            0 => for (row) |*v| {
                v.* = c.toBf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -8, 8))) * 0.125);
            },
            // Cancellation witness (exact cancellation where plain FMA drifts)
            1 => for (row, 0..) |*v, i| {
                v.* = c.toBf16(if ((i & 1) == 0) 64.0 else -64.0 + 0.0625);
            },
            // Nonzero-lane lossy_coords > 0 witness (lane 0 clean in block 1, lane 19 lossy)
            2 => {
                @memset(row, 0);
                var blk: usize = 0;
                while (blk + 128 <= k) : (blk += 128) {
                    row[blk + 0] = c.toBf16(0.00048828125);
                    row[blk + 2] = c.toBf16(32768.0);
                    row[blk + 3] = c.toBf16(-32768.0);
                    row[blk + 19] = c.toBf16(-0.00048828125);
                }
            },
            // -0.0 row
            3 => @memset(row, 0x8000),
            // qNaN + sNaN + +/-Inf rows (must not leak to clean rows)
            4 => {
                @memset(row, c.toBf16(0.25));
                row[19] = 0x7FC0;
            },
            5 => {
                @memset(row, c.toBf16(0.25));
                row[7] = 0x7F81;
            },
            6 => {
                @memset(row, c.toBf16(0.25));
                row[3] = 0x7F80;
                row[4] = 0xFF80;
            },
            else => for (row, 0..) |*v, i| {
                v.* = c.toBf16(@as(f32, @floatFromInt(@as(i32, @intCast((r * 13 + i * 7) % 17)) - 8)) * 0.25);
            },
        }
    }
}

fn makeDenseMat(a: std.mem.Allocator, rig: *rig_.Rig, rng: std.Random, k: usize, n: usize, halves: u16, unaligned2: bool) !struct { m: x3.Matrix, w_h: []f16, su_h: []u16, sv_h: []u16 } {
    const w = x3.format.Width{ .halves = halves };
    const tb = w.tileWords() * 2;
    const tr_h = try a.alloc(i16, (k / 16) * (n / 16) * w.tileWords());
    defer a.free(tr_h);
    for (tr_h) |*v| v.* = rng.int(i16);
    const w_h = try a.alloc(f16, k * n);
    errdefer a.free(w_h);
    x3.format.unpack(w, .mul1, tr_h, k / 16, n / 16, w_h);
    const su_h = try a.alloc(u16, k);
    errdefer a.free(su_h);
    const sv_h = try a.alloc(u16, n);
    errdefer a.free(sv_h);
    for (su_h) |*v| v.* = if (rng.boolean()) 0x3C00 else 0xBC00;
    for (sv_h) |*v| v.* = if (rng.boolean()) 0x3C00 else 0xBC00;
    const tr_bytes = std.mem.sliceAsBytes(tr_h);
    const tr_raw = try rig.scratch(tr_bytes.len + 4);
    const tr = if (unaligned2) offRef(tr_raw, 2) else tr_raw;
    @memcpy(rig.bytes(tr, tr_bytes.len), tr_bytes);
    const su_r = try rig.input(std.mem.sliceAsBytes(su_h));
    const sv_r = try rig.input(std.mem.sliceAsBytes(sv_h));
    return .{
        .m = .{
            .trellis = view(tr),
            .suh = view(su_r),
            .svh = view(sv_r),
            .k = k,
            .n = n,
            .width = w,
            .codebook = .mul1,
            .tile_k_stride = (n / 16) * tb,
            .tile_n_stride = tb,
        },
        .w_h = w_h,
        .su_h = su_h,
        .sv_h = sv_h,
    };
}

fn denseOracle(a: std.mem.Allocator, rows: usize, k: usize, n: usize, x_h: []const u16, su_h: []const u16, sv_h: []const u16, w_h: []const f16, f32_out: bool) ![]u8 {
    const xr = try ref.rotInHalf(a, rows, k, x_h, su_h, false);
    defer a.free(xr);
    const sums = try a.alloc(f32, rows * n);
    defer a.free(sums);
    for (0..rows) |r| {
        var nf = false;
        for (xr[r * k ..][0..k]) |hv| if (!std.math.isFinite(@as(f32, @floatCast(hv)))) {
            nf = true;
            break;
        };
        if (nf) ref.nonFiniteSumsF32(1, k, n, xr[r * k ..][0..k], w_h, sums[r * n ..][0..n]) else try ref.exactSumsF32(a, 1, k, n, xr[r * k ..][0..k], w_h, sums[r * n ..][0..n]);
    }
    const out = try a.alloc(u8, rows * n * @as(usize, if (f32_out) 4 else 2));
    ref.finalExact(rows, n, sums, sv_h, false, null, f32_out, out);
    return out;
}

test "ozaki qual: V2 dense S=6/7/8 transitions and batched wo_a exact parity" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return;
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try lane.Pipes.loadWith(device, .{ .prefill_ozaki = true, .fast_moe = true });
    defer pipes.deinit();
    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x5632_d345);
    const rng = prng.random();

    const K: usize = 256;
    const N: usize = 256;
    const R: usize = 64;
    const dm = try makeDenseMat(a, &rig, rng, K, N, 10, false);
    defer {
        a.free(dm.w_h);
        a.free(dm.su_h);
        a.free(dm.sv_h);
    }
    const x_h = try a.alloc(u16, R * K);
    defer a.free(x_h);
    // Craft rows hitting S=6, S=7, S=8, and lossy (>30b) in one 64-row launch.
    for (0..R) |r| {
        const row = x_h[r * K ..][0..K];
        switch (r % 4) {
            0 => for (row) |*v| {
                v.* = c.toBf16(0.25);
            }, // S=6
            1 => {
                @memset(row, c.toBf16(0.0625));
                row[0] = c.toBf16(512.0);
                row[1] = c.toBf16(1.0 / 32.0);
            }, // S=7
            2 => {
                @memset(row, 0);
                row[0] = c.toBf16(4096.0);
                row[1] = c.toBf16(1.0 / 4096.0);
            }, // S=8
            else => {
                @memset(row, 0);
                row[0] = c.toBf16(0.00048828125);
                row[2] = c.toBf16(32768.0);
                row[3] = c.toBf16(-32768.0);
                row[19] = c.toBf16(-0.00048828125);
            }, // lossy -> zero-sync fixup
        }
    }
    const x_r = try rig.input(std.mem.sliceAsBytes(x_h));
    const sc = try rig.scratch(2 * 1024 * 1024);
    const y_dense = try rig.output(R * N * 2);
    const y_r1 = try rig.output(R * N * 2);
    const pass = rig.begin();
    try lane.proj(&pipes, pass.e, dm.m, gRef(x_r), gRef(y_dense), R, false, gRef(sc));
    for (0..R) |r| {
        try lane.proj(&pipes, pass.e, dm.m, gRef(offRef(x_r, r * K * 2)), gRef(offRef(y_r1, r * N * 2)), 1, false, gRef(sc));
    }
    try rig.finish(pass);
    const want = try denseOracle(a, R, K, N, x_h, dm.su_h, dm.sv_h, dm.w_h, false);
    defer a.free(want);
    try eqBytes(rig.bytes(y_dense, R * N * 2), want, 2, "V2 S=6/7/8/lossy dense vs oracle");
    try eqBytes(rig.bytes(y_dense, R * N * 2), rig.bytes(y_r1, R * N * 2), 2, "V2 S=6/7/8/lossy dense vs r=1");

    // Batched wo_a (8 matrices, rows = 64, h10 & h12, bf16 & f32, with lossy row in batch).
    for ([_]u16{ 10, 12 }) |halves| for ([_]bool{ false, true }) |f32_out| {
        const ob: usize = if (f32_out) 4 else 2;
        var mats: [8]x3.Matrix = undefined;
        var ins: [8]Ref = undefined;
        var outs: [8]Ref = undefined;
        var out_refs: [8]rig_.Ref = undefined;
        var ws: [8][]f16 = undefined;
        var sus: [8][]u16 = undefined;
        var svs: [8][]u16 = undefined;
        defer for (0..8) |bi| {
            a.free(ws[bi]);
            a.free(sus[bi]);
            a.free(svs[bi]);
        };
        for (0..8) |bi| {
            const m = try makeDenseMat(a, &rig, rng, K, N, halves, f32_out);
            mats[bi] = m.m;
            ws[bi] = m.w_h;
            sus[bi] = m.su_h;
            svs[bi] = m.sv_h;
            ins[bi] = gRef(x_r);
            out_refs[bi] = try rig.output(R * N * ob);
            outs[bi] = gRef(out_refs[bi]);
        }
        const pb = rig.begin();
        try std.testing.expect(try lane.projBatch(&pipes, pb.e, &mats, &ins, &outs, R, f32_out));
        try rig.finish(pb);
        for (0..8) |bi| {
            const wb = try denseOracle(a, R, K, N, x_h, sus[bi], svs[bi], ws[bi], f32_out);
            defer a.free(wb);
            try eqBytes(rig.bytes(out_refs[bi], R * N * ob), wb, ob, "V2 batch wo_a vs oracle");
        }
    };
}

const MoeFixture = struct {
    gate: sup.ExpPack = .{},
    up: sup.ExpPack = .{},
    down: sup.ExpPack = .{},
    tables: lane.ExpertTables = undefined,

    fn build(f: *MoeFixture, a: std.mem.Allocator, rig: *rig_.Rig, rng: std.Random, k: usize, n: usize, halves: u16, unaligned2: bool, wide_sv: bool) !void {
        const tile_words = (x3.format.Width{ .halves = halves }).tileWords();
        for ([_]struct { ep: *sup.ExpPack, ek: usize, en: usize, wsv: bool }{
            .{ .ep = &f.gate, .ek = k, .en = n, .wsv = false },
            .{ .ep = &f.up, .ek = k, .en = n, .wsv = wide_sv },
            .{ .ep = &f.down, .ek = n, .en = k, .wsv = false },
        }) |spec_e| {
            const ep = spec_e.ep;
            ep.free(a);
            ep.has_res = false;
            const tw = (spec_e.ek / 16) * (spec_e.en / 16) * tile_words;
            var dlist: [sup.n_exp]x3.ExpertDescriptor = undefined;
            for (0..sup.n_exp) |e| {
                ep.words[e] = try a.alloc(i16, tw);
                for (ep.words[e]) |*w| w.* = @bitCast(rng.int(u16));
                ep.suh[e] = try a.alloc(u16, spec_e.ek);
                ep.svh[e] = try a.alloc(u16, spec_e.en);
                for (ep.suh[e]) |*sv| sv.* = if (rng.boolean()) 0x3C00 else 0xBC00;
                for (ep.svh[e], 0..) |*sv, idx| sv.* = if (spec_e.wsv) (if (idx < 128) @as(u16, 0x4800) else @as(u16, 0x0001)) else if (rng.boolean()) 0x3C00 else 0xBC00;
                const tr_b = std.mem.sliceAsBytes(ep.words[e]);
                const tr_raw = try rig.scratch(tr_b.len + 4);
                const tr_r = if (unaligned2) offRef(tr_raw, 2) else tr_raw;
                @memcpy(rig.bytes(tr_r, tr_b.len), tr_b);
                const su_r = try rig.input(std.mem.sliceAsBytes(ep.suh[e]));
                const sv_r = try rig.input(std.mem.sliceAsBytes(ep.svh[e]));
                ep.res_bufs[e * 3 + 0] = tr_r.buf;
                ep.res_bufs[e * 3 + 1] = su_r.buf;
                ep.res_bufs[e * 3 + 2] = sv_r.buf;
                dlist[e] = .{
                    .trellis = tr_r.buf.gpuAddress() + tr_r.off,
                    .suh = su_r.buf.gpuAddress() + su_r.off,
                    .svh = sv_r.buf.gpuAddress() + sv_r.off,
                    .bias = sv_r.buf.gpuAddress() + sv_r.off,
                    .tile_k_stride = @as(u64, spec_e.en / 16) * tile_words * 2,
                    .tile_n_stride = @as(u64, tile_words) * 2,
                    .halves = halves,
                    .codebook = 2,
                    .suh_signs = 0,
                    .svh_signs = 0,
                    .has_bias = 0,
                    .reserved = 0,
                };
                ep.wq[e] = try a.alloc(f16, spec_e.ek * spec_e.en);
                x3.format.unpack(.{ .halves = halves }, .mul1, ep.words[e], spec_e.ek / 16, spec_e.en / 16, ep.wq[e]);
            }
            ep.desc_ref = try rig.input(std.mem.sliceAsBytes(&dlist));
            ep.has_res = true;
        }
        f.tables = .{ .gate = xeRef(f.gate.desc_ref), .up = xeRef(f.up.desc_ref), .down = xeRef(f.down.desc_ref), .count = sup.n_exp };
    }

    fn use(f: *const MoeFixture, e: mtl.ComputeEncoder) void {
        f.gate.use(e);
        f.up.use(e);
        f.down.use(e);
    }

    fn free(f: *MoeFixture, a: std.mem.Allocator) void {
        f.gate.free(a);
        f.up.free(a);
        f.down.free(a);
    }
};

fn moeRowOracle(a: std.mem.Allocator, fx: *const MoeFixture, x_row: []const u16, pk_row: []const u32, wt_row: []const f32, k: usize, n: usize, topk: usize, silu_lut: []const f32, out_yr: []f32) !void {
    const gs = try a.alloc(f32, n);
    defer a.free(gs);
    const us = try a.alloc(f32, n);
    defer a.free(us);
    const act = try a.alloc(u16, n);
    defer a.free(act);
    const ds = try a.alloc(f32, topk * k);
    defer a.free(ds);
    var sv_ptrs: [sup.n_exp][]const u16 = undefined;
    const sv_s: [sup.n_exp]bool = @splat(false);
    for (0..sup.n_exp) |e| sv_ptrs[e] = fx.down.svh[e];
    for (0..topk) |j| {
        const e = pk_row[j];
        for ([_]struct { ep: *const sup.ExpPack, dst: []f32 }{ .{ .ep = &fx.gate, .dst = gs }, .{ .ep = &fx.up, .dst = us } }) |sp| {
            const xr = try ref.rotInHalf(a, 1, k, x_row, sp.ep.suh[e], false);
            defer a.free(xr);
            var nf = false;
            for (xr) |hv| if (!std.math.isFinite(@as(f32, @floatCast(hv)))) {
                nf = true;
                break;
            };
            if (nf) ref.nonFiniteSumsF32(1, k, n, xr, sp.ep.wq[e], sp.dst) else try ref.exactSumsF32(a, 1, k, n, xr, sp.ep.wq[e], sp.dst);
        }
        ref.moeActQuantSlot(gs, us, fx.gate.svh[e], false, fx.up.svh[e], false, wt_row[j], 10.0, n, silu_lut, act);
        const xrd = try ref.rotInHalf(a, 1, n, act, fx.down.suh[e], false);
        defer a.free(xrd);
        var nf = false;
        for (xrd) |hv| if (!std.math.isFinite(@as(f32, @floatCast(hv)))) {
            nf = true;
            break;
        };
        if (nf) ref.nonFiniteSumsF32(1, n, k, xrd, fx.down.wq[e], ds[j * k ..][0..k]) else try ref.exactSumsF32(a, 1, n, k, xrd, fx.down.wq[e], ds[j * k ..][0..k]);
    }
    ref.moeCombine8Row(ds, pk_row, &sv_ptrs, &sv_s, k, topk, sup.n_exp, out_yr);
}

test "ozaki qual: universal MoE rows=1..1024 invariance, h5/h6, unaligned, witnesses, OOM, decode overlap, flag-off" {
    const a = std.testing.allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return;
    const queue = try device.queue();
    defer queue.deinit();
    const silu_lut = try sup.buildGpuSiluLut(a, device, queue);
    defer a.free(silu_lut);

    // 1. Flag-off check: TF_EXL3_PREFILL_OZAKI=0 loads zero Ozaki dense or MoE pipelines.
    {
        var p_off = try lane.Pipes.loadWith(device, .{ .prefill_ozaki = false, .fast_moe = true });
        defer p_off.deinit();
        try std.testing.expect(p_off.ozaki == null);
        try std.testing.expect(p_off.ozaki_moe == null);
    }

    var pipes = try lane.Pipes.loadWith(device, .{ .prefill_ozaki = true, .fast_moe = true });
    defer pipes.deinit();
    const om = &pipes.ozaki_moe.?;
    const oz_p = &pipes.ozaki.?;
    var prng = std.Random.DefaultPrng.init(0x9a11_cafe);
    const rng = prng.random();

    // 2. Universal rows=1..1024 exact invariance (h6/h5, unaligned2, witnesses, duplicates, OOM).
    const K: usize = 256;
    const W: usize = 256;
    const TOPK: usize = 6;
    const MAX_R: usize = 1024;
    for ([_]struct { h: u16, unal: bool, wsv: bool }{
        .{ .h = 6, .unal = false, .wsv = false },
        .{ .h = 5, .unal = true, .wsv = true },
    }) |cfg| {
        var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
        defer rig.deinit();
        var fx: MoeFixture = .{};
        defer fx.free(a);
        try fx.build(a, &rig, rng, K, W, cfg.h, cfg.unal, cfg.wsv);

        const x_h = try a.alloc(u16, MAX_R * K);
        defer a.free(x_h);
        fillSpecialRows(x_h, K, rng);
        const pk_h = try a.alloc(u32, MAX_R * TOPK);
        defer a.free(pk_h);
        const wt_h = try a.alloc(f32, MAX_R * TOPK);
        defer a.free(wt_h);
        const ones_h = try a.alloc(f32, MAX_R * TOPK);
        defer a.free(ones_h);
        @memset(ones_h, 1.0);
        for (0..MAX_R) |r| {
            for (0..TOPK) |j| {
                // Include duplicate-expert collisions inside the same row (j=0,1 on r % 4 == 0).
                pk_h[r * TOPK + j] = @intCast(if (j <= 1 and (r % 4) == 0) 0 else ((r * 3 + j) % sup.n_exp));
                wt_h[r * TOPK + j] = if (cfg.wsv and r == 0 and j == 0) 512.0 else (0.15 + 0.07 * @as(f32, @floatFromInt((r + j) % 7)));
            }
        }
        const x_r = try rig.input(std.mem.sliceAsBytes(x_h));
        const pk_r = try rig.input(std.mem.sliceAsBytes(pk_h));
        const wt_r = try rig.input(std.mem.sliceAsBytes(wt_h));
        const ones_r = try rig.input(std.mem.sliceAsBytes(ones_h));
        const sc = try rig.scratch(34_209_792);

        // Run rows=1024 baseline on GPU and check first 16 rows against the 128-bit host oracle.
        const yr_1024 = try rig.output(MAX_R * K * 4);
        {
            const pass = rig.begin();
            fx.use(pass.e);
            try std.testing.expect(try oml.promptEncode(om, pass.e, gRef(x_r), fx.tables, gRef(pk_r), gRef(wt_r), gRef(ones_r), gRef(yr_1024), gRef(sc), MAX_R, K, W, TOPK, 10.0));
            try rig.finish(pass);
        }
        const ref_bytes = rig.bytes(yr_1024, MAX_R * K * 4);
        const oracle_row = try a.alloc(f32, K);
        defer a.free(oracle_row);
        for (0..16) |r| {
            try moeRowOracle(a, &fx, x_h[r * K ..][0..K], pk_h[r * TOPK ..][0..TOPK], wt_h[r * TOPK ..][0..TOPK], K, W, TOPK, silu_lut, oracle_row);
            try eqBytes(ref_bytes[r * K * 4 ..][0 .. K * 4], std.mem.sliceAsBytes(oracle_row), 4, "MoE 1024 vs 128-bit oracle");
        }
        // Assert 0 byte diffs across EVERY universal row count!
        const row_counts = [_]u32{ 1, 2, 4, 8, 9, 18, 63, 64, 65, 255, 256, 1023 };
        for (row_counts) |rc| {
            const yr_c = try rig.output(@as(usize, rc) * K * 4);
            const pass = rig.begin();
            fx.use(pass.e);
            try std.testing.expect(try oml.promptEncode(om, pass.e, gRef(x_r), fx.tables, gRef(pk_r), gRef(wt_r), gRef(ones_r), gRef(yr_c), gRef(sc), rc, K, W, TOPK, 10.0));
            try rig.finish(pass);
            try eqBytes(rig.bytes(yr_c, @as(usize, rc) * K * 4), ref_bytes[0 .. @as(usize, rc) * K * 4], 4, "universal MoE row invariance");
        }

        // OOM scratch fallback on fresh Pipelines (rows=64 falls back to small-row with 0 diffs).
        if (cfg.h == 6) {
            for ([_]usize{ 0, 1, 3 }) |fail_at| {
                var om_oom = try xm.Pipelines.load(device);
                defer om_oom.deinit();
                xm.scratch_allocs_before_failure = fail_at;
                defer xm.scratch_allocs_before_failure = std.math.maxInt(usize);
                const yr_oom = try rig.output(64 * K * 4);
                const pass = rig.begin();
                fx.use(pass.e);
                try std.testing.expect(try oml.promptEncode(&om_oom, pass.e, gRef(x_r), fx.tables, gRef(pk_r), gRef(wt_r), gRef(ones_r), gRef(yr_oom), gRef(sc), 64, K, W, TOPK, 10.0));
                try rig.finish(pass);
                try eqBytes(rig.bytes(yr_oom, 64 * K * 4), ref_bytes[0 .. 64 * K * 4], 4, "MoE B2 OOM fallback vs exact");
            }
        }
    }

    // 3. K=5120 cancellation witness + overlapped vs sequential decode (+ #11441 hc_post).
    {
        var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
        defer rig.deinit();
        const HK: usize = 5120;
        const HW: usize = 256;
        var fx: MoeFixture = .{};
        defer fx.free(a);
        try fx.build(a, &rig, rng, HK, HW, 6, false, false);
        const x5 = try a.alloc(u16, 64 * HK);
        defer a.free(x5);
        fillSpecialRows(x5, HK, rng);
        const pk5 = try a.alloc(u32, 64 * TOPK);
        defer a.free(pk5);
        const wt5 = try a.alloc(f32, 64 * TOPK);
        defer a.free(wt5);
        const ones5 = try a.alloc(f32, 64 * TOPK);
        defer a.free(ones5);
        @memset(ones5, 1.0);
        for (0..64) |r| for (0..TOPK) |j| {
            pk5[r * TOPK + j] = @intCast((r + j) % sup.n_exp);
            wt5[r * TOPK + j] = 0.25;
        };
        const xr5 = try rig.input(std.mem.sliceAsBytes(x5));
        const pkr5 = try rig.input(std.mem.sliceAsBytes(pk5));
        const wtr5 = try rig.input(std.mem.sliceAsBytes(wt5));
        const onr5 = try rig.input(std.mem.sliceAsBytes(ones5));
        const sc = try rig.scratch(34_209_792);
        const y64 = try rig.output(64 * HK * 4);
        const y8 = try rig.output(8 * HK * 4);
        const p1 = rig.begin();
        fx.use(p1.e);
        try std.testing.expect(try oml.promptEncode(om, p1.e, gRef(xr5), fx.tables, gRef(pkr5), gRef(wtr5), gRef(onr5), gRef(y64), gRef(sc), 64, HK, HW, TOPK, 10.0));
        try std.testing.expect(try oml.promptEncode(om, p1.e, gRef(xr5), fx.tables, gRef(pkr5), gRef(wtr5), gRef(onr5), gRef(y8), gRef(sc), 8, HK, HW, TOPK, 10.0));
        try rig.finish(p1);
        try eqBytes(rig.bytes(y8, 8 * HK * 4), rig.bytes(y64, 8 * HK * 4), 4, "K=5120 cancellation/lossy/nf r=8 vs r=64");

        // Overlapped decodeRestPost vs sequential decode (+ #11441 hc_post) for rows = 1, 2, 4, 8.
        const sw1 = try makeDenseMat(a, &rig, rng, HK, HW, 10, false);
        defer {
            a.free(sw1.w_h);
            a.free(sw1.su_h);
            a.free(sw1.sv_h);
        }
        const sw3 = try makeDenseMat(a, &rig, rng, HK, HW, 10, false);
        defer {
            a.free(sw3.w_h);
            a.free(sw3.su_h);
            a.free(sw3.sv_h);
        }
        const sw2 = try makeDenseMat(a, &rig, rng, HW, HK, 10, false);
        defer {
            a.free(sw2.w_h);
            a.free(sw2.su_h);
            a.free(sw2.sv_h);
        }
        const hc_res_h = try a.alloc(u16, 8 * 4 * HK);
        defer a.free(hc_res_h);
        for (hc_res_h, 0..) |*v, i| v.* = c.toBf16(0.125 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)));
        const hc_post_h = try a.alloc(f32, 8 * 4);
        defer a.free(hc_post_h);
        for (hc_post_h, 0..) |*v, i| v.* = 0.5 + 0.25 * @as(f32, @floatFromInt(i % 4));
        const hc_comb_h = try a.alloc(f32, 8 * 16);
        defer a.free(hc_comb_h);
        for (hc_comb_h, 0..) |*v, i| v.* = 0.125 * @as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2));
        const hc_res_r = try rig.input(std.mem.sliceAsBytes(hc_res_h));
        const hc_post_r = try rig.input(std.mem.sliceAsBytes(hc_post_h));
        const hc_comb_r = try rig.input(std.mem.sliceAsBytes(hc_comb_h));
        const sact_r = try rig.scratch(8 * HW * 2);
        const sactq_r = try rig.scratch(8 * HW * 2);
        const sout_r = try rig.scratch(8 * HK * 2);
        for ([_]u32{ 1, 2, 4, 8 }) |dr| {
            try std.testing.expect(oml.decodeOverlapEligible(sw1.m, sw3.m, sw2.m, fx.tables, gRef(sc), dr, HK, HW, TOPK));
            const mout_ov = try rig.output(@as(usize, dr) * HK * 2);
            const hc_ov = try rig.output(@as(usize, dr) * 4 * HK * 2);
            const mout_sq = try rig.output(@as(usize, dr) * HK * 2);
            const hc_sq = try rig.output(@as(usize, dr) * 4 * HK * 2);
            const hco: lane.HcPost = .{ .res = view(hc_res_r), .post = view(hc_post_r), .comb = view(hc_comb_r), .out = view(hc_ov) };
            const hcs: lane.HcPost = .{ .res = view(hc_res_r), .post = view(hc_post_r), .comb = view(hc_comb_r), .out = view(hc_sq) };
            const pd = rig.begin();
            fx.use(pd.e);
            const sv = try oml.decodeSharedViews(sw1.m, sw2.m, dr, HK, HW, TOPK, gRef(sc));
            _ = try lane.fastDecodeSumsStart(&pipes, pd.e, sw1.m, gRef(xr5), sv.sg, dr, 0, true);
            _ = try lane.fastDecodeSumsStart(&pipes, pd.e, sw3.m, gRef(xr5), sv.su, dr, 1, true);
            pd.e.barrier();
            try oml.decodeSharedSwiglu(&oz_p.small_pipes, pd.e, sw1.m, sw3.m, gRef(xr5), sv.sg, sv.su, gRef(sact_r), gRef(sactq_r), dr, 10.0);
            pd.e.barrier();
            try oml.decodeRestPost(&oz_p.small_pipes, &om.small_pipes, pd.e, sw1.m, sw3.m, sw2.m, fx.tables, gRef(xr5), gRef(pkr5), gRef(wtr5), gRef(sact_r), gRef(sactq_r), gRef(sout_r), gRef(mout_ov), gRef(sc), dr, HK, HW, TOPK, 10.0, hco);
            pd.e.barrier();
            // Sequential reference path
            try lane.gateUp(&pipes, pd.e, sw1.m, sw3.m, gRef(xr5), gRef(sact_r), gRef(sactq_r), dr, 10.0, gRef(sc));
            pd.e.barrier();
            try lane.proj(&pipes, pd.e, sw2.m, gRef(sactq_r), gRef(sout_r), dr, false, gRef(sc));
            pd.e.barrier();
            try oml.decodeSequentialPost(&om.small_pipes, pd.e, gRef(xr5), fx.tables, gRef(pkr5), gRef(wtr5), gRef(sout_r), gRef(mout_sq), gRef(sc), dr, HK, HW, TOPK, 10.0, hcs);
            try rig.finish(pd);
            try eqBytes(rig.bytes(mout_ov, @as(usize, dr) * HK * 2), rig.bytes(mout_sq, @as(usize, dr) * HK * 2), 2, "decode overlap vs seq mout");
            try eqBytes(rig.bytes(hc_ov, @as(usize, dr) * 4 * HK * 2), rig.bytes(hc_sq, @as(usize, dr) * 4 * HK * 2), 2, "decode overlap vs seq hc_out");
        }
    }
}
