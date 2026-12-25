//! PR #3A concurrent, wide-N head, h8 K=15360 overflow-bound, R=8 MoE coalescing, and Rank 6 decoupling tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("ozaki_ref.zig");
const c = contract.spec;

const x3 = tf.exl3_projection;
const oz = tf.exl3_ozaki;
const oz_moe_s = tf.exl3_ozaki_moe_small;
const lane = tf.dsv41_metal.exl3_lane;

fn view(r: rig_.Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn gRef(r: rig_.Ref) @FieldType(lane.Wave, "in") {
    return .{ .buf = r.buf, .off = r.off };
}

fn beginConcurrent(r: *rig_.Rig) rig_.Rig.Pass {
    const pool = mtl.objc.Pool.push();
    const cb = r.queue.commandBuffer();
    return .{ .pool = pool, .cb = cb, .e = cb.compute(.concurrent) };
}

fn makeMatrix(a: std.mem.Allocator, rig: *rig_.Rig, k: usize, n: usize, halves: u16, seed: u64) !x3.Matrix {
    var prng = std.Random.DefaultPrng.init(seed);
    const w = x3.format.Width{ .halves = halves };
    const tb = w.tileWords() * 2;
    const tr_h = try a.alloc(i16, (k / 16) * (n / 16) * w.tileWords());
    defer a.free(tr_h);
    for (tr_h) |*v| v.* = prng.random().int(i16);
    const su_h = try a.alloc(u16, k);
    defer a.free(su_h);
    const sv_h = try a.alloc(u16, n);
    defer a.free(sv_h);
    @memset(su_h, 0x3C00);
    @memset(sv_h, 0x3C00);
    const tr = try rig.input(std.mem.sliceAsBytes(tr_h));
    const su = try rig.input(std.mem.sliceAsBytes(su_h));
    const sv = try rig.input(std.mem.sliceAsBytes(sv_h));
    return .{ .trellis = view(tr), .suh = view(su), .svh = view(sv), .k = k, .n = n, .width = w, .codebook = .mul1, .tile_k_stride = (n / 16) * tb, .tile_n_stride = tb };
}

fn fillMixedRows(out: []u16, rows: usize, k: usize, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    @memset(out, 0);
    for (0..rows) |r| {
        const dst = out[r * k ..][0..k];
        if (r == 0) {
            var blk: usize = 0;
            while (blk + 128 <= k) : (blk += 128) {
                dst[blk + 0] = c.toBf16(0.00048828125);
                dst[blk + 2] = c.toBf16(32768.0);
                dst[blk + 3] = c.toBf16(-32768.0);
                dst[blk + 4] = c.toBf16(-0.00048828125);
            }
        } else if (r == 1) {
            for (dst) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
            dst[5] = 0x7F80;
        } else if (r == 2) {
            for (dst) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
            dst[3] = 0x7FC0;
        } else {
            for (dst) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
        }
    }
}

fn expectBits(label: []const u8, got: []const u8, want: []const u8, f32_out: bool) !void {
    if (std.mem.eql(u8, got, want)) return;
    if (f32_out) {
        for (0..got.len / 4) |i| {
            const gb = std.mem.readInt(u32, got[4 * i ..][0..4], .little);
            const wb = std.mem.readInt(u32, want[4 * i ..][0..4], .little);
            const gn = (gb & 0x7F800000) == 0x7F800000 and (gb & 0x7FFFFF) != 0;
            const wn = (wb & 0x7F800000) == 0x7F800000 and (wb & 0x7FFFFF) != 0;
            if (gn and wn) continue;
            if (gb != wb) {
                std.debug.print("PR3A_DIFF {s} f32 idx={d} got=0x{x:0>8} want=0x{x:0>8}\n", .{ label, i, gb, wb });
                return error.Pr3aParityMismatch;
            }
        }
    } else {
        for (0..got.len / 2) |i| {
            const gb = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
            const wb = std.mem.readInt(u16, want[2 * i ..][0..2], .little);
            const gn = (gb & 0x7F80) == 0x7F80 and (gb & 0x7F) != 0;
            const wn = (wb & 0x7F80) == 0x7F80 and (wb & 0x7F) != 0;
            if (gn and wn) continue;
            if (gb != wb) {
                std.debug.print("PR3A_DIFF {s} bf16 idx={d} got=0x{x:0>4} want=0x{x:0>4}\n", .{ label, i, gb, wb });
                return error.Pr3aParityMismatch;
            }
        }
    }
}

test "ozaki qual: PR #3A concurrent pre_r8, wide-N head, h8 K=15360, R=8 MoE, and Rank 6 decoupling" {
    const a = std.testing.allocator;
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    // Rank 6: prefill_tensorops=.twosum leaves CRT null while loading pure Metal 3.2 small-row Ozaki.
    var pipes = try lane.Pipes.loadWith(device, .{ .fast_moe = true, .moe128 = false, .prefill_tensorops = .twosum, .prefill_ozaki = true, .fast_decode = true });
    defer pipes.deinit();
    try std.testing.expect(pipes.ozaki == null);
    try std.testing.expect(pipes.ozaki_moe == null);
    const ozs = pipes.ozakiSmall() orelse return error.MissingOzakiSmall;
    const oms = pipes.ozakiMoeSmall() orelse return error.MissingOzakiMoeSmall;

    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();

    // 1. Back-to-back .concurrent encodePre across M=1,2,3,5,7,8,9 with lossy/Inf/NaN rows.
    {
        const K: usize = 256;
        const N: usize = 256;
        const m10 = try makeMatrix(a, &rig, K, N, 10, 0x3a01);
        const x_h = try a.alloc(u16, 9 * K);
        defer a.free(x_h);
        fillMixedRows(x_h, 9, K, 0x3a02);
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const sc = try rig.scratch(2 << 20);
        for ([_]u32{ 1, 2, 3, 5, 7, 8, 9 }) |rc| {
            const y_ref = try rig.output(@as(usize, rc) * N * 2);
            const y1 = try rig.output(@as(usize, rc) * N * 2);
            const y2 = try rig.output(@as(usize, rc) * N * 2);
            const pr = rig.begin();
            try oz.small.encodeOut(ozs, pr.e, m10, view(x), view(y_ref), rc, false, true);
            try rig.finish(pr);
            const pc = beginConcurrent(&rig);
            try oz.small.small_pre.encodePre(ozs, pc.e, m10, view(x), view(y1), view(sc), rc, false);
            try oz.small.small_pre.encodePre(ozs, pc.e, m10, view(x), view(y2), view(sc), rc, false);
            try rig.finish(pc);
            try expectBits("pre_c1", rig.bytes(y1, @as(usize, rc) * N * 2), rig.bytes(y_ref, @as(usize, rc) * N * 2), false);
            try expectBits("pre_c2", rig.bytes(y2, @as(usize, rc) * N * 2), rig.bytes(y_ref, @as(usize, rc) * N * 2), false);
        }
        // Bounds/aliasing refusals on encodePre & encodeBatchPre.
        const tiny = try rig.scratch(128);
        const y_ok = try rig.output(8 * N * 2);
        const pb = rig.begin();
        try std.testing.expectError(error.AliasedExl3View, oz.small.small_pre.encodePre(ozs, pb.e, m10, view(x), view(x), view(sc), 8, false));
        try std.testing.expectError(error.ScratchTooSmall, oz.small.small_pre.encodePre(ozs, pb.e, m10, view(x), view(y_ok), view(tiny), 8, false));
        const bad_items = [_]oz.small.WaveItem{
            .{ .m = m10, .in = view(x), .out = view(y_ok), .f32_out = false },
            .{ .m = m10, .in = view(x), .out = view(y_ok), .f32_out = false },
        };
        try std.testing.expectError(error.AliasedExl3View, oz.small.small_pre.encodeBatchPre(ozs, pb.e, &bad_items, 8, view(sc), ozs.nextEpoch()));
        try rig.finish(pb);
    }

    // 2. Rank 2: LM Head shape N > 65536 (N=65664, h12, f32_out=true, M=1,3,7,8) via lane.proj (.concurrent).
    {
        rig.reset();
        const K: usize = 128;
        const N: usize = 65664;
        const head_m = try makeMatrix(a, &rig, K, N, 12, 0x3a20);
        try std.testing.expect(oz.small.eligible(head_m, 8));
        try std.testing.expect(oz.supportsSmall(head_m, 8, .{ .count = 8, .x_stride = K, .y_stride = N, .output = .f32 }));
        try std.testing.expect(!oz.supports(head_m, 64, .{ .count = 64, .x_stride = K, .y_stride = N, .output = .f32 }));
        const x_h = try a.alloc(u16, 8 * K);
        defer a.free(x_h);
        fillMixedRows(x_h, 8, K, 0x3a21);
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const sc = try rig.scratch(4 << 20);
        for ([_]u32{ 1, 3, 7, 8 }) |rc| {
            const y_ref = try rig.output(@as(usize, rc) * N * 4);
            const y1 = try rig.output(@as(usize, rc) * N * 4);
            const y2 = try rig.output(@as(usize, rc) * N * 4);
            const pr = rig.begin();
            try oz.small.encodeOut(ozs, pr.e, head_m, view(x), view(y_ref), rc, true, true);
            try rig.finish(pr);
            const pc = beginConcurrent(&rig);
            try lane.proj(&pipes, pc.e, head_m, gRef(x), gRef(y1), rc, true, gRef(sc));
            try lane.proj(&pipes, pc.e, head_m, gRef(x), gRef(y2), rc, true, gRef(sc));
            try rig.finish(pc);
            try expectBits("head_c1", rig.bytes(y1, @as(usize, rc) * N * 4), rig.bytes(y_ref, @as(usize, rc) * N * 4), true);
            try expectBits("head_c2", rig.bytes(y2, @as(usize, rc) * N * 4), rig.bytes(y_ref, @as(usize, rc) * N * 4), true);
        }
    }

    // 3. Rank 4: h8 main_proj shape (K=15360, N=256, halves=8, M=1,5,7,8) with extremal finite inputs + lossy/nf.
    {
        rig.reset();
        const K: usize = 15360;
        const N: usize = 256;
        const mp = try makeMatrix(a, &rig, K, N, 8, 0x3a40);
        try std.testing.expect(oz.small.eligible(mp, 8));
        const x_h = try a.alloc(u16, 8 * K);
        defer a.free(x_h);
        fillMixedRows(x_h, 8, K, 0x3a41);
        // Row 3: extremal finite half magnitude (+2048 -> rotated half near max finite, tests int64 bound).
        for (x_h[3 * K .. 4 * K]) |*v| v.* = c.toBf16(2048.0);
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const sc = try rig.scratch(2 << 20);
        for ([_]u32{ 1, 5, 7, 8 }) |rc| {
            const y_ref = try rig.output(@as(usize, rc) * N * 2);
            const y1 = try rig.output(@as(usize, rc) * N * 2);
            const y2 = try rig.output(@as(usize, rc) * N * 2);
            const pr = rig.begin();
            try oz.small.encodeOut(ozs, pr.e, mp, view(x), view(y_ref), rc, false, true);
            try rig.finish(pr);
            const pc = beginConcurrent(&rig);
            try lane.proj(&pipes, pc.e, mp, gRef(x), gRef(y1), rc, false, gRef(sc));
            try lane.proj(&pipes, pc.e, mp, gRef(x), gRef(y2), rc, false, gRef(sc));
            try rig.finish(pc);
            try expectBits("main_proj_h8_c1", rig.bytes(y1, @as(usize, rc) * N * 2), rig.bytes(y_ref, @as(usize, rc) * N * 2), false);
            try expectBits("main_proj_h8_c2", rig.bytes(y2, @as(usize, rc) * N * 2), rig.bytes(y_ref, @as(usize, rc) * N * 2), false);
        }
    }

    // 4. Rank 3 + Rank 4: Routed MoE R=8 coalesced job (8 tokens -> expert 0, h6 & h8, lossy/nf, .concurrent).
    {
        rig.reset();
        const R: u32 = 8;
        const H: u32 = 256;
        const W: u32 = 256;
        const E: u32 = 4;
        const K: u32 = 2;
        for ([_]u16{ 6, 8 }) |halves| {
            var gm: [E]x3.Matrix = undefined;
            var um: [E]x3.Matrix = undefined;
            var dm: [E]x3.Matrix = undefined;
            var gd: [E]x3.ExpertDescriptor = undefined;
            var ud: [E]x3.ExpertDescriptor = undefined;
            var dd: [E]x3.ExpertDescriptor = undefined;
            for (0..E) |i| {
                gm[i] = try makeMatrix(a, &rig, H, W, halves, 0x3a60 + i * 3 + halves);
                um[i] = try makeMatrix(a, &rig, H, W, halves, 0x3a61 + i * 3 + halves);
                dm[i] = try makeMatrix(a, &rig, W, H, halves, 0x3a62 + i * 3 + halves);
                gd[i] = try x3.descriptor(gm[i]);
                ud[i] = try x3.descriptor(um[i]);
                dd[i] = try x3.descriptor(dm[i]);
            }
            const g_ref = try rig.input(std.mem.sliceAsBytes(&gd));
            const u_ref = try rig.input(std.mem.sliceAsBytes(&ud));
            const d_ref = try rig.input(std.mem.sliceAsBytes(&dd));
            const x_h = try a.alloc(u16, R * H);
            defer a.free(x_h);
            fillMixedRows(x_h, R, H, 0x3a70 + halves);
            const x_buf = try rig.input(std.mem.sliceAsBytes(x_h));
            // Force expert 0 hit by all 8 rows (k=8 coalesced) and expert 1 hit by 5 rows (k=5 coalesced).
            const picks_h = [_]u32{ 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 2, 0, 3 };
            const wts_h = [_]f32{ 0.6, 0.4, 0.5, 0.5, 0.7, 0.3, 0.55, 0.45, 0.65, 0.35, 0.6, 0.4, 0.5, 0.5, 0.8, 0.2 };
            const pk = try rig.input(std.mem.sliceAsBytes(&picks_h));
            const wt = try rig.input(std.mem.sliceAsBytes(&wts_h));
            const sc = try rig.scratch(2 << 20);
            const y_seq = try rig.output(R * H * 4);
            const y_c1 = try rig.output(R * H * 4);
            const y_c2 = try rig.output(R * H * 4);
            // Reference: run row-by-row (R=1 direct path) and compare bit-exact against coalesced R=8!
            for (0..R) |r| {
                const pr = rig.begin();
                for (0..E) |i| {
                    x3.useMatrix(pr.e, gm[i]);
                    x3.useMatrix(pr.e, um[i]);
                    x3.useMatrix(pr.e, dm[i]);
                }
                const xr = x3.View{ .buffer = x_buf.buf, .offset = x_buf.off + r * H * 2 };
                const pkr = x3.View{ .buffer = pk.buf, .offset = pk.off + r * K * 4 };
                const wtr = x3.View{ .buffer = wt.buf, .offset = wt.off + r * K * 4 };
                const yr = x3.View{ .buffer = y_seq.buf, .offset = y_seq.off + r * H * 4 };
                try oz_moe_s.encodeRouted(oms, pr.e, xr, pkr, wtr, view(g_ref), view(u_ref), view(d_ref), null, yr, view(sc), 1, H, W, K, E, 10.0, false, null);
                try rig.finish(pr);
            }
            const pc = beginConcurrent(&rig);
            for (0..E) |i| {
                x3.useMatrix(pc.e, gm[i]);
                x3.useMatrix(pc.e, um[i]);
                x3.useMatrix(pc.e, dm[i]);
            }
            try oz_moe_s.encodeRouted(oms, pc.e, view(x_buf), view(pk), view(wt), view(g_ref), view(u_ref), view(d_ref), null, view(y_c1), view(sc), R, H, W, K, E, 10.0, false, null);
            try oz_moe_s.encodeRouted(oms, pc.e, view(x_buf), view(pk), view(wt), view(g_ref), view(u_ref), view(d_ref), null, view(y_c2), view(sc), R, H, W, K, E, 10.0, false, null);
            try rig.finish(pc);
            try expectBits("moe_r8_c1", rig.bytes(y_c1, R * H * 4), rig.bytes(y_seq, R * H * 4), true);
            try expectBits("moe_r8_c2", rig.bytes(y_c2, R * H * 4), rig.bytes(y_seq, R * H * 4), true);
        }
    }
    _ = ref;
}
