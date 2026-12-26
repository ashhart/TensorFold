//! Concurrent-encoder race, mixed-width shared-expert, non-Ozaki wave, and guard regression tests.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const c = contract.spec;

const x3 = tf.exl3_projection;
const oz = tf.exl3_ozaki;
const oz_moe = tf.exl3_ozaki_moe;
const oz_moe_s = tf.exl3_ozaki_moe_small;
const lane = tf.dsv41_metal.exl3_lane;

fn view(r: rig_.Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn gRef(r: rig_.Ref) @FieldType(lane.Wave, "in") {
    return .{ .buf = r.buf, .off = r.off };
}

fn useExperts(e: mtl.ComputeEncoder, g: []const x3.Matrix, u: []const x3.Matrix, d: []const x3.Matrix) void {
    for (0..g.len) |i| {
        x3.useMatrix(e, g[i]);
        x3.useMatrix(e, u[i]);
        x3.useMatrix(e, d[i]);
    }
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

fn fillLossyRows(out: []u16, rows: usize, k: usize, seed: u64) void {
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
                std.debug.print("CONC_DIFF {s} f32 idx={d} got=0x{x:0>8} want=0x{x:0>8}\n", .{ label, i, gb, wb });
                return error.ConcurrentRaceMismatch;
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
                std.debug.print("CONC_DIFF {s} bf16 idx={d} got=0x{x:0>4} want=0x{x:0>4}\n", .{ label, i, gb, wb });
                return error.ConcurrentRaceMismatch;
            }
        }
    }
}

fn testConcurrentProjWaveClean(a: std.mem.Allocator, pipes: *const lane.Pipes, rig: *rig_.Rig, sc: rig_.Ref) !void {
    const K: usize = 256;
    const N: usize = 256;
    const m_a = try makeMatrix(a, rig, K, N, 10, 0xA101);
    const m_b = try makeMatrix(a, rig, K, N, 12, 0xA102);
    var prng = std.Random.DefaultPrng.init(0xA103);
    const x_ah = try a.alloc(u16, 4 * K);
    defer a.free(x_ah);
    const x_bh = try a.alloc(u16, 4 * K);
    defer a.free(x_bh);
    for (x_ah) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
    for (x_bh) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
    const x_a = try rig.input(std.mem.sliceAsBytes(x_ah));
    const x_b = try rig.input(std.mem.sliceAsBytes(x_bh));
    for ([_]bool{ false, true }) |f32_out| {
        const ob: usize = if (f32_out) 4 else 2;
        for ([_]u32{ 1, 2, 4 }) |rc| {
            const bytes = @as(usize, rc) * N * ob;
            const ref_a = try rig.output(bytes);
            const ref_b = try rig.output(bytes);
            {
                const p0 = rig.begin();
                try lane.proj(pipes, p0.e, m_a, gRef(x_a), gRef(ref_a), rc, f32_out, gRef(sc));
                try lane.proj(pipes, p0.e, m_b, gRef(x_b), gRef(ref_b), rc, f32_out, gRef(sc));
                try rig.finish(p0);
            }
            const y_a = try rig.output(bytes);
            const y_b = try rig.output(bytes);
            const y_a2 = try rig.output(bytes);
            const y_b2 = try rig.output(bytes);
            for (0..12) |_| {
                @memset(rig.bytes(y_a, bytes), 0xAA);
                @memset(rig.bytes(y_b, bytes), 0xAA);
                @memset(rig.bytes(y_a2, bytes), 0xAA);
                @memset(rig.bytes(y_b2, bytes), 0xAA);
                const pass = beginConcurrent(rig);
                try lane.projWave(pipes, pass.e, m_a, gRef(x_a), gRef(y_a), rc, f32_out, gRef(sc));
                try lane.projWave(pipes, pass.e, m_b, gRef(x_b), gRef(y_b), rc, f32_out, gRef(sc));
                try lane.projWave(pipes, pass.e, m_a, gRef(x_a), gRef(y_a2), rc, f32_out, gRef(sc));
                try lane.projWave(pipes, pass.e, m_b, gRef(x_b), gRef(y_b2), rc, f32_out, gRef(sc));
                try rig.finish(pass);
                try expectBits("clean_ya", rig.bytes(y_a, bytes), rig.bytes(ref_a, bytes), f32_out);
                try expectBits("clean_yb", rig.bytes(y_b, bytes), rig.bytes(ref_b, bytes), f32_out);
                try expectBits("clean_ya2", rig.bytes(y_a2, bytes), rig.bytes(ref_a, bytes), f32_out);
                try expectBits("clean_yb2", rig.bytes(y_b2, bytes), rig.bytes(ref_b, bytes), f32_out);
            }
        }
    }
}

fn testConcurrentProjWaveLossyWideToNarrow(a: std.mem.Allocator, pipes: *const lane.Pipes, rig: *rig_.Rig, sc: rig_.Ref) !void {
    const K: usize = 128;
    const NW: usize = 16384;
    const NN: usize = 256;
    const m_wide = try makeMatrix(a, rig, K, NW, 10, 0xB201);
    const m_narrow = try makeMatrix(a, rig, K, NN, 10, 0xB202);
    const x_h = try a.alloc(u16, 4 * K);
    defer a.free(x_h);
    fillLossyRows(x_h, 4, K, 0xB203);
    const x = try rig.input(std.mem.sliceAsBytes(x_h));
    const fix0 = pipes.ozaki.?.small_pipes.fixupRows();
    for ([_]u32{ 1, 4 }) |rc| {
        const wb = @as(usize, rc) * NW * 2;
        const nb = @as(usize, rc) * NN * 2;
        const ref_w = try rig.output(wb);
        const ref_n = try rig.output(nb);
        {
            const p0 = rig.begin();
            try lane.proj(pipes, p0.e, m_wide, gRef(x), gRef(ref_w), rc, false, gRef(sc));
            try lane.proj(pipes, p0.e, m_narrow, gRef(x), gRef(ref_n), rc, false, gRef(sc));
            try rig.finish(p0);
        }
        const y_w = try rig.output(wb);
        const y_n = try rig.output(nb);
        for (0..12) |iter| {
            @memset(rig.bytes(y_w, wb), 0xAA);
            @memset(rig.bytes(y_n, nb), 0xAA);
            const pass = beginConcurrent(rig);
            if (iter % 2 == 0) {
                try lane.projWave(pipes, pass.e, m_wide, gRef(x), gRef(y_w), rc, false, gRef(sc));
                try lane.projWave(pipes, pass.e, m_narrow, gRef(x), gRef(y_n), rc, false, gRef(sc));
            } else {
                try lane.projWave(pipes, pass.e, m_narrow, gRef(x), gRef(y_n), rc, false, gRef(sc));
                try lane.projWave(pipes, pass.e, m_wide, gRef(x), gRef(y_w), rc, false, gRef(sc));
            }
            try rig.finish(pass);
            try expectBits("lossy_wide", rig.bytes(y_w, wb), rig.bytes(ref_w, wb), false);
            try expectBits("lossy_narrow", rig.bytes(y_n, nb), rig.bytes(ref_n, nb), false);
        }
    }
    try std.testing.expect(pipes.ozaki.?.small_pipes.fixupRows() > fix0);
}

fn testConcurrentFastDecodeSums(a: std.mem.Allocator, pipes: *const lane.Pipes, rig: *rig_.Rig) !void {
    const K: usize = 128;
    const N: usize = 256;
    const m_a = try makeMatrix(a, rig, K, N, 10, 0xC301);
    const m_b = try makeMatrix(a, rig, K, N, 12, 0xC302);
    const x_h = try a.alloc(u16, 4 * K);
    defer a.free(x_h);
    fillLossyRows(x_h, 4, K, 0xC303);
    const x = try rig.input(std.mem.sliceAsBytes(x_h));
    const fix0 = pipes.ozaki.?.small_pipes.fixupRows();
    for ([_]u32{ 1, 4 }) |rc| {
        const sb = @as(usize, rc) * N * 4;
        const ref_a = try rig.output(sb);
        const ref_b = try rig.output(sb);
        {
            const p0 = rig.begin();
            try lane.fastDecodeSums(pipes, p0.e, m_a, gRef(x), view(ref_a), rc);
            try lane.fastDecodeSums(pipes, p0.e, m_b, gRef(x), view(ref_b), rc);
            try rig.finish(p0);
        }
        const s_a = try rig.output(sb);
        const s_b = try rig.output(sb);
        for (0..12) |iter| {
            @memset(rig.bytes(s_a, sb), 0xFF);
            @memset(rig.bytes(s_b, sb), 0xFF);
            const pass = beginConcurrent(rig);
            if (iter % 2 == 0) {
                try lane.fastDecodeSums(pipes, pass.e, m_a, gRef(x), view(s_a), rc);
                try lane.fastDecodeSums(pipes, pass.e, m_b, gRef(x), view(s_b), rc);
            } else {
                try oz.small.encodeSums(&pipes.ozaki.?.small_pipes, pass.e, m_a, view(x), view(s_a), rc);
                try oz.small.encodeSums(&pipes.ozaki.?.small_pipes, pass.e, m_b, view(x), view(s_b), rc);
            }
            try rig.finish(pass);
            try expectBits("sums_a", rig.bytes(s_a, sb), rig.bytes(ref_a, sb), true);
            try expectBits("sums_b", rig.bytes(s_b, sb), rig.bytes(ref_b, sb), true);
        }
    }
    try std.testing.expect(pipes.ozaki.?.small_pipes.fixupRows() > fix0);
}

fn testMixedWidthSharedExpertsAndCleanup(a: std.mem.Allocator, device: mtl.Device, pipes: *const lane.Pipes, rig: *rig_.Rig) !void {
    const H: u32 = 256;
    const EW: u32 = 128;
    const count: u32 = 2;
    const topk: u32 = 1;
    const max_r: u32 = 4;
    const w_h10 = try makeMatrix(a, rig, H, EW, 10, 0xD401);
    const w_h10b = try makeMatrix(a, rig, H, EW, 10, 0xD402);
    const w_h6 = try makeMatrix(a, rig, H, EW, 6, 0xD403);
    const w_h8 = try makeMatrix(a, rig, H, EW, 8, 0xD404);
    const w2 = try makeMatrix(a, rig, EW, H, 10, 0xD405);
    var gate: [2]x3.Matrix = undefined;
    var up: [2]x3.Matrix = undefined;
    var down: [2]x3.Matrix = undefined;
    for (0..count) |i| {
        gate[i] = try makeMatrix(a, rig, H, EW, 6, 0xD410 + i);
        up[i] = try makeMatrix(a, rig, H, EW, 6, 0xD420 + i);
        down[i] = try makeMatrix(a, rig, EW, H, 6, 0xD430 + i);
    }
    const one = @sizeOf(x3.ExpertDescriptor);
    const gu_buf = try device.buffer(2 * count * one, mtl.ResourceOptions.shared);
    defer gu_buf.deinit();
    const gu = gu_buf.slice(x3.ExpertDescriptor, 2 * count);
    for (0..count) |i| {
        gu[i] = try x3.descriptor(gate[i]);
        gu[count + i] = try x3.descriptor(up[i]);
    }
    const dn_buf = try device.buffer(count * one, mtl.ResourceOptions.shared);
    defer dn_buf.deinit();
    const dn = dn_buf.slice(x3.ExpertDescriptor, count);
    for (0..count) |i| dn[i] = try x3.descriptor(down[i]);
    const t: lane.ExpertTables = .{ .gate = .{ .buf = gu_buf }, .up = .{ .buf = gu_buf, .off = count * one }, .down = .{ .buf = dn_buf }, .count = count };
    var prng = std.Random.DefaultPrng.init(0xD440);
    const xs = try a.alloc(u16, max_r * H);
    defer a.free(xs);
    for (xs) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
    const x = try rig.input(std.mem.sliceAsBytes(xs));
    const ids = [_]u32{ 0, 1, 0, 1 };
    const wts_h = [_]f32{ 0.7, 0.3, 0.6, 0.4 };
    const picks = try rig.input(std.mem.sliceAsBytes(&ids));
    const wts = try rig.input(std.mem.sliceAsBytes(&wts_h));
    const sact = try rig.output(max_r * EW * 2);
    const sactq = try rig.output(max_r * EW * 2);
    const sout = try rig.output(max_r * H * 2);
    const out_seq = try rig.output(max_r * H * 2);
    const out_fast = try rig.output(max_r * H * 2);
    const out_rest = try rig.output(max_r * H * 2);
    const sc = try rig.scratch(1 << 20);
    const Pair = struct { w1: x3.Matrix, w3: x3.Matrix };
    const pairs = [_]Pair{ .{ .w1 = w_h10, .w3 = w_h6 }, .{ .w1 = w_h10, .w3 = w_h8 }, .{ .w1 = w_h6, .w3 = w_h10 } };
    for (pairs) |pair| {
        for ([_]u32{ 1, 4 }) |rc| {
            const ob = @as(usize, rc) * H * 2;
            {
                const p0 = rig.begin();
                useExperts(p0.e, &gate, &up, &down);
                try lane.gateUp(pipes, p0.e, pair.w1, pair.w3, gRef(x), gRef(sact), gRef(sactq), rc, 30.0, gRef(sc));
                try lane.proj(pipes, p0.e, w2, gRef(sactq), gRef(sout), rc, false, gRef(sc));
                try lane.expertsFast(&pipes.fast.?, p0.e, gRef(x), t, gRef(picks), gRef(wts), gRef(sout), gRef(out_seq), gRef(sc), rc, H, EW, topk, 30.0, true);
                try rig.finish(p0);
            }
            {
                const p1 = beginConcurrent(rig);
                useExperts(p1.e, &gate, &up, &down);
                try lane.moeFastDecode(pipes, p1.e, pair.w1, pair.w3, w2, t, gRef(x), gRef(picks), gRef(wts), gRef(sact), gRef(sactq), gRef(sout), gRef(out_fast), gRef(sc), rc, H, EW, topk, 30.0);
                try rig.finish(p1);
            }
            try expectBits("mixed_moe_fast", rig.bytes(out_fast, ob), rig.bytes(out_seq, ob), false);
            {
                const p2 = beginConcurrent(rig);
                useExperts(p2.e, &gate, &up, &down);
                const oz_gu = pipes.ozaki != null and oz.small.eligible(pair.w1, rc) and oz.small.eligible(pair.w3, rc);
                try std.testing.expect(!oz_gu);
                const sv = try lane.fastDecodeSharedViews(pair.w1, w2, gRef(sc), rc, H, EW, topk);
                const ep1 = try lane.fastDecodeSumsStart(pipes, p2.e, pair.w1, gRef(x), sv.sg, rc, 0, oz_gu);
                p2.e.barrier();
                const ep3 = try lane.fastDecodeSumsStart(pipes, p2.e, pair.w3, gRef(x), sv.su, rc, 1, oz_gu);
                p2.e.barrier();
                try std.testing.expectEqual(@as(u32, 0), ep1);
                try std.testing.expectEqual(@as(u32, 0), ep3);
                try lane.moeFastDecodeRestPost(pipes, p2.e, pair.w1, pair.w3, w2, t, gRef(x), gRef(picks), gRef(wts), gRef(sact), gRef(sactq), gRef(sout), gRef(out_rest), gRef(sc), rc, H, EW, topk, 30.0, null);
                try rig.finish(p2);
            }
            try expectBits("mixed_moe_rest", rig.bytes(out_rest, ob), rig.bytes(out_seq, ob), false);
        }
    }
    // Verify shared_ep[0..1] is cleared if moeFastDecodeRestPost fails before consuming epochs.
    {
        const tiny_sc = try rig.scratch(64);
        const pass = beginConcurrent(rig);
        const sv = try lane.fastDecodeSharedViews(w_h10, w2, gRef(sc), 1, H, EW, topk);
        const ep1 = try lane.fastDecodeSumsStart(pipes, pass.e, w_h10, gRef(x), sv.sg, 1, 0, true);
        const ep3 = try lane.fastDecodeSumsStart(pipes, pass.e, w_h10b, gRef(x), sv.su, 1, 1, true);
        try std.testing.expect(ep1 != 0 and ep3 != 0);
        const res = lane.moeFastDecodeRestPost(pipes, pass.e, w_h10, w_h10b, w2, t, gRef(x), gRef(picks), gRef(wts), gRef(sact), gRef(sactq), gRef(sout), gRef(out_rest), gRef(tiny_sc), 1, H, EW, topk, 30.0, null);
        try std.testing.expectError(error.UnsupportedExl3FastDecode, res);
        try std.testing.expectEqual(@as(u32, 0), pipes.ozaki.?.small_pipes.takeSharedEpoch(0));
        try std.testing.expectEqual(@as(u32, 0), pipes.ozaki.?.small_pipes.takeSharedEpoch(1));
        try rig.finish(pass);
    }
}

fn testNonOzakiWaveBatchAndDefensiveChecks(a: std.mem.Allocator, pipes: *const lane.Pipes, rig: *rig_.Rig, sc: rig_.Ref) !void {
    const K: usize = 256;
    const N: usize = 128;
    const m6 = try makeMatrix(a, rig, K, N, 6, 0xE501);
    const m8 = try makeMatrix(a, rig, K, N, 8, 0xE502);
    const m10 = try makeMatrix(a, rig, K, N, 10, 0xE503);
    var prng = std.Random.DefaultPrng.init(0xE504);
    const xs = try a.alloc(u16, 64 * K);
    defer a.free(xs);
    for (xs) |*v| v.* = c.toBf16(prng.random().float(f32) * 2.0 - 1.0);
    const x = try rig.input(std.mem.sliceAsBytes(xs));
    const y6 = try rig.output(4 * N * 2);
    const y8 = try rig.output(4 * N * 2);
    const ref6 = try rig.output(4 * N * 2);
    const ref8 = try rig.output(4 * N * 2);
    const items = [_]lane.Wave{ .{ .m = m6, .in = gRef(x), .out = gRef(y6) }, .{ .m = m8, .in = gRef(x), .out = gRef(y8) } };
    {
        const p0 = rig.begin();
        try lane.proj(pipes, p0.e, m6, gRef(x), gRef(ref6), 4, false, gRef(sc));
        try lane.proj(pipes, p0.e, m8, gRef(x), gRef(ref8), 4, false, gRef(sc));
        try rig.finish(p0);
    }
    {
        const p1 = beginConcurrent(rig);
        try lane.projWaveBatch(pipes, p1.e, &items, 4, gRef(sc), true);
        try rig.finish(p1);
    }
    try expectBits("h6_wavebatch", rig.bytes(y6, 4 * N * 2), rig.bytes(ref6, 4 * N * 2), false);
    try expectBits("h8_wavebatch", rig.bytes(y8, 4 * N * 2), rig.bytes(ref8, 4 * N * 2), false);
    // Defensive checks: aliased x/y in encodeDense and undersized y in encodeSwiGLU.
    {
        const pass = rig.begin();
        const rs64: x3.Rows = .{ .count = 64, .x_stride = K, .y_stride = N, .output = .bf16 };
        const alias_res = oz.encodeDense(&pipes.ozaki.?, pass.e, m10, view(x), view(x), 64, rs64);
        try std.testing.expectError(error.AliasedExl3View, alias_res);
        const tiny_y = try rig.output(16);
        const sg = view(sc);
        const su: x3.View = .{ .buffer = sc.buf, .offset = sc.off + 4 * N * 4 };
        const sw_y = oz.small.encodeSwiGLU(&pipes.ozaki.?.small_pipes, pass.e, m10, m10, view(x), sg, su, view(tiny_y), view(y6), 4, 10.0, 0, 1, 1, 1);
        try std.testing.expectError(error.InvalidExl3View, sw_y);
        const sw_yq = oz.small.encodeSwiGLU(&pipes.ozaki.?.small_pipes, pass.e, m10, m10, view(x), sg, su, view(y6), view(tiny_y), 4, 10.0, 0, 1, 1, 1);
        try std.testing.expectError(error.InvalidExl3View, sw_yq);
        var bad_sv = m10;
        bad_sv.svh = view(tiny_y);
        try std.testing.expectError(error.InvalidExl3View, oz.small.encodeSwiGLU(&pipes.ozaki.?.small_pipes, pass.e, bad_sv, m10, view(x), sg, su, view(y6), view(y8), 4, 10.0, 0, 1, 1, 1));
        var bad_bias = m10;
        bad_bias.bias = view(tiny_y);
        try std.testing.expectError(error.InvalidExl3View, oz.small.encodeSwiGLU(&pipes.ozaki.?.small_pipes, pass.e, m10, bad_bias, view(x), sg, su, view(y6), view(y8), 4, 10.0, 0, 1, 1, 1));
        try rig.finish(pass);
    }
}

fn testConcurrentPr2BatchAndWide(a: std.mem.Allocator, pipes: *const lane.Pipes, rig: *rig_.Rig, sc: rig_.Ref) !void {
    const K: usize = 256;
    const N: usize = 128;
    const m0 = try makeMatrix(a, rig, K, N, 10, 0xF101);
    const m1 = try makeMatrix(a, rig, K, N, 10, 0xF102);
    const m_wide = try makeMatrix(a, rig, 128, 16384, 10, 0xF103);
    const x_h = try a.alloc(u16, 64 * K);
    defer a.free(x_h);
    fillLossyRows(x_h, 64, K, 0xF104);
    const x = try rig.input(std.mem.sliceAsBytes(x_h));
    // Back-to-back projBatch (encodeDenseBatch) on one .concurrent encoder with lossy/non-finite rows.
    const b64 = 64 * N * 2;
    var bufs: [6]rig_.Ref = undefined;
    for (&bufs) |*b| b.* = try rig.output(b64);
    const r0, const r1, const y0, const y1, const y2, const y3 = .{ bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5] };
    const p_ref = rig.begin();
    try lane.proj(pipes, p_ref.e, m0, gRef(x), gRef(r0), 64, false, gRef(sc));
    try lane.proj(pipes, p_ref.e, m1, gRef(x), gRef(r1), 64, false, gRef(sc));
    try rig.finish(p_ref);
    const ms = [_]x3.Matrix{ m0, m1 };
    const ins = [_]@FieldType(lane.Wave, "in"){ gRef(x), gRef(x) };
    for (0..4) |_| {
        @memset(rig.bytes(y0, b64), 0xAA);
        @memset(rig.bytes(y1, b64), 0xAA);
        const pass = beginConcurrent(rig);
        try std.testing.expect(try lane.projBatch(pipes, pass.e, &ms, &ins, &.{ gRef(y0), gRef(y1) }, 64, false));
        try std.testing.expect(try lane.projBatch(pipes, pass.e, &ms, &ins, &.{ gRef(y2), gRef(y3) }, 64, false));
        try rig.finish(pass);
        try expectBits("pb0", rig.bytes(y0, b64), rig.bytes(r0, b64), false);
        try expectBits("pb1", rig.bytes(y1, b64), rig.bytes(r1, b64), false);
        try expectBits("pb2", rig.bytes(y2, b64), rig.bytes(r0, b64), false);
        try expectBits("pb3", rig.bytes(y3, b64), rig.bytes(r1, b64), false);
    }
    // Back-to-back projWaveBatch(trail_barrier=false) + wideR1(trail_barrier=false) on .concurrent.
    for ([_]u32{ 1, 4 }) |rc| {
        const bytes = @as(usize, rc) * N * 2;
        const p0 = rig.begin();
        try lane.proj(pipes, p0.e, m0, gRef(x), gRef(r0), rc, false, gRef(sc));
        try lane.proj(pipes, p0.e, m1, gRef(x), gRef(r1), rc, false, gRef(sc));
        try rig.finish(p0);
        const w1 = [_]lane.Wave{ .{ .m = m0, .in = gRef(x), .out = gRef(y0) }, .{ .m = m1, .in = gRef(x), .out = gRef(y1) } };
        const w2 = [_]lane.Wave{ .{ .m = m0, .in = gRef(x), .out = gRef(y2) }, .{ .m = m1, .in = gRef(x), .out = gRef(y3) } };
        for (0..8) |_| {
            const pass = beginConcurrent(rig);
            try lane.projWaveBatch(pipes, pass.e, &w1, rc, gRef(sc), false);
            try lane.projWaveBatch(pipes, pass.e, &w2, rc, gRef(sc), false);
            try rig.finish(pass);
            try expectBits("wb0", rig.bytes(y0, bytes), rig.bytes(r0, bytes), false);
            try expectBits("wb3", rig.bytes(y3, bytes), rig.bytes(r1, bytes), false);
        }
    }
    const rw = try rig.output(16384 * 2);
    const yw1 = try rig.output(16384 * 2);
    const yw2 = try rig.output(16384 * 2);
    {
        const p0 = rig.begin();
        try lane.proj(pipes, p0.e, m_wide, gRef(x), gRef(rw), 1, false, gRef(sc));
        try rig.finish(p0);
    }
    for (0..6) |_| {
        const pass = beginConcurrent(rig);
        try oz.small.small_batch.encodeWideR1(&pipes.ozaki.?.small_pipes, pass.e, m_wide, view(x), view(yw1), view(sc), false, false);
        try oz.small.small_batch.encodeWideR1(&pipes.ozaki.?.small_pipes, pass.e, m_wide, view(x), view(yw2), view(sc), false, false);
        try rig.finish(pass);
        try expectBits("wr1_a", rig.bytes(yw1, 16384 * 2), rig.bytes(rw, 16384 * 2), false);
        try expectBits("wr1_b", rig.bytes(yw2, 16384 * 2), rig.bytes(rw, 16384 * 2), false);
    }
    // Defensive aliasing checks for PR #2 dense batch and wide-r1 entry points.
    const pass = rig.begin();
    const rs64: x3.Rows = .{ .count = 64, .x_stride = K, .y_stride = N, .output = .bf16 };
    try std.testing.expectError(error.AliasedExl3View, oz.encodeDenseBatch(&pipes.ozaki.?, pass.e, &ms, &.{ view(x), view(x) }, &.{ view(x), view(y1) }, 64, rs64));
    try std.testing.expectError(error.AliasedExl3View, oz.small.small_batch.encodeWideR1(&pipes.ozaki.?.small_pipes, pass.e, m_wide, view(x), view(x), view(sc), false, true));
    try rig.finish(pass);
}

fn testConcurrentPr2MoeSmallAndMixed(a: std.mem.Allocator, device: mtl.Device, pipes: *const lane.Pipes, rig: *rig_.Rig, sc: rig_.Ref) !void {
    const H: u32 = 256;
    const EW: u32 = 128;
    const count: u32 = 2;
    const topk: u32 = 2;
    const rows: u32 = 4;
    const om = &pipes.ozaki_moe.?;
    const w1 = try makeMatrix(a, rig, H, EW, 10, 0xF201);
    const w3 = try makeMatrix(a, rig, H, EW, 10, 0xF202);
    const w2 = try makeMatrix(a, rig, EW, H, 10, 0xF203);
    var gate: [2]x3.Matrix = undefined;
    var up: [2]x3.Matrix = undefined;
    var down: [2]x3.Matrix = undefined;
    const ws = [2]u16{ 5, 6 };
    for (0..count) |i| {
        gate[i] = try makeMatrix(a, rig, H, EW, ws[i], 0xF210 + i);
        up[i] = try makeMatrix(a, rig, H, EW, ws[1 - i], 0xF220 + i);
        down[i] = try makeMatrix(a, rig, EW, H, ws[i], 0xF230 + i);
    }
    const bad_m = try makeMatrix(a, rig, H, EW, 4, 0xF23F);
    const one = @sizeOf(x3.ExpertDescriptor);
    const g_b = try device.buffer(count * one, mtl.ResourceOptions.shared);
    defer g_b.deinit();
    const u_b = try device.buffer(count * one, mtl.ResourceOptions.shared);
    defer u_b.deinit();
    const d_b = try device.buffer(count * one, mtl.ResourceOptions.shared);
    defer d_b.deinit();
    const bad_b = try device.buffer(count * one, mtl.ResourceOptions.shared);
    defer bad_b.deinit();
    for (0..count) |i| {
        g_b.slice(x3.ExpertDescriptor, count)[i] = try x3.descriptor(gate[i]);
        u_b.slice(x3.ExpertDescriptor, count)[i] = try x3.descriptor(up[i]);
        d_b.slice(x3.ExpertDescriptor, count)[i] = try x3.descriptor(down[i]);
    }
    bad_b.slice(x3.ExpertDescriptor, count)[0] = try x3.descriptor(bad_m);
    bad_b.slice(x3.ExpertDescriptor, count)[1] = try x3.descriptor(gate[1]);
    const t: lane.ExpertTables = .{ .gate = .{ .buf = g_b }, .up = .{ .buf = u_b }, .down = .{ .buf = d_b }, .count = count };
    const t_bad: lane.ExpertTables = .{ .gate = .{ .buf = bad_b }, .up = .{ .buf = u_b }, .down = .{ .buf = d_b }, .count = count };
    // Mixed h4/h6 routed pack cleanly falls back (null / false) without error.
    try std.testing.expect(lane.ozaki_moe_lane.classify(t_bad, H, EW, topk) == null);
    const x_h = try a.alloc(u16, rows * H);
    defer a.free(x_h);
    fillLossyRows(x_h, rows, H, 0xF240);
    const x_l = try rig.input(std.mem.sliceAsBytes(x_h));
    const picks = try rig.input(std.mem.sliceAsBytes(&[_]u32{ 0, 1, 1, 0, 0, 1, 1, 0 }));
    const wts = try rig.input(std.mem.sliceAsBytes(&[_]f32{ 0.6, 0.4, 0.5, 0.5, 0.7, 0.3, 0.2, 0.8 }));
    const res = try rig.output(rows * 4 * H * 2);
    const post = try rig.output(rows * 4 * 4);
    const comb = try rig.output(rows * 16 * 4);
    @memset(rig.bytes(res, rows * 4 * H * 2), 0x3C);
    @memset(rig.bytes(post, rows * 4 * 4), 0);
    @memset(rig.bytes(comb, rows * 16 * 4), 0);
    const sact = try rig.output(rows * EW * 2);
    const sactq = try rig.output(rows * EW * 2);
    const sout = try rig.output(rows * H * 2);
    const yr = try rig.output(rows * H * 4);
    const ry = try rig.output(rows * H * 2);
    const rh = try rig.output(rows * 4 * H * 2);
    const y1 = try rig.output(rows * H * 2);
    const h1 = try rig.output(rows * 4 * H * 2);
    const y2 = try rig.output(rows * H * 2);
    const h2 = try rig.output(rows * 4 * H * 2);
    const hc_ref: lane.HcPost = .{ .res = view(res), .post = view(post), .comb = view(comb), .out = view(rh) };
    const hc1: lane.HcPost = .{ .res = view(res), .post = view(post), .comb = view(comb), .out = view(h1) };
    const hc2: lane.HcPost = .{ .res = view(res), .post = view(post), .comb = view(comb), .out = view(h2) };
    const fix0 = om.small_pipes.fixupSlots();
    {
        const p0 = rig.begin();
        try std.testing.expect(!(try lane.ozaki_moe_lane.promptEncode(om, p0.e, gRef(x_l), t_bad, gRef(picks), gRef(wts), gRef(wts), gRef(yr), gRef(sc), rows, H, EW, topk, 30.0)));
        for (0..count) |i| {
            x3.useMatrix(p0.e, gate[i]);
            x3.useMatrix(p0.e, up[i]);
            x3.useMatrix(p0.e, down[i]);
        }
        try lane.gateUp(pipes, p0.e, w1, w3, gRef(x_l), gRef(sact), gRef(sactq), rows, 30.0, gRef(sc));
        try lane.ozaki_moe_lane.decodeRestPost(&pipes.ozaki.?.small_pipes, &om.small_pipes, p0.e, w1, w3, w2, t, gRef(x_l), gRef(picks), gRef(wts), gRef(sact), gRef(sactq), gRef(sout), gRef(ry), gRef(sc), rows, H, EW, topk, 30.0, hc_ref);
        try rig.finish(p0);
    }
    try std.testing.expect(om.small_pipes.fixupSlots() > fix0);
    // Back-to-back decodeRestPost(hc!=null) + encodeRouted(hc!=null) on one .concurrent encoder reusing sc.
    for (0..6) |_| {
        @memset(rig.bytes(y1, rows * H * 2), 0xAA);
        @memset(rig.bytes(h2, rows * 4 * H * 2), 0xAA);
        const pass = beginConcurrent(rig);
        for (0..count) |i| {
            x3.useMatrix(pass.e, gate[i]);
            x3.useMatrix(pass.e, up[i]);
            x3.useMatrix(pass.e, down[i]);
        }
        try lane.ozaki_moe_lane.decodeRestPost(&pipes.ozaki.?.small_pipes, &om.small_pipes, pass.e, w1, w3, w2, t, gRef(x_l), gRef(picks), gRef(wts), gRef(sact), gRef(sactq), gRef(sout), gRef(y1), gRef(sc), rows, H, EW, topk, 30.0, hc1);
        try lane.ozaki_moe_lane.decodeRestPost(&pipes.ozaki.?.small_pipes, &om.small_pipes, pass.e, w1, w3, w2, t, gRef(x_l), gRef(picks), gRef(wts), gRef(sact), gRef(sactq), gRef(sout), gRef(y2), gRef(sc), rows, H, EW, topk, 30.0, hc2);
        try rig.finish(pass);
        try expectBits("moe_y1", rig.bytes(y1, rows * H * 2), rig.bytes(ry, rows * H * 2), false);
        try expectBits("moe_h1", rig.bytes(h1, rows * 4 * H * 2), rig.bytes(rh, rows * 4 * H * 2), false);
        try expectBits("moe_y2", rig.bytes(y2, rows * H * 2), rig.bytes(ry, rows * H * 2), false);
        try expectBits("moe_h2", rig.bytes(h2, rows * 4 * H * 2), rig.bytes(rh, rows * 4 * H * 2), false);
    }
    // Defensive bounds/aliasing checks on encodeRouted and encodeGemms.
    const tiny = try rig.output(16);
    const bad_hc: oz_moe_s.HcPost = .{ .res = view(res), .post = view(post), .comb = view(comb), .out = view(tiny) };
    const p2 = rig.begin();
    try std.testing.expectError(error.AliasedExl3View, oz_moe_s.encodeRouted(&om.small_pipes, p2.e, view(x_l), view(picks), view(wts), .{ .buffer = g_b }, .{ .buffer = u_b }, .{ .buffer = d_b }, null, view(x_l), view(sc), rows, H, EW, topk, count, 30.0, true, null));
    try std.testing.expectError(error.InvalidExl3View, oz_moe_s.encodeRouted(&om.small_pipes, p2.e, view(x_l), view(picks), view(wts), .{ .buffer = g_b }, .{ .buffer = u_b }, .{ .buffer = d_b }, null, view(y1), view(sc), rows, H, EW, topk, count, 30.0, true, bad_hc));
    try std.testing.expectError(error.InvalidExl3View, oz_moe.encodeGemms(om, p2.e, view(x_l), view(tiny), count, rows * topk, H, EW, topk, 0, 0, rows * topk));
    try rig.finish(p2);
}

pub fn runRegressionTests(a: std.mem.Allocator, device: mtl.Device, rig: *rig_.Rig) !void {
    var pipes = try lane.Pipes.loadWith(device, .{ .fast_moe = true, .moe128 = false, .prefill_ozaki = true, .fast_decode = true });
    defer pipes.deinit();
    const sc = try rig.scratch(4 << 20);
    try testConcurrentProjWaveClean(a, &pipes, rig, sc);
    try testConcurrentProjWaveLossyWideToNarrow(a, &pipes, rig, sc);
    try testConcurrentFastDecodeSums(a, &pipes, rig);
    try testMixedWidthSharedExpertsAndCleanup(a, device, &pipes, rig);
    try testNonOzakiWaveBatchAndDefensiveChecks(a, &pipes, rig, sc);
    try testConcurrentPr2BatchAndWide(a, &pipes, rig, sc);
    try testConcurrentPr2MoeSmallAndMixed(a, device, &pipes, rig, sc);
}
