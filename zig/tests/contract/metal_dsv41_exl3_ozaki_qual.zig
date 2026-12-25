//! Ozaki-II production qualification across rows = 1..N, witness, OOM fallback, and flag-off zero-alloc.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("ozaki_ref.zig");
const oz_math = @import("metal_dsv41_exl3_ozaki_math.zig");
const oz_conc = @import("metal_dsv41_exl3_ozaki_concurrent.zig");
const c = contract.spec;

const x3 = tf.exl3_projection;
const oz = tf.exl3_ozaki;
const lane = tf.dsv41_metal.exl3_lane;

fn view(r: rig_.Ref) x3.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

fn gRef(r: rig_.Ref) @FieldType(lane.Wave, "in") {
    return .{ .buf = r.buf, .off = r.off };
}
fn offRef(r: rig_.Ref, bytes: usize) rig_.Ref {
    return .{ .buf = r.buf, .off = r.off + bytes };
}

const Kind = enum { gauss, heavy, hdr3, cancel3, zero, neg_zero, nan, snan, inf, neg_inf };
const kinds = [_]Kind{ .gauss, .heavy, .hdr3, .cancel3, .zero, .neg_zero, .nan, .snan, .inf, .neg_inf };

fn kindName(k: Kind) []const u8 {
    return switch (k) {
        .gauss => "gauss",
        .heavy => "heavy",
        .hdr3 => "hdr1e3",
        .cancel3 => "cancel1e3",
        .zero => "zero",
        .neg_zero => "neg_zero",
        .nan => "nan",
        .snan => "snan",
        .inf => "inf",
        .neg_inf => "neg_inf",
    };
}

fn fillKind(k: Kind, rng: std.Random, out: []u16) void {
    @memset(out, 0);
    for (out, 0..) |*v, i| {
        const u = rng.float(f32) * 2.0 - 1.0;
        v.* = switch (k) {
            .neg_zero => 0x8000,
            .snan => if (i == 7) @as(u16, 0x7F81) else c.toBf16(u),
            .neg_inf => if (i == 9) @as(u16, 0xFF80) else c.toBf16(u),
            else => c.toBf16(switch (k) {
                .zero => 0.0,
                .gauss => u,
                .heavy => u / (@abs(u) + 0.02),
                .hdr3 => if (i % 97 == 0) (if ((i / 97) % 2 == 0) @as(f32, 1e3) else -1e3) else (if (u >= 0) @as(f32, 1.0) else -1.0),
                .cancel3 => if (i % 2 == 0) @as(f32, 1e3) else -1e3,
                .nan => if (i == 3) std.math.nan(f32) else u,
                .inf => if (i == 5) std.math.inf(f32) else u,
                .neg_zero, .snan, .neg_inf => unreachable,
            }),
        };
    }
}

fn ceilLog2Pos(v: f32) i32 {
    if (v <= 0) return 0;
    const bits: u32 = @bitCast(v);
    const e: i32 = @as(i32, @intCast((bits >> 23) & 0xFF)) - 127;
    return e + @intFromBool((bits & 0x7FFFFF) != 0);
}

const LaneLoss = struct { lane0_zero: bool, lane0_lossy: bool, nonzero_lossy: bool };

fn laneLoss(a: std.mem.Allocator, rows: usize, kk: usize, x_h: []const u16, su: []const u16, su_signs: bool) !LaneLoss {
    const xr = try ref.rotInHalf(a, rows, kk, x_h, su, su_signs);
    defer a.free(xr);
    var out: LaneLoss = .{ .lane0_zero = true, .lane0_lossy = false, .nonzero_lossy = false };
    for (0..rows) |r| {
        var amax: f32 = 0;
        for (xr[r * kk ..][0..kk]) |h| amax = @max(amax, @abs(@as(f32, @floatCast(h))));
        const e = ceilLog2Pos(amax);
        const sv = std.math.ldexp(@as(f32, 1.0), 30 - e);
        for (0..kk) |i| {
            const h = xr[r * kk + i];
            const s = @as(f32, @floatCast(h)) * sv;
            const lossy = @trunc(s) != s;
            if (i % 128 == 0) {
                if (h != 0.0) out.lane0_zero = false;
                if (lossy) out.lane0_lossy = true;
            } else if (lossy) out.nonzero_lossy = true;
        }
    }
    return out;
}

fn fillWitnessRow(row: []u16) void {
    @memset(row, 0);
    row[1] = c.toBf16(32768.0);
    row[2] = c.toBf16(-32768.0);
    if (row.len > 128) {
        for (128..@min(row.len, 256)) |i| row[i] = c.toBf16(-0.00000762939453125);
        row[128] = c.toBf16(0.00096893310546875);
    }
}

fn exactBytes(
    a: std.mem.Allocator,
    rows: usize,
    k: usize,
    n: usize,
    x_h: []const u16,
    su_h: []const u16,
    su_signs: bool,
    w_h: []const f16,
    sv_h: []const u16,
    sv_signs: bool,
    bias_h: ?[]const f16,
    f32_out: bool,
    out_bytes: []u8,
) !void {
    const xr = try ref.rotInHalf(a, rows, k, x_h, su_h, su_signs);
    defer a.free(xr);
    const sums = try a.alloc(f32, rows * n);
    defer a.free(sums);
    for (0..rows) |r| {
        var nf = false;
        for (xr[r * k ..][0..k]) |h| if (!std.math.isFinite(@as(f32, @floatCast(h)))) {
            nf = true;
            break;
        };
        if (nf) {
            ref.nonFiniteSumsF32(1, k, n, xr[r * k ..][0..k], w_h, sums[r * n ..][0..n]);
        } else {
            try ref.exactSumsF32(a, 1, k, n, xr[r * k ..][0..k], w_h, sums[r * n ..][0..n]);
        }
    }
    ref.finalExact(rows, n, sums, sv_h, sv_signs, bias_h, f32_out, out_bytes);
}

fn expectExactEqual(label: []const u8, got: []const u8, want: []const u8, f32_out: bool) !void {
    if (std.mem.eql(u8, got, want)) return;
    // Allow differing NaN quiet payloads only when both elements are NaN; every finite/Inf bit must match 100%.
    if (f32_out) {
        const n = got.len / 4;
        for (0..n) |i| {
            const gb = std.mem.readInt(u32, got[4 * i ..][0..4], .little);
            const wb = std.mem.readInt(u32, want[4 * i ..][0..4], .little);
            const gn = (gb & 0x7F800000) == 0x7F800000 and (gb & 0x7FFFFF) != 0;
            const wn = (wb & 0x7F800000) == 0x7F800000 and (wb & 0x7FFFFF) != 0;
            if (gn and wn) continue;
            if (gb != wb) {
                std.debug.print("MISMATCH {s} f32 idx={d} got=0x{x:0>8} want=0x{x:0>8}\n", .{ label, i, gb, wb });
                return error.ExactMismatch;
            }
        }
    } else {
        const n = got.len / 2;
        for (0..n) |i| {
            const gb = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
            const wb = std.mem.readInt(u16, want[2 * i ..][0..2], .little);
            const gn = (gb & 0x7F80) == 0x7F80 and (gb & 0x7F) != 0;
            const wn = (wb & 0x7F80) == 0x7F80 and (wb & 0x7F) != 0;
            if (gn and wn) continue;
            if (gb != wb) {
                std.debug.print("MISMATCH {s} bf16 idx={d} got=0x{x:0>4} want=0x{x:0>4}\n", .{ label, i, gb, wb });
                return error.ExactMismatch;
            }
        }
    }
}

test "ozaki qual: mul1 LUT, production rows 1..128 exact, witness, OOM fallback, and flag-off" {
    const a = std.heap.page_allocator;
    const device = try mtl.Device.init();
    defer device.deinit();
    if (!device.tensorUnits()) return error.SkipZigTest;
    const queue = try device.queue();
    defer queue.deinit();
    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();

    // 0. Exhaustive 65,536-state GPU mul1 ALU + int96 add/carry/RNE boundary proofs.
    try oz_math.runGpuMathProofs(a, device, &rig);
    try oz_conc.runRegressionTests(a, device, &rig);

    // 1. Flag-off null-pipeline / zero-allocation check.
    var off_pipes = try lane.Pipes.loadWith(device, .{ .prefill_ozaki = false });
    defer off_pipes.deinit();
    try std.testing.expect(off_pipes.ozaki == null);

    // 2. Host-side constant-grid LUT check: all 65,536 mul1 states + all 1,021 w_int entries.
    var lut_s: [8 * 1024]i8 = undefined;
    var lut_p: [1024]u64 = undefined;
    var w_int: [1024]i32 = undefined;
    x3.format.buildMul1Luts(&lut_s, &lut_p);
    x3.format.buildMul1WeightInt(&w_int);
    for (0..65536) |s| {
        const sum = x3.format.mul1Sum(@intCast(s));
        try std.testing.expect(sum <= 1020);
        const lhs = @as(f64, @floatFromInt(w_int[sum])) * std.math.ldexp(@as(f64, 1.0), -17);
        try std.testing.expectEqual(@as(f64, @floatCast(x3.format.mul1WeightF16(sum))), lhs);
        for (0..8) |plane| {
            const want = x3.format.centeredResidue(w_int[sum], @intCast(x3.format.mul1_lut_moduli[plane]));
            try std.testing.expectEqual(want, lut_s[plane * 1024 + sum]);
        }
    }

    // 3. OOM scratch fallback on fresh pipes (rows = 64 matches rows = 1 bit-for-bit, zero scratch allocated).
    {
        const saved = oz.scratch_allocs_before_failure;
        defer oz.scratch_allocs_before_failure = saved;
        oz.scratch_allocs_before_failure = 0;
        var oom_pipes = try lane.Pipes.loadWith(device, .{ .prefill_ozaki = true });
        defer oom_pipes.deinit();
        try std.testing.expect(oom_pipes.ozaki != null);
        const K: usize = 256;
        const N: usize = 128;
        const w = x3.format.Width{ .halves = 10 };
        const tb = w.tileWords() * 2;
        const tr_h = try a.alloc(i16, (K / 16) * (N / 16) * w.tileWords());
        defer a.free(tr_h);
        var rng = std.Random.DefaultPrng.init(0xC0DE);
        for (tr_h) |*v| v.* = rng.random().int(i16);
        const su_h = try a.alloc(u16, K);
        defer a.free(su_h);
        const sv_h = try a.alloc(u16, N);
        defer a.free(sv_h);
        @memset(su_h, 0x3C00);
        @memset(sv_h, 0x3C00);
        const x_h = try a.alloc(u16, 64 * K);
        defer a.free(x_h);
        fillKind(.gauss, rng.random(), x_h);
        const tr = try rig.input(std.mem.sliceAsBytes(tr_h));
        const su = try rig.input(std.mem.sliceAsBytes(su_h));
        const sv = try rig.input(std.mem.sliceAsBytes(sv_h));
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const m: x3.Matrix = .{ .trellis = view(tr), .suh = view(su), .svh = view(sv), .k = K, .n = N, .width = w, .codebook = .mul1, .tile_k_stride = (N / 16) * tb, .tile_n_stride = tb };
        const sc = try rig.scratch(1 << 20);
        for ([_]bool{ false, true }) |f32_out| {
            const ob: usize = if (f32_out) 4 else 2;
            const y64 = try rig.output(64 * N * ob);
            const y1 = try rig.output(N * ob);
            const pass = rig.begin();
            try lane.proj(&oom_pipes, pass.e, m, gRef(x), gRef(y64), 64, f32_out, gRef(sc));
            try lane.proj(&oom_pipes, pass.e, m, gRef(x), gRef(y1), 1, f32_out, gRef(sc));
            try rig.finish(pass);
            try std.testing.expect(oom_pipes.ozaki.?.state.scratch == null);
            try expectExactEqual("oom_64_vs_1", rig.bytes(y64, N * ob), rig.bytes(y1, N * ob), f32_out);
        }
    }

    // 4. Full production lane.proj matrix across rows = 1, 2, 7, 8, 9, 63, 64, 65, 128.
    var pipes = try lane.Pipes.loadWith(device, .{ .prefill_ozaki = true });
    defer pipes.deinit();
    const sc = try rig.scratch(4 << 20);
    const K: usize = 256;
    const N: usize = 128;
    const row_counts = [_]u32{ 1, 2, 4, 8, 9, 63, 64, 65, 128 };
    var prng = std.Random.DefaultPrng.init(0x51A7);
    var diag_fp64_max_ulp: u32 = 0;

    for ([_]u16{ 10, 12 }) |halves| {
        const w = x3.format.Width{ .halves = halves };
        const tb = w.tileWords() * 2;
        const tr_h = try a.alloc(i16, (K / 16) * (N / 16) * w.tileWords());
        defer a.free(tr_h);
        for (tr_h) |*v| v.* = prng.random().int(i16);
        const w_h = try a.alloc(f16, K * N);
        defer a.free(w_h);
        x3.format.unpack(w, .mul1, tr_h, K / 16, N / 16, w_h);
        for ([_]bool{ false, true }) |shifted| {
            const tr0 = try rig.input(std.mem.sliceAsBytes(tr_h));
            const tr = if (shifted) offRef(tr0, 2) else tr0;
            if (shifted) @memcpy(rig.bytes(tr, std.mem.sliceAsBytes(tr_h).len), std.mem.sliceAsBytes(tr_h));
            const signs_mode = shifted;
            const su_h = try a.alloc(u16, K);
            defer a.free(su_h);
            const sv_h = try a.alloc(u16, N);
            defer a.free(sv_h);
            if (signs_mode) {
                for (su_h, 0..) |*v, i| v.* = @truncate((i *% 0x9E37) ^ 0x55AA);
                for (sv_h, 0..) |*v, i| v.* = @truncate((i *% 0x7F4A) ^ 0x33CC);
            } else {
                @memset(su_h, 0x3C00);
                @memset(sv_h, 0x3C00);
            }
            const su = try rig.input(std.mem.sliceAsBytes(su_h));
            const sv = try rig.input(std.mem.sliceAsBytes(sv_h));
            const bias_h = if (halves == 12) try a.alloc(f16, N) else null;
            defer if (bias_h) |bh| a.free(bh);
            if (bias_h) |bh| for (bh, 0..) |*v, i| {
                v.* = @floatCast(@as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.0625);
            };
            const bias_ref = if (bias_h) |bh| try rig.input(std.mem.sliceAsBytes(bh)) else null;
            const m: x3.Matrix = .{
                .trellis = view(tr),
                .suh = view(su),
                .suh_format = if (signs_mode) .packed_signs else .f16,
                .svh = view(sv),
                .svh_format = if (signs_mode) .packed_signs else .f16,
                .bias = if (bias_ref) |br| view(br) else null,
                .k = K,
                .n = N,
                .width = w,
                .codebook = .mul1,
                .tile_k_stride = (N / 16) * tb,
                .tile_n_stride = tb,
            };
            for (kinds) |kind| {
                const max_r: usize = 128;
                const x_h = try a.alloc(u16, max_r * K);
                defer a.free(x_h);
                fillKind(kind, prng.random(), x_h);
                const x = try rig.input(std.mem.sliceAsBytes(x_h));
                for ([_]bool{ false, true }) |f32_out| {
                    const ob: usize = if (f32_out) 4 else 2;
                    const want_all = try a.alloc(u8, max_r * N * ob);
                    defer a.free(want_all);
                    try exactBytes(a, max_r, K, N, x_h, su_h, signs_mode, w_h, sv_h, signs_mode, bias_h, f32_out, want_all);
                    if (kind == .gauss and f32_out and !signs_mode and bias_h == null) {
                        const xr = try ref.rotInHalf(a, 1, K, x_h[0..K], su_h, false);
                        defer a.free(xr);
                        const sf = try a.alloc(f64, N);
                        defer a.free(sf);
                        try ref.sums(a, 1, K, N, xr, w_h, sf);
                        const sr = try a.alloc(f32, N);
                        defer a.free(sr);
                        try ref.exactSumsF32(a, 1, K, N, xr, w_h, sr);
                        const df = ref.diffF32ToF64(std.mem.sliceAsBytes(sr), sf, N);
                        diag_fp64_max_ulp = @max(diag_fp64_max_ulp, df.max_ulp);
                    }
                    for (row_counts) |rc| {
                        const y = try rig.output(@as(usize, rc) * N * ob);
                        const pass = rig.begin();
                        try lane.proj(&pipes, pass.e, m, gRef(x), gRef(y), rc, f32_out, gRef(sc));
                        try rig.finish(pass);
                        try expectExactEqual(kindName(kind), rig.bytes(y, @as(usize, rc) * N * ob), want_all[0 .. @as(usize, rc) * N * ob], f32_out);
                    }
                }
            }
        }
    }

    // 5. Nonzero-lane lossy_coords > 0 witness across rows = 1, 63, 64, 65 (lane 0 strictly clean/zero).
    {
        const w = x3.format.Width{ .halves = 10 };
        const tb = w.tileWords() * 2;
        const tr_h = try a.alloc(i16, (K / 16) * (N / 16) * w.tileWords());
        defer a.free(tr_h);
        @memset(tr_h, 0);
        const w_h = try a.alloc(f16, K * N);
        defer a.free(w_h);
        x3.format.unpack(w, .mul1, tr_h, K / 16, N / 16, w_h);
        const su_h = try a.alloc(u16, K);
        defer a.free(su_h);
        const sv_h = try a.alloc(u16, N);
        defer a.free(sv_h);
        @memset(su_h, 0x3C00);
        @memset(sv_h, 0x3C00);
        const x_h = try a.alloc(u16, 65 * K);
        defer a.free(x_h);
        for (0..65) |r| {
            if (r == 0 or r == 64) {
                fillWitnessRow(x_h[r * K ..][0..K]);
            } else {
                for (x_h[r * K ..][0..K]) |*v| v.* = c.toBf16(1.0);
            }
        }
        const ll = try laneLoss(a, 1, K, x_h[0..K], su_h, false);
        try std.testing.expect(ll.lane0_zero and !ll.lane0_lossy and ll.nonzero_lossy);
        const tr = try rig.input(std.mem.sliceAsBytes(tr_h));
        const su = try rig.input(std.mem.sliceAsBytes(su_h));
        const sv = try rig.input(std.mem.sliceAsBytes(sv_h));
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const m: x3.Matrix = .{ .trellis = view(tr), .suh = view(su), .svh = view(sv), .k = K, .n = N, .width = w, .codebook = .mul1, .tile_k_stride = (N / 16) * tb, .tile_n_stride = tb };
        const before_lossy = pipes.ozaki.?.lossyRows();
        const before_small_fix = pipes.ozaki.?.small_pipes.fixupRows();
        for ([_]bool{ false, true }) |f32_out| {
            const ob: usize = if (f32_out) 4 else 2;
            const want = try a.alloc(u8, 65 * N * ob);
            defer a.free(want);
            try exactBytes(a, 65, K, N, x_h, su_h, false, w_h, sv_h, false, null, f32_out, want);
            var row0_prev: ?[]u8 = null;
            defer if (row0_prev) |rp| a.free(rp);
            for ([_]u32{ 1, 63, 64, 65 }) |rc| {
                const y = try rig.output(@as(usize, rc) * N * ob);
                const pass = rig.begin();
                try lane.proj(&pipes, pass.e, m, gRef(x), gRef(y), rc, f32_out, gRef(sc));
                try rig.finish(pass);
                const got = rig.bytes(y, @as(usize, rc) * N * ob);
                try expectExactEqual("lossy_witness", got, want[0 .. @as(usize, rc) * N * ob], f32_out);
                if (row0_prev) |rp| try std.testing.expectEqualSlices(u8, rp, got[0 .. N * ob]) else {
                    row0_prev = try a.dupe(u8, got[0 .. N * ob]);
                }
            }
        }
        try std.testing.expect(pipes.ozaki.?.lossyRows() > before_lossy);
        try std.testing.expect(pipes.ozaki.?.small_pipes.fixupRows() > before_small_fix);
    }

    // 5b. Cross-SG ex_diff > 3 witness (block 0: 32768/-32768, block 1: 2^-10) on r1/r2/r4 sums + out.
    {
        const w = x3.format.Width{ .halves = 10 };
        const tb = w.tileWords() * 2;
        const tr_h = try a.alloc(i16, (K / 16) * (N / 16) * w.tileWords());
        defer a.free(tr_h);
        @memset(tr_h, 0);
        const w_h = try a.alloc(f16, K * N);
        defer a.free(w_h);
        x3.format.unpack(w, .mul1, tr_h, K / 16, N / 16, w_h);
        const su_h = try a.alloc(u16, K);
        defer a.free(su_h);
        const sv_h = try a.alloc(u16, N);
        defer a.free(sv_h);
        @memset(su_h, 0x3C00);
        @memset(sv_h, 0x3C00);
        const x_h = try a.alloc(u16, 4 * K);
        defer a.free(x_h);
        for (0..4) |r| fillWitnessRow(x_h[r * K ..][0..K]);
        const tr = try rig.input(std.mem.sliceAsBytes(tr_h));
        const su = try rig.input(std.mem.sliceAsBytes(su_h));
        const sv = try rig.input(std.mem.sliceAsBytes(sv_h));
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const m: x3.Matrix = .{ .trellis = view(tr), .suh = view(su), .svh = view(sv), .k = K, .n = N, .width = w, .codebook = .mul1, .tile_k_stride = (N / 16) * tb, .tile_n_stride = tb };
        const want = try a.alloc(u8, 4 * N * 2);
        defer a.free(want);
        try exactBytes(a, 4, K, N, x_h, su_h, false, w_h, sv_h, false, null, false, want);
        const fix0 = pipes.ozaki.?.small_pipes.fixupRows();
        for ([_]u32{ 1, 2, 4 }) |rc| {
            const y = try rig.output(@as(usize, rc) * N * 2);
            const pass = rig.begin();
            try lane.proj(&pipes, pass.e, m, gRef(x), gRef(y), rc, false, gRef(sc));
            try rig.finish(pass);
            try expectExactEqual("ex_diff_small", rig.bytes(y, @as(usize, rc) * N * 2), want[0 .. @as(usize, rc) * N * 2], false);
        }
        try std.testing.expect(pipes.ozaki.?.small_pipes.fixupRows() >= fix0 + 7);
    }

    // 6. K=8192, N=128 cancellation witness (-221/8192 -> BF16 0xbe9c) across rows = 1, 8, 63, 64, 65, 128.
    {
        const WK: usize = 8192;
        const w = x3.format.Width{ .halves = 10 };
        const tb = w.tileWords() * 2;
        const tr_h = try a.alloc(i16, (WK / 16) * (N / 16) * w.tileWords());
        defer a.free(tr_h);
        @memset(tr_h, 0);
        const su_h = try a.alloc(u16, WK);
        defer a.free(su_h);
        const sv_h = try a.alloc(u16, N);
        defer a.free(sv_h);
        @memset(su_h, 0x3C00);
        @memset(sv_h, 0x3C00);
        const x_h = try a.alloc(u16, 128 * WK);
        defer a.free(x_h);
        @memset(x_h, 0);
        for (0..128) |r| {
            const row = x_h[r * WK ..][0..WK];
            row[0] = c.toBf16(32768.0);
            row[128] = c.toBf16(-32768.0);
            row[256] = 0x3A35; // half(0x3a35 * rot) = 2^-14 across 128 coords -> dot = -221/8192 -> BF16 0xbe9c
        }
        const tr = try rig.input(std.mem.sliceAsBytes(tr_h));
        const su = try rig.input(std.mem.sliceAsBytes(su_h));
        const sv = try rig.input(std.mem.sliceAsBytes(sv_h));
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const m: x3.Matrix = .{ .trellis = view(tr), .suh = view(su), .svh = view(sv), .k = WK, .n = N, .width = w, .codebook = .mul1, .tile_k_stride = (N / 16) * tb, .tile_n_stride = tb };
        for ([_]u32{ 1, 8, 63, 64, 65, 128 }) |rc| {
            const y = try rig.output(@as(usize, rc) * N * 2);
            const pass = rig.begin();
            try lane.proj(&pipes, pass.e, m, gRef(x), gRef(y), rc, false, gRef(sc));
            try rig.finish(pass);
            const got = rig.bytes(y, @as(usize, rc) * N * 2);
            for (0..rc) |r| {
                const bf0 = std.mem.readInt(u16, got[2 * r * N ..][0..2], .little);
                try std.testing.expectEqual(@as(u16, 0xBE9C), bf0);
            }
        }
    }

    // 7. projWave, projWaveBatch, gateUp, and fastDecodeSums parity against lane.proj.
    {
        const w = x3.format.Width{ .halves = 10 };
        const tb = w.tileWords() * 2;
        const tr_h = try a.alloc(i16, (K / 16) * (N / 16) * w.tileWords());
        defer a.free(tr_h);
        for (tr_h) |*v| v.* = prng.random().int(i16);
        const su_h = try a.alloc(u16, K);
        defer a.free(su_h);
        const sv_h = try a.alloc(u16, N);
        defer a.free(sv_h);
        @memset(su_h, 0x3C00);
        @memset(sv_h, 0x3C00);
        const x_h = try a.alloc(u16, 65 * K);
        defer a.free(x_h);
        fillKind(.gauss, prng.random(), x_h);
        const tr = try rig.input(std.mem.sliceAsBytes(tr_h));
        const su = try rig.input(std.mem.sliceAsBytes(su_h));
        const sv = try rig.input(std.mem.sliceAsBytes(sv_h));
        const x = try rig.input(std.mem.sliceAsBytes(x_h));
        const m: x3.Matrix = .{ .trellis = view(tr), .suh = view(su), .svh = view(sv), .k = K, .n = N, .width = w, .codebook = .mul1, .tile_k_stride = (N / 16) * tb, .tile_n_stride = tb };
        for ([_]u32{ 1, 7, 64, 65 }) |rc| {
            const yp = try rig.output(@as(usize, rc) * N * 2);
            const yw = try rig.output(@as(usize, rc) * N * 2);
            const pass = rig.begin();
            try lane.proj(&pipes, pass.e, m, gRef(x), gRef(yp), rc, false, gRef(sc));
            try lane.projWave(&pipes, pass.e, m, gRef(x), gRef(yw), rc, false, gRef(sc));
            pass.e.barrier();
            try rig.finish(pass);
            try expectExactEqual("wave_vs_proj", rig.bytes(yw, @as(usize, rc) * N * 2), rig.bytes(yp, @as(usize, rc) * N * 2), false);
        }
        const yref = try rig.output(8 * N * 2);
        const y8 = try rig.output(8 * 8 * N * 2);
        for ([_]u32{ 1, 2, 4, 8 }) |rc| {
            var items8: [8]lane.Wave = undefined;
            for (0..8) |gi| items8[gi] = .{ .m = m, .in = gRef(x), .out = .{ .buf = y8.buf, .off = y8.off + gi * @as(usize, rc) * N * 2 }, .f32_out = false };
            const p2 = rig.begin();
            try lane.projWaveBatch(&pipes, p2.e, &items8, rc, gRef(sc), true);
            try lane.proj(&pipes, p2.e, m, gRef(x), gRef(yref), rc, false, gRef(sc));
            try rig.finish(p2);
            const rbytes = @as(usize, rc) * N * 2;
            const y8_all = rig.bytes(y8, 8 * rbytes);
            for (0..8) |gi| try expectExactEqual("wavebatch8_vs_proj", y8_all[gi * rbytes .. (gi + 1) * rbytes], rig.bytes(yref, rbytes), false);
        }
        const sums_buf = try rig.output(8 * N * 4);
        const y_fd = try rig.output(8 * N * 2);
        const p3 = rig.begin();
        try lane.fastDecodeSums(&pipes, p3.e, m, gRef(x), view(sums_buf), 8);
        p3.e.barrier();
        try oz.small.rotateOut(&pipes.proj, p3.e, m, view(sums_buf), view(y_fd), 8, false);
        try rig.finish(p3);
        try expectExactEqual("fastdecodesums_vs_proj", rig.bytes(y_fd, 8 * N * 2), rig.bytes(yref, 8 * N * 2), false);
        const ygu1 = try rig.output(N * 2);
        const yqgu1 = try rig.output(N * 2);
        for ([_]u32{ 8, 63, 64, 65 }) |rc| {
            const yg = try rig.output(@as(usize, rc) * N * 2);
            const yq = try rig.output(@as(usize, rc) * N * 2);
            const pg = rig.begin();
            try lane.gateUp(&pipes, pg.e, m, m, gRef(x), gRef(yg), gRef(yq), rc, 10.0, gRef(sc));
            pg.e.barrier();
            try lane.gateUp(&pipes, pg.e, m, m, gRef(x), gRef(ygu1), gRef(yqgu1), 1, 10.0, gRef(sc));
            try rig.finish(pg);
            try expectExactEqual("gateup_y_row0", rig.bytes(yg, N * 2), rig.bytes(ygu1, N * 2), false);
            try expectExactEqual("gateup_yq_row0", rig.bytes(yq, N * 2), rig.bytes(yqgu1, N * 2), false);
        }
    }

    // 8. Canonical supports() / supportsSmall() rejection gates.
    const mtr = try rig.scratch(1 << 20);
    const su_d = try rig.scratch(256);
    const sv_d = try rig.scratch(256);
    const base_m: x3.Matrix = .{ .trellis = view(mtr), .suh = view(su_d), .svh = view(sv_d), .k = 128, .n = 128, .width = .{ .halves = 10 }, .codebook = .mul1, .tile_k_stride = 128, .tile_n_stride = 16 };
    const r64: x3.Rows = .{ .count = 64, .x_stride = 128, .y_stride = 128 };
    const r1: x3.Rows = .{ .count = 1, .x_stride = 128, .y_stride = 128 };
    try std.testing.expect(oz.supports(base_m, 64, r64));
    try std.testing.expect(!oz.supports(base_m, 32, r64));
    try std.testing.expect(oz.supportsSmall(base_m, 1, r1));
    try std.testing.expect(oz.supportsSmall(base_m, 63, r1));
    try std.testing.expect(!oz.supportsSmall(base_m, 0, r1));
    try std.testing.expect(!oz.supportsShape(base_m, .{ .count = 64, .x_stride = 128, .y_stride = 128, .grouped = true }));
    try std.testing.expect(!oz.supportsShape(.{ .trellis = view(mtr), .suh = view(su_d), .svh = view(sv_d), .k = 8320, .n = 128, .width = .{ .halves = 10 }, .codebook = .mul1, .tile_k_stride = 128, .tile_n_stride = 16 }, r1));
    try std.testing.expect(!oz.supportsShape(.{ .trellis = view(mtr), .suh = view(su_d), .svh = view(sv_d), .k = 128, .n = 128, .width = .{ .halves = 10 }, .codebook = .inst3, .tile_k_stride = 128, .tile_n_stride = 16 }, r1));
    try std.testing.expect(!oz.supportsShape(.{ .trellis = view(mtr), .suh = view(su_d), .svh = view(sv_d), .k = 128, .n = 128, .width = .{ .halves = 5 }, .codebook = .mul1, .tile_k_stride = 128, .tile_n_stride = 16 }, r1));
    try std.testing.expect(!oz.supportsShape(.{ .trellis = view(mtr), .suh = view(su_d), .svh = view(sv_d), .k = 128, .n = 128, .width = .{ .halves = 10 }, .codebook = .mul1, .tile_k_stride = 128, .tile_n_stride = 15 }, r1));
}

comptime {
    _ = @import("metal_dsv41_exl3_ozaki_moe_qual.zig");
    _ = @import("metal_dsv41_exl3_ozaki_pr3a_test.zig");
}
