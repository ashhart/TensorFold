//! Host compile target and unit proofs for Qwen4 Metal 4 NAX dense and MR TFQ MoE contract suites.
const std = @import("std");
const builtin = @import("builtin");
const ct = @import("contract");
const family = @import("qwen4").family;
const dense = @import("metal_qwen4_nax_q8_dense.zig");
const mr = @import("metal_qwen4_nax_mr.zig");
const ref = @import("metal_qwen4_nax_mr_ref.zig");
const checks = @import("metal_qwen4_nax_mr_checks.zig");

const spec = ct.spec;
const rows_mod = ct.rows;
const t = std.testing;

const Export = struct {
    export fn compileQwen4NaxContracts() usize {
        return @intFromPtr(&dense.Suite.create) ^ @intFromPtr(&dense.Suite.destroy) ^ @intFromPtr(&dense.limits) ^
            @intFromPtr(&mr.Suite.create) ^ @intFromPtr(&mr.Suite.destroy) ^ @intFromPtr(&mr.limits);
    }
};

comptime {
    if (!builtin.is_test) _ = Export;
}

fn misses(got: []const f64, want: []const f64, allow: []const f64) f64 {
    var worst: f64 = 0;
    for (got, want, allow) |gv, wv, lv| {
        const q = if (gv == wv) 0 else if (std.math.isFinite(gv) or !std.math.isFinite(wv)) @abs(gv - wv) / lv else std.math.inf(f64);
        worst = @max(worst, q);
    }
    return worst;
}

fn checkStressMargins(k_spec: spec.Spec, f32_out: []const f64, f16_out: []const f64, bf16_out: []const f64, want: []const f64, need: f64) !void {
    const allow = try t.allocator.alloc(f64, want.len);
    defer t.allocator.free(allow);
    for (allow, want) |*l, w| l.* = spec.boundExact(k_spec, w);
    try t.expect(misses(f32_out, want, allow) <= 1.0);
    try t.expect(misses(f16_out, want, allow) >= need);
    try t.expect(misses(bf16_out, want, allow) >= need);
}

fn flatDepth(s: spec.Shape) usize {
    return s.k;
}

test "Qwen4 NAX contracts: all 35 exported shader symbols have distinct limits and numerical entries" {
    try t.expectEqual(@as(usize, 18), dense.prod_specs.len);
    try t.expectEqual(@as(usize, 12), ref.mr_specs.len);
    try t.expectEqual(@as(usize, 5), ref.route_specs.len);
    for (family.metal_nax_q8_dense.pipe_names, dense.prod_specs) |pn, ds| {
        try t.expectEqualStrings(pn, ds.name);
        if (std.mem.indexOf(u8, pn, "hc_upmix") != null) {
            try t.expectEqual(@as(usize, 256), ds.threads);
            try t.expectEqual(@as(usize, 8), ds.nsg);
        }
    }
    const src_mod = family.metal_tfq6_sources;
    const shader_texts = [_][]const u8{
        family.metal_nax_q8_dense.source,
        src_mod.nax_mr_source[src_mod.source.len..],
        src_mod.nax16_route_source[src_mod.group_source.len..],
    };
    var found: usize = 0;
    for (shader_texts) |src| {
        var it = std.mem.splitScalar(u8, src, '\n');
        while (it.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            var sym: ?[]const u8 = null;
            if (std.mem.indexOf(u8, trimmed, "host_name(\"")) |pos| {
                const rest = trimmed[pos + 11 ..];
                if (std.mem.indexOfScalar(u8, rest, '"')) |end| sym = rest[0..end];
            } else if (std.mem.startsWith(u8, trimmed, "kernel void ")) {
                const rest = trimmed[12..];
                if (std.mem.indexOfScalar(u8, rest, '(')) |end| {
                    const name = std.mem.trim(u8, rest[0..end], " \t");
                    if (!std.mem.endsWith(u8, name, "_tpl")) sym = name;
                }
            }
            if (sym) |name| {
                var covered = false;
                for (dense.prod_specs) |s| if (std.mem.eql(u8, s.name, name)) {
                    covered = true;
                };
                for (ref.mr_specs) |s| if (std.mem.eql(u8, s.name, name)) {
                    covered = true;
                };
                for (ref.route_specs) |s| if (std.mem.eql(u8, s.name, name)) {
                    covered = true;
                };
                try t.expect(covered);
                found += 1;
            }
        }
    }
    try t.expectEqual(@as(usize, 35), found);
}

test "Qwen4 NAX contracts: every planted control mutates its real shader source cleanly" {
    for (dense.control_entries) |ce| {
        const mod = try dense.sourceFor(t.allocator, ce.control);
        defer t.allocator.free(mod);
        try t.expect(!std.mem.eql(u8, mod, family.metal_nax_q8_dense.source));
    }
    for (mr.route_controls) |rc| {
        const mod = try ref.routeSourceFor(t.allocator, rc.control);
        defer t.allocator.free(mod);
        try t.expect(!std.mem.eql(u8, mod, family.metal_tfq6_sources.nax16_route_source));
    }
    for (mr.mr_controls) |mc| {
        const mod = try ref.mrSourceFor(t.allocator, mc.control);
        defer t.allocator.free(mod);
        try t.expect(!std.mem.eql(u8, mod, family.metal_tfq6_sources.nax_mr_source));
    }
}

test "Qwen4 NAX contracts: Gate 4 stress inputs separate fp32 from fp16 and bf16 across all orders" {
    const orders = [_]rows_mod.Order{ .sequential, .pairwise, .strided };
    const dense_cases = [_]struct { v: dense.Variant, s: spec.Shape, ops: f64, mids: f64 }{
        .{ .v = .dense_n32_m8, .s = .{ .rows = 2, .n = 32, .k = 512 }, .ops = 2, .mids = 0 },
        .{ .v = .gu_swiglu_m8, .s = .{ .rows = 2, .n = 32, .k = 512 }, .ops = 8, .mids = 2 },
        .{ .v = .hc_up_m8, .s = .{ .rows = 2, .n = 16, .k = 256 }, .ops = 8, .mids = 3 },
    };
    for (dense_cases) |dc| {
        const w_rows = dense.weightRows(dc.v, dc.s.n);
        const ng = dc.s.k / 64;
        const x = try t.allocator.alloc(u16, dc.s.rows * dc.s.k);
        defer t.allocator.free(x);
        const normed = try t.allocator.alloc(u16, if (dc.v == .hc_up_m8) dc.s.rows * 4 * dc.s.n else 0);
        defer t.allocator.free(normed);
        const q = try t.allocator.alloc(u8, w_rows * dc.s.k);
        defer t.allocator.free(q);
        const sc = try t.allocator.alloc(u16, w_rows * ng);
        defer t.allocator.free(sc);
        const bi = try t.allocator.alloc(u16, w_rows * ng);
        defer t.allocator.free(bi);
        dense.fillHostFixture(dc.v, dc.s, .stress, 1, x, normed, q, sc, bi);
        const n = dc.s.rows * dc.s.n;
        const want = try t.allocator.alloc(f64, n);
        defer t.allocator.free(want);
        const f32_o = try t.allocator.alloc(f64, n);
        defer t.allocator.free(f32_o);
        const f16_o = try t.allocator.alloc(f64, n);
        defer t.allocator.free(f16_o);
        const bf16_o = try t.allocator.alloc(f64, n);
        defer t.allocator.free(bf16_o);
        try dense.evalHost(t.allocator, dc.v, dc.s, x, normed, q, sc, bi, null, .sequential, want, null);
        const ks: spec.Spec = .{ .name = "s", .accum = .f32, .depth = flatDepth, .ops = dc.ops, .mids = dc.mids, .out = .bf16, .served = &.{dc.s} };
        for (orders) |ord| {
            try dense.evalHost(t.allocator, dc.v, dc.s, x, normed, q, sc, bi, .f32, ord, f32_o, null);
            try dense.evalHost(t.allocator, dc.v, dc.s, x, normed, q, sc, bi, .f16, ord, f16_o, null);
            try dense.evalHost(t.allocator, dc.v, dc.s, x, normed, q, sc, bi, .bf16, ord, bf16_o, null);
            try checkStressMargins(ks, f32_o, f16_o, bf16_o, want, 100.0);
        }
    }
    const r_x = try t.allocator.alloc(u16, 2 * 2048);
    defer t.allocator.free(r_x);
    const r_wr = try t.allocator.alloc(u16, 256 * 2048);
    defer t.allocator.free(r_wr);
    const r_ws = try t.allocator.alloc(u16, 2048);
    defer t.allocator.free(r_ws);
    ref.fillRouterStress(2, 2048, r_x, r_wr, r_ws);
    const rn = 2 * 256 + 2;
    const r_want = try t.allocator.alloc(f64, rn);
    defer t.allocator.free(r_want);
    const r_f32 = try t.allocator.alloc(f64, rn);
    defer t.allocator.free(r_f32);
    const r_f16 = try t.allocator.alloc(f64, rn);
    defer t.allocator.free(r_f16);
    const r_bf16 = try t.allocator.alloc(f64, rn);
    defer t.allocator.free(r_bf16);
    try ref.evalRouterHost(t.allocator, 2, 256, 2048, r_x, r_wr, r_ws, null, .sequential, r_want, null);
    const rks: spec.Spec = .{ .name = "r", .accum = .f32, .depth = flatDepth, .ops = 2, .mids = 0, .out = .bf16, .served = &.{.{ .rows = 2, .n = 256, .k = 2048 }} };
    for (orders) |ord| {
        try ref.evalRouterHost(t.allocator, 2, 256, 2048, r_x, r_wr, r_ws, .f32, ord, r_f32, null);
        try ref.evalRouterHost(t.allocator, 2, 256, 2048, r_x, r_wr, r_ws, .f16, ord, r_f16, null);
        try ref.evalRouterHost(t.allocator, 2, 256, 2048, r_x, r_wr, r_ws, .bf16, ord, r_bf16, null);
        try checkStressMargins(rks, r_f32, r_f16, r_bf16, r_want, 100.0);
    }
}

test "Qwen4 NAX contracts: nonfinite fixtures plant NaN, +inf, and -inf with all 4 output classes" {
    const cases = [_]struct { v: dense.Variant, s: spec.Shape }{
        .{ .v = .dense_n32_m8, .s = .{ .rows = 5, .n = 32, .k = 256 } },
        .{ .v = .gu_swiglu_m8, .s = .{ .rows = 5, .n = 32, .k = 256 } },
        .{ .v = .hc_up_m8, .s = .{ .rows = 5, .n = 16, .k = 256 } },
    };
    for (cases) |dc| {
        const w_rows = dense.weightRows(dc.v, dc.s.n);
        const ng = dc.s.k / 64;
        const x = try t.allocator.alloc(u16, dc.s.rows * dc.s.k);
        defer t.allocator.free(x);
        const normed = try t.allocator.alloc(u16, if (dc.v == .hc_up_m8) dc.s.rows * 4 * dc.s.n else 0);
        defer t.allocator.free(normed);
        const q = try t.allocator.alloc(u8, w_rows * dc.s.k);
        defer t.allocator.free(q);
        const sc = try t.allocator.alloc(u16, w_rows * ng);
        defer t.allocator.free(sc);
        const bi = try t.allocator.alloc(u16, w_rows * ng);
        defer t.allocator.free(bi);
        dense.fillHostFixture(dc.v, dc.s, .nonfinite, 7, x, normed, q, sc, bi);
        const want = try t.allocator.alloc(f64, dc.s.rows * dc.s.n);
        defer t.allocator.free(want);
        try dense.evalHost(t.allocator, dc.v, dc.s, x, normed, q, sc, bi, null, .sequential, want, null);
        var seen = [4]bool{ false, false, false, false };
        for (want) |w| seen[@backingInt(spec.classOf(w))] = true;
        for (seen) |ok| try t.expect(ok);
    }
}

test "Qwen4 NAX MR ref: TFQ decoder rates 3..12, FWHT involution, and routing/bucket verifier" {
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    var blk_out: [128 * 128]i8 = undefined;
    for (3..13) |r2| {
        const words = try t.allocator.alloc(u32, 64 * 4 * r2);
        defer t.allocator.free(words);
        for (words) |*w| w.* = rng.int(u32);
        ref.decodeBlock128(words, @intCast(r2), &blk_out);
        for (blk_out) |v| try t.expect(v >= -125 and v <= 125);
    }
    var vec: [128]f64 = undefined;
    var orig: [128]f64 = undefined;
    for (0..128) |i| {
        orig[i] = @as(f64, @floatFromInt(i)) * 0.125 - 7.5;
        vec[i] = orig[i];
    }
    ref.fwht128(&vec);
    ref.fwht128(&vec);
    for (0..128) |i| try t.expect(@abs(vec[i] - orig[i]) < 1e-12);

    // Build exact valid 2-row routing/bucket outputs and verify both pass and fault rejection.
    const rows: usize = 2;
    var logits: [rows * 256]u16 = @splat(spec.toBf16(-4.0));
    for (0..8) |slot| {
        logits[slot] = spec.toBf16(@floatFromInt(16 - slot));
        logits[256 + slot + 4] = spec.toBf16(@floatFromInt(16 - slot));
    }
    const picks = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 8, 9, 10, 11 };
    var wts: [16]u16 = undefined;
    for (0..rows) |r| {
        const hi: f64 = spec.fromBf16(logits[r * 256 + @as(usize, @intCast(picks[r * 8]))]);
        var sum: f64 = 0;
        var exps: [8]f64 = undefined;
        for (0..8) |s| {
            exps[s] = @exp(@as(f64, spec.fromBf16(logits[r * 256 + @as(usize, @intCast(picks[r * 8 + s]))])) - hi);
            sum += exps[s];
        }
        for (0..8) |s| wts[r * 8 + s] = spec.toBf16(@floatCast(exps[s] / sum));
    }
    var tiles: [256]ref.Tile = @splat(.{ .expert = 0, .off = 0, .nb = 0, .pad0 = 0 });
    for (0..4) |i| tiles[i] = .{ .expert = @intCast(i), .off = @intCast(i), .nb = 1, .pad0 = 0 };
    for (0..4) |i| tiles[4 + i] = .{ .expert = @intCast(8 + i), .off = @intCast(12 + i), .nb = 1, .pad0 = 0 };
    for (0..4) |i| tiles[128 + i] = .{ .expert = @intCast(4 + i), .off = @intCast(4 + i * 2), .nb = 2, .pad0 = 0 };
    tiles[128 + 4] = .{ .expert = 256, .off = 16, .nb = 2, .pad0 = 0 };
    const slots = [_]u32{ 0, 1, 2, 3, 4, 8, 5, 9, 6, 10, 7, 11, 12, 13, 14, 15 };
    const ind_rt = [40]u32{ 16, 1, 16, 0, 16, 2, 8, 0, 16, 4, 8, 0, 16, 1, 8, 0, 16, 8, 1, 0, 16, 4, 1, 0, 4, 16, 8, 0, 4, 16, 4, 0, 16, 2, 16, 0, 16, 4, 16, 0 };
    const ind_sh = [40]u32{ 16, 1, 16, 0, 16, 2, 10, 0, 16, 4, 10, 0, 16, 1, 10, 0, 16, 8, 1, 0, 16, 5, 1, 0, 4, 16, 8, 0, 4, 16, 5, 0, 16, 2, 16, 0, 16, 4, 16, 0 };
    try t.expect(ref.verifyRoutingOutputs(rows, false, true, true, &logits, &picks, &wts, &tiles, &slots, &ind_rt) == null);
    try t.expect(ref.verifyRoutingOutputs(rows, true, true, true, &logits, &picks, &wts, &tiles, &slots, &ind_sh) == null);
    var bad_picks = picks;
    bad_picks[0] = 1;
    try t.expect(ref.verifyRoutingOutputs(rows, false, true, true, &logits, &bad_picks, &wts, &tiles, &slots, &ind_rt) != null);
    var bad_wts = wts;
    bad_wts[0] = spec.toBf16(0.0);
    try t.expect(ref.verifyRoutingOutputs(rows, false, true, true, &logits, &picks, &bad_wts, &tiles, &slots, &ind_rt) != null);
    var bad_tiles = tiles;
    bad_tiles[128 + 4].nb = 1;
    try t.expect(ref.verifyRoutingOutputs(rows, true, true, true, &logits, &picks, &wts, &bad_tiles, &slots, &ind_sh) != null);
    var bad_slots = slots;
    bad_slots[5] = 4;
    try t.expect(ref.verifyRoutingOutputs(rows, false, true, true, &logits, &picks, &wts, &tiles, &bad_slots, &ind_rt) != null);
    var bad_ind = ind_rt;
    bad_ind[38] = 99;
    try t.expect(ref.verifyRoutingOutputs(rows, false, true, true, &logits, &picks, &wts, &tiles, &slots, &bad_ind) != null);
}

test "Qwen4 NAX MR checks: scale and quantized comparators reject NaN and infinities" {
    try t.expect(checks.scaleMatches(1.0, 1.0, 1e-4, 1e-6));
    try t.expect(!checks.scaleMatches(std.math.nan(f32), 1.0, 1e-4, 1e-6));
    try t.expect(!checks.scaleMatches(std.math.inf(f32), 1.0, 1e-4, 1e-6));
    try t.expect(!checks.scaleMatches(-std.math.inf(f32), 1.0, 1e-4, 1e-6));
    try t.expect(checks.quantMatches(10.0, 11.0));
    try t.expect(!checks.quantMatches(std.math.nan(f64), 0.0));
    try t.expect(!checks.quantMatches(std.math.inf(f64), 0.0));
    try t.expect(!checks.quantMatches(-std.math.inf(f64), 0.0));
}

test "Qwen4 NAX MR contracts: Gate 4 stress proofs reach >=100x on all float expert reductions" {
    const orders = [_]rows_mod.Order{ .sequential, .pairwise, .strided };
    const picks = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var descs: [10]ref.Desc = undefined;
    var scales: [10 * 64]f16 = @splat(1.0);
    var susv: [1]f16 = .{1.0};
    var w_words = try t.allocator.alloc(u32, 10 * 64 * 64 * 4 * 12);
    defer t.allocator.free(w_words);
    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();
    var w_off: u64 = 0;
    for (0..10) |e| {
        const r2: u32 = @intCast(3 + e);
        const bw: usize = 64 * 4 * r2;
        for (w_words[@intCast(w_off)..][0 .. 64 * bw]) |*w| w.* = rng.int(u32);
        for (0..16) |rb| {
            const src = w_words[@as(usize, @intCast(w_off)) + rb * 4 * bw ..][0..bw];
            for (1..4) |bc| @memcpy(w_words[@as(usize, @intCast(w_off)) + (rb * 4 + bc) * bw ..][0..bw], src);
        }
        for (scales[e * 64 ..][0..64]) |*s| s.* = ref.exactStressScale(r2).sc;
        descs[e] = .{ .word_off = w_off, .sc_off = @intCast(e * 64), .rate_x2 = r2, .flags = 0 };
        w_off += 64 * bw;
    }

    // 1. gu_reduce_preq (i8_64 / 64): 16-term FP32 reduction -> float ACT_SXS.
    const units: usize = 9;
    const dot_gu = try t.allocator.alloc(f32, 2 * units * 16 * 512);
    defer t.allocator.free(dot_gu);
    @memset(dot_gu, 0);
    var xsc_gu: [2 * units * 16]f32 = undefined;
    for (0..units) |u| {
        const exp: usize = if (u < 8) @intCast(picks[u]) else 9;
        const inv = ref.exactStressScale(descs[exp].rate_x2).inv;
        for (0..2) |sg| {
            for (0..16) |k| xsc_gu[(2 * u + sg) * 16 + k] = inv;
            for (0..4) |rb| {
                dot_gu[((2 * u + sg) * 16 + 0) * 512 + rb * 128] = 32768.0;
                for (1..4) |k| dot_gu[((2 * u + sg) * 16 + k) * 512 + rb * 128] = 1.0;
                dot_gu[((2 * u + sg) * 16 + 15) * 512 + rb * 128] = -32768.0;
            }
        }
    }
    var g_want: [units * 4]f64 = undefined;
    var g_f32: [units * 4]f64 = undefined;
    var g_f16: [units * 4]f64 = undefined;
    var g_bf16: [units * 4]f64 = undefined;
    ref.evalGuReduceScaleHost(units, 512, &picks, 8, 9, &descs, &descs, &descs, &scales, &susv, dot_gu, &xsc_gu, null, .sequential, &g_want, null);
    const gks: spec.Spec = .{ .name = "gu", .accum = .f32, .depth = flatDepth, .ops = 32, .mids = 0, .out = .f32, .served = &.{.{ .rows = 1, .n = 512, .k = 2048 }} };
    for (orders) |ord| {
        ref.evalGuReduceScaleHost(units, 512, &picks, 8, 9, &descs, &descs, &descs, &scales, &susv, dot_gu, &xsc_gu, .f32, ord, &g_f32, null);
        ref.evalGuReduceScaleHost(units, 512, &picks, 8, 9, &descs, &descs, &descs, &scales, &susv, dot_gu, &xsc_gu, .f16, ord, &g_f16, null);
        ref.evalGuReduceScaleHost(units, 512, &picks, 8, 9, &descs, &descs, &descs, &scales, &susv, dot_gu, &xsc_gu, .bf16, ord, &g_bf16, null);
        try checkStressMargins(gks, &g_f32, &g_f16, &g_bf16, &g_want, 100.0);
    }

    // 2. m1_down_preq_1024_w14: 4-block scaled FP32 reduction -> bf16 output.
    var act_h16: [units * 512]f16 = @splat(0);
    var act_sxs: [units * 4]f32 = undefined;
    for (0..units) |u| {
        const exp: usize = if (u < 8) @intCast(picks[u]) else 9;
        const inv = ref.exactStressScale(descs[exp].rate_x2).inv;
        for (0..4) |bc| act_h16[u * 512 + bc * 128] = 1.0;
        act_sxs[u * 4 + 0] = 256.0 * inv;
        act_sxs[u * 4 + 1] = 0.0625 * inv;
        act_sxs[u * 4 + 2] = 0.0625 * inv;
        act_sxs[u * 4 + 3] = -256.0 * inv;
    }
    const m_n = units * 2048;
    const m_want = try t.allocator.alloc(f64, m_n);
    defer t.allocator.free(m_want);
    const m_f32 = try t.allocator.alloc(f64, m_n);
    defer t.allocator.free(m_f32);
    const m_f16 = try t.allocator.alloc(f64, m_n);
    defer t.allocator.free(m_f16);
    const m_bf16 = try t.allocator.alloc(f64, m_n);
    defer t.allocator.free(m_bf16);
    ref.evalM1DownHost(units, 2048, 512, &picks, 8, 9, &descs, w_words, &scales, &susv, &act_h16, &act_sxs, null, .sequential, m_want, null);
    const mks: spec.Spec = .{ .name = "m1", .accum = .f32, .depth = flatDepth, .ops = 6, .mids = 0, .out = .bf16, .served = &.{.{ .rows = 1, .n = 2048, .k = 512 }} };
    for (orders) |ord| {
        ref.evalM1DownHost(units, 2048, 512, &picks, 8, 9, &descs, w_words, &scales, &susv, &act_h16, &act_sxs, .f32, ord, m_f32, null);
        ref.evalM1DownHost(units, 2048, 512, &picks, 8, 9, &descs, w_words, &scales, &susv, &act_h16, &act_sxs, .f16, ord, m_f16, null);
        ref.evalM1DownHost(units, 2048, 512, &picks, 8, 9, &descs, w_words, &scales, &susv, &act_h16, &act_sxs, .bf16, ord, m_bf16, null);
        try checkStressMargins(mks, m_f32, m_f16, m_bf16, m_want, 100.0);
    }

    // 3. down_reduce_k4 and down_reduce_mix_wb_norm_k4: 4-term FP32 reduction + writeback >=100x.
    const dot_dn = try t.allocator.alloc(f32, units * 4 * 2048);
    defer t.allocator.free(dot_dn);
    @memset(dot_dn, 0);
    var dn_sxs: [units * 4]f32 = undefined;
    for (0..units) |u| {
        const exp: usize = if (u < 8) @intCast(picks[u]) else 9;
        const inv = ref.exactStressScale(descs[exp].rate_x2).inv;
        for (0..4) |k| dn_sxs[u * 4 + k] = inv;
        for (0..16) |rb| {
            dot_dn[(u * 4 + 0) * 2048 + rb * 128] = 32768.0;
            dot_dn[(u * 4 + 1) * 2048 + rb * 128] = 1.0;
            dot_dn[(u * 4 + 2) * 2048 + rb * 128] = 2.0;
            dot_dn[(u * 4 + 3) * 2048 + rb * 128] = -32768.0;
        }
    }
    ref.evalDownReduceHost(units, 2048, &picks, 8, 9, &descs, &scales, &susv, dot_dn, &dn_sxs, null, .sequential, m_want, null);
    for (orders) |ord| {
        ref.evalDownReduceHost(units, 2048, &picks, 8, 9, &descs, &scales, &susv, dot_dn, &dn_sxs, .f32, ord, m_f32, null);
        ref.evalDownReduceHost(units, 2048, &picks, 8, 9, &descs, &scales, &susv, dot_dn, &dn_sxs, .f16, ord, m_f16, null);
        ref.evalDownReduceHost(units, 2048, &picks, 8, 9, &descs, &scales, &susv, dot_dn, &dn_sxs, .bf16, ord, m_bf16, null);
        try checkStressMargins(mks, m_f32, m_f16, m_bf16, m_want, 100.0);
    }
    const WbMock = struct {
        w_route_host: struct { items: []const u16 },
        sh_gate_host: struct { items: []const u16 },
        h_init_host: struct { items: []const u16 },
        inj_host: struct { items: []const u16 },
    };
    const wr_a: [8]u16 = @splat(spec.toBf16(0.125));
    const sh_a: [1]u16 = .{spec.toBf16(0.0)};
    const hi_a: [4 * 2048]u16 = @splat(spec.toBf16(-0.375));
    const in_a: [4]u16 = @splat(spec.toBf16(1.0));
    const mock: WbMock = .{ .w_route_host = .{ .items = &wr_a }, .sh_gate_host = .{ .items = &sh_a }, .h_init_host = .{ .items = &hi_a }, .inj_host = .{ .items = &in_a } };
    const wb_want = try t.allocator.alloc(f64, 4 * 2048);
    defer t.allocator.free(wb_want);
    const wb_f32 = try t.allocator.alloc(f64, 4 * 2048);
    defer t.allocator.free(wb_f32);
    const wb_f16 = try t.allocator.alloc(f64, 4 * 2048);
    defer t.allocator.free(wb_f16);
    const wb_bf16 = try t.allocator.alloc(f64, 4 * 2048);
    defer t.allocator.free(wb_bf16);
    checks.evalWbH(&mock, 1, 8, m_want, wb_want, null);
    const wbks: spec.Spec = .{ .name = "wb", .accum = .f32, .depth = flatDepth, .ops = 10, .mids = 2, .out = .bf16, .served = &.{.{ .rows = 1, .n = 2048, .k = 512 }} };
    for (orders) |ord| {
        ref.evalDownReduceHost(units, 2048, &picks, 8, 9, &descs, &scales, &susv, dot_dn, &dn_sxs, .f32, ord, m_f32, null);
        ref.evalDownReduceHost(units, 2048, &picks, 8, 9, &descs, &scales, &susv, dot_dn, &dn_sxs, .f16, ord, m_f16, null);
        ref.evalDownReduceHost(units, 2048, &picks, 8, 9, &descs, &scales, &susv, dot_dn, &dn_sxs, .bf16, ord, m_bf16, null);
        checks.evalWbH(&mock, 1, 8, m_f32, wb_f32, null);
        checks.evalWbH(&mock, 1, 8, m_f16, wb_f16, null);
        checks.evalWbH(&mock, 1, 8, m_bf16, wb_bf16, null);
        try checkStressMargins(wbks, wb_f32, wb_f16, wb_bf16, wb_want, 100.0);
    }
}
