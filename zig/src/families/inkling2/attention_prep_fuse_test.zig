//! Host ABI, gating, shader contract and bit-exact BF16/FP32 parity tests for attention prep fusion.
const std = @import("std");
const src = @import("inkling2_exl3_metal");
const ap = @import("metal_exl3/attention_plan.zig");
const t = std.testing;

const heads: usize = 24;
const kv_heads: usize = 8;
const head_dim: usize = ap.head_dim;
const rel_dim: usize = ap.d_rel;
const extent: usize = ap.extent;
const kv_width: usize = kv_heads * head_dim;
const query_width: usize = heads * head_dim;
const rel_width: usize = heads * rel_dim;

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn warpSum(vals: [32]f32) [32]f32 {
    var v = vals;
    var o: usize = 16;
    while (o > 0) : (o >>= 1) {
        var next: [32]f32 = undefined;
        for (0..32) |lane| next[lane] = v[lane] + v[lane ^ o];
        v = next;
    }
    return v;
}

fn clipFactor(ss: f32, threshold: f32) f32 {
    return @min(threshold / (@sqrt(ss) + @as(f32, 1e-6)), @as(f32, 1.0));
}

fn tauVal(pos: u32, global: bool, floor_pos: f32, alpha: f32) f32 {
    return if (global) @as(f32, 1.0) + alpha * @log(@max(@as(f32, @floatFromInt(pos + 1)) / floor_pos, @as(f32, 1.0))) else @as(f32, 1.0);
}

fn fillBf16(prng: *std.Random.DefaultPrng, buf: []u16, scale: f32) void {
    const rand = prng.random();
    for (buf, 0..) |*slot, i| {
        const u = @as(f32, @floatFromInt(@as(i32, @intCast(rand.uintLessThan(u32, 2001))) - 1000)) / 1000.0;
        const val: f32 = if (i % 19 == 0) 0.0 else if (i % 23 == 0) u * scale * 6.0 else u * scale;
        slot.* = f32ToBf16(val);
    }
}

fn unfusedRelTable(rows: usize, global: bool, c: ap.Prep, rpos: []const i32, rel_raw: []const u16, rel_scale: []const u16, proj: []const u16, rel_prep: []u16, tab: []u16) void {
    for (0..rows) |row| {
        const tau = tauVal(@bitCast(rpos[row]), global, c.floor, c.alpha);
        for (0..heads) |unit| {
            const rh = row * heads + unit;
            var r_arr: [32]f32 = @splat(0.0);
            var sq_arr: [32]f32 = @splat(0.0);
            for (0..rel_dim) |lane| {
                const r = bf16ToF32(rel_raw[rh * rel_dim + lane]) * bf16ToF32(rel_scale[unit * rel_dim + lane]);
                r_arr[lane] = r;
                sq_arr[lane] = r * r;
            }
            const ss = warpSum(sq_arr);
            for (0..rel_dim) |lane| {
                const once = f32ToBf16(r_arr[lane] * clipFactor(ss[lane], c.rel_clip));
                rel_prep[rh * rel_dim + lane] = if (global) f32ToBf16(bf16ToF32(once) * tau) else once;
            }
        }
    }
    for (0..rows * heads) |rh| {
        var r: [rel_dim]f32 = undefined;
        for (0..rel_dim) |j| r[j] = bf16ToF32(rel_prep[rh * rel_dim + j]);
        for (0..extent) |d| {
            var acc: f32 = 0.0;
            for (0..rel_dim) |j| acc = acc + r[j] * bf16ToF32(proj[j * extent + d]);
            tab[rh * extent + d] = f32ToBf16(acc);
        }
    }
}

fn fusedRelTableFromRaw(rows: usize, global: bool, c: ap.Prep, rpos: []const i32, rel_raw: []const u16, rel_scale: []const u16, proj: []const u16, tab: []u16) void {
    for (0..rows * heads) |rh| {
        const row = rh / heads;
        const unit = rh % heads;
        const tau = tauVal(@bitCast(rpos[row]), global, c.floor, c.alpha);
        var r_arr: [32]f32 = @splat(0.0);
        var sq_arr: [32]f32 = @splat(0.0);
        for (0..rel_dim) |lane| {
            const rv = bf16ToF32(rel_raw[rh * rel_dim + lane]) * bf16ToF32(rel_scale[unit * rel_dim + lane]);
            r_arr[lane] = rv;
            sq_arr[lane] = rv * rv;
        }
        const ss = warpSum(sq_arr);
        var sr: [rel_dim]f32 = undefined;
        for (0..rel_dim) |lane| {
            const once = f32ToBf16(r_arr[lane] * clipFactor(ss[lane], c.rel_clip));
            sr[lane] = bf16ToF32(if (global) f32ToBf16(bf16ToF32(once) * tau) else once);
        }
        for (0..extent) |d| {
            var acc: f32 = 0.0;
            for (0..rel_dim) |j| acc = acc + sr[j] * bf16ToF32(proj[j * extent + d]);
            tab[rh * extent + d] = f32ToBf16(acc);
        }
    }
}

const HostSeg = struct {
    hist0: []u16,
    raw0: []const u16,
    staged0: []u16,
    hist1: []u16,
    raw1: []const u16,
    staged1: []u16,
    kc: []u16,
    vc: []u16,
    row0: usize,
    rows: usize,
    ring: usize,
    commit: bool,
};

fn prepOneQRel(rh: usize, unit: usize, global: bool, tau: f32, write_rel: bool, c: ap.Prep, q_raw: []const u16, rel_raw: []const u16, q_scale: []const u16, rel_scale: []const u16, q_out: []u16, rel_out: []u16) void {
    var xs: [32][4]f32 = undefined;
    var ss_lanes: [32]f32 = undefined;
    for (0..32) |lane| {
        for (0..4) |i| xs[lane][i] = bf16ToF32(q_raw[rh * head_dim + lane * 4 + i]) * bf16ToF32(q_scale[unit * head_dim + lane * 4 + i]);
        ss_lanes[lane] = ((xs[lane][0] * xs[lane][0] + xs[lane][1] * xs[lane][1]) + xs[lane][2] * xs[lane][2]) + xs[lane][3] * xs[lane][3];
    }
    const wsum = warpSum(ss_lanes);
    for (0..32) |lane| {
        const f = clipFactor(wsum[lane], c.qk_clip);
        for (0..4) |i| {
            const once = f32ToBf16(xs[lane][i] * f);
            q_out[rh * head_dim + lane * 4 + i] = if (global) f32ToBf16(bf16ToF32(once) * tau) else once;
        }
    }
    if (!write_rel) return;
    var rv: [32]f32 = @splat(0.0);
    var rsq: [32]f32 = @splat(0.0);
    for (0..rel_dim) |lane| {
        rv[lane] = bf16ToF32(rel_raw[rh * rel_dim + lane]) * bf16ToF32(rel_scale[unit * rel_dim + lane]);
        rsq[lane] = rv[lane] * rv[lane];
    }
    const rwsum = warpSum(rsq);
    for (0..rel_dim) |lane| {
        const once = f32ToBf16(rv[lane] * clipFactor(rwsum[lane], c.rel_clip));
        rel_out[rh * rel_dim + lane] = if (global) f32ToBf16(bf16ToF32(once) * tau) else once;
    }
}

fn unfusedStaticKvConvPrep(segs: []const HostSeg, k_w: []const u16, v_w: []const u16, q_raw: []const u16, rel_raw: []const u16, q_scale: []const u16, rel_scale: []const u16, rpos: []const i32, q_out: []u16, rel_out: []u16, k_tmp: []u16, v_tmp: []u16, global: bool, c: ap.Prep) void {
    const norm: f32 = @sqrt(@as(f32, 5.0));
    for (segs) |seg| {
        for (0..2) |p| {
            const hist = if (p == 0) seg.hist0 else seg.hist1;
            const raw = if (p == 0) seg.raw0 else seg.raw1;
            const staged = if (p == 0) seg.staged0 else seg.staged1;
            const out = if (p == 0) k_tmp[seg.row0 * kv_width ..] else v_tmp[seg.row0 * kv_width ..];
            const weight = if (p == 0) k_w else v_w;
            for (0..kv_width) |ch| {
                var t0 = hist[ch];
                var t1 = hist[kv_width + ch];
                var t2 = hist[2 * kv_width + ch];
                staged[ch] = t0;
                staged[kv_width + ch] = t1;
                staged[2 * kv_width + ch] = t2;
                const w0 = bf16ToF32(weight[ch * 4 + 0]);
                const w1 = bf16ToF32(weight[ch * 4 + 1]);
                const w2 = bf16ToF32(weight[ch * 4 + 2]);
                const w3 = bf16ToF32(weight[ch * 4 + 3]);
                for (0..seg.rows) |r| {
                    const t3 = raw[r * kv_width + ch];
                    staged[(3 + r) * kv_width + ch] = t3;
                    var sum = bf16ToF32(t3);
                    sum = sum + w0 * bf16ToF32(t0);
                    sum = sum + w1 * bf16ToF32(t1);
                    sum = sum + w2 * bf16ToF32(t2);
                    sum = sum + w3 * bf16ToF32(t3);
                    out[r * kv_width + ch] = f32ToBf16(sum / norm);
                    t0 = t1;
                    t1 = t2;
                    t2 = t3;
                }
                if (seg.commit) {
                    hist[ch] = t0;
                    hist[kv_width + ch] = t1;
                    hist[2 * kv_width + ch] = t2;
                }
            }
        }
    }
    for (segs) |seg| {
        for (0..seg.rows) |r| {
            const row = seg.row0 + r;
            const pos: u32 = @bitCast(rpos[row]);
            const tau = tauVal(pos, global, c.floor, c.alpha);
            for (0..heads) |unit| prepOneQRel(row * heads + unit, unit, global, tau, true, c, q_raw, rel_raw, q_scale, rel_scale, q_out, rel_out);
            for (0..2) |p| {
                const key = (p == 0);
                const src_buf = if (key) k_tmp else v_tmp;
                const dst_buf = if (key) seg.kc else seg.vc;
                for (0..kv_heads) |h| {
                    var xs: [32][4]f32 = undefined;
                    var ss_lanes: [32]f32 = undefined;
                    for (0..32) |lane| {
                        for (0..4) |i| xs[lane][i] = bf16ToF32(src_buf[(row * kv_heads + h) * head_dim + lane * 4 + i]);
                        ss_lanes[lane] = ((xs[lane][0] * xs[lane][0] + xs[lane][1] * xs[lane][1]) + xs[lane][2] * xs[lane][2]) + xs[lane][3] * xs[lane][3];
                    }
                    const wsum = warpSum(ss_lanes);
                    const dst_off = (h * seg.ring + (pos % seg.ring)) * head_dim;
                    for (0..32) |lane| {
                        const scale = if (key) clipFactor(wsum[lane], c.qk_clip) else 1.0 / @sqrt(wsum[lane] / @as(f32, head_dim) + c.eps);
                        for (0..4) |i| dst_buf[dst_off + lane * 4 + i] = f32ToBf16(xs[lane][i] * scale);
                    }
                }
            }
        }
    }
}

fn fusedStaticKvConvPrep(segs: []const HostSeg, k_w: []const u16, v_w: []const u16, q_raw: []const u16, rel_raw: []const u16, q_scale: []const u16, rel_scale: []const u16, rpos: []const i32, q_out: []u16, rel_out: []u16, global: bool, write_rel: bool, c: ap.Prep) void {
    const norm: f32 = @sqrt(@as(f32, 5.0));
    for (segs) |seg| {
        for (0..heads) |unit| {
            for (0..seg.rows) |r| {
                const row = seg.row0 + r;
                const tau = tauVal(@bitCast(rpos[row]), global, c.floor, c.alpha);
                prepOneQRel(row * heads + unit, unit, global, tau, write_rel, c, q_raw, rel_raw, q_scale, rel_scale, q_out, rel_out);
            }
        }
        for (0..2 * kv_heads) |kv_unit| {
            const key = kv_unit < kv_heads;
            const h = if (key) kv_unit else kv_unit - kv_heads;
            const hist = if (key) seg.hist0 else seg.hist1;
            const raw = if (key) seg.raw0 else seg.raw1;
            const staged = if (key) seg.staged0 else seg.staged1;
            const weight = if (key) k_w else v_w;
            const kv_buf = if (key) seg.kc else seg.vc;
            var t0: [32][4]u16 = undefined;
            var t1: [32][4]u16 = undefined;
            var t2: [32][4]u16 = undefined;
            var w0: [32][4]f32 = undefined;
            var w1: [32][4]f32 = undefined;
            var w2: [32][4]f32 = undefined;
            var w3: [32][4]f32 = undefined;
            for (0..32) |lane| {
                const c0 = h * head_dim + lane * 4;
                for (0..4) |i| {
                    const ch = c0 + i;
                    t0[lane][i] = hist[ch];
                    t1[lane][i] = hist[kv_width + ch];
                    t2[lane][i] = hist[2 * kv_width + ch];
                    staged[ch] = t0[lane][i];
                    staged[kv_width + ch] = t1[lane][i];
                    staged[2 * kv_width + ch] = t2[lane][i];
                    w0[lane][i] = bf16ToF32(weight[ch * 4 + 0]);
                    w1[lane][i] = bf16ToF32(weight[ch * 4 + 1]);
                    w2[lane][i] = bf16ToF32(weight[ch * 4 + 2]);
                    w3[lane][i] = bf16ToF32(weight[ch * 4 + 3]);
                }
            }
            for (0..seg.rows) |r| {
                var xs: [32][4]f32 = undefined;
                var ss_lanes: [32]f32 = undefined;
                for (0..32) |lane| {
                    const c0 = h * head_dim + lane * 4;
                    for (0..4) |i| {
                        const ch = c0 + i;
                        const t3 = raw[r * kv_width + ch];
                        staged[(3 + r) * kv_width + ch] = t3;
                        var sum = bf16ToF32(t3);
                        sum = sum + w0[lane][i] * bf16ToF32(t0[lane][i]);
                        sum = sum + w1[lane][i] * bf16ToF32(t1[lane][i]);
                        sum = sum + w2[lane][i] * bf16ToF32(t2[lane][i]);
                        sum = sum + w3[lane][i] * bf16ToF32(t3);
                        xs[lane][i] = bf16ToF32(f32ToBf16(sum / norm));
                        t0[lane][i] = t1[lane][i];
                        t1[lane][i] = t2[lane][i];
                        t2[lane][i] = t3;
                    }
                    ss_lanes[lane] = ((xs[lane][0] * xs[lane][0] + xs[lane][1] * xs[lane][1]) + xs[lane][2] * xs[lane][2]) + xs[lane][3] * xs[lane][3];
                }
                const wsum = warpSum(ss_lanes);
                const pos: u32 = @bitCast(rpos[seg.row0 + r]);
                const dst_off = (h * seg.ring + (pos % seg.ring)) * head_dim;
                for (0..32) |lane| {
                    const scale = if (key) clipFactor(wsum[lane], c.qk_clip) else 1.0 / @sqrt(wsum[lane] / @as(f32, head_dim) + c.eps);
                    for (0..4) |i| kv_buf[dst_off + lane * 4 + i] = f32ToBf16(xs[lane][i] * scale);
                }
            }
            if (seg.commit) {
                for (0..32) |lane| {
                    const c0 = h * head_dim + lane * 4;
                    for (0..4) |i| {
                        const ch = c0 + i;
                        hist[ch] = t0[lane][i];
                        hist[kv_width + ch] = t1[lane][i];
                        hist[2 * kv_width + ch] = t2[lane][i];
                    }
                }
            }
        }
    }
}

const SegPair = struct {
    ref: HostSeg,
    fus: HostSeg,

    fn init(a: std.mem.Allocator, prng: *std.Random.DefaultPrng, raw0: []const u16, raw1: []const u16, row0: usize, rows: usize, ring: usize, commit: bool, alias_hist: bool) !SegPair {
        const tap_len = (3 + rows) * kv_width;
        const kv_len = kv_heads * ring * head_dim;
        const s0_r = try a.alloc(u16, tap_len);
        const s1_r = try a.alloc(u16, tap_len);
        const s0_f = try a.alloc(u16, tap_len);
        const s1_f = try a.alloc(u16, tap_len);
        @memset(s0_r, 0x1234);
        @memset(s1_r, 0x1234);
        const h0_r = if (alias_hist) s0_r else try a.alloc(u16, 3 * kv_width);
        const h1_r = if (alias_hist) s1_r else try a.alloc(u16, 3 * kv_width);
        const h0_f = if (alias_hist) s0_f else try a.alloc(u16, 3 * kv_width);
        const h1_f = if (alias_hist) s1_f else try a.alloc(u16, 3 * kv_width);
        fillBf16(prng, h0_r[0 .. 3 * kv_width], 1.5);
        fillBf16(prng, h1_r[0 .. 3 * kv_width], 1.5);
        @memcpy(s0_f, s0_r);
        @memcpy(s1_f, s1_r);
        if (!alias_hist) {
            @memcpy(h0_f, h0_r);
            @memcpy(h1_f, h1_r);
        }
        const kc_r = try a.alloc(u16, kv_len);
        const vc_r = try a.alloc(u16, kv_len);
        const kc_f = try a.alloc(u16, kv_len);
        const vc_f = try a.alloc(u16, kv_len);
        @memset(kc_r, 0x5678);
        @memset(vc_r, 0x5678);
        @memset(kc_f, 0x5678);
        @memset(vc_f, 0x5678);
        return .{
            .ref = .{ .hist0 = h0_r, .raw0 = raw0, .staged0 = s0_r, .hist1 = h1_r, .raw1 = raw1, .staged1 = s1_r, .kc = kc_r, .vc = vc_r, .row0 = row0, .rows = rows, .ring = ring, .commit = commit },
            .fus = .{ .hist0 = h0_f, .raw0 = raw0, .staged0 = s0_f, .hist1 = h1_f, .raw1 = raw1, .staged1 = s1_f, .kc = kc_f, .vc = vc_f, .row0 = row0, .rows = rows, .ring = ring, .commit = commit },
        };
    }

    fn deinit(sp: *const SegPair, a: std.mem.Allocator, alias_hist: bool) void {
        if (!alias_hist) {
            a.free(sp.ref.hist0);
            a.free(sp.ref.hist1);
            a.free(sp.fus.hist0);
            a.free(sp.fus.hist1);
        }
        a.free(sp.ref.staged0);
        a.free(sp.ref.staged1);
        a.free(sp.ref.kc);
        a.free(sp.ref.vc);
        a.free(sp.fus.staged0);
        a.free(sp.fus.staged1);
        a.free(sp.fus.kc);
        a.free(sp.fus.vc);
    }
};

test "attention prep fuse: shader contract, ABI and eligibility gating" {
    const shader = src.attention_prep_fuse;
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, shader, "#pragma METAL fp contract(off)"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, shader, "kernel void tf_ink2_rel_table_from_raw("));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, shader, "kernel void tf_ink2_static_kv_conv_prep("));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, shader, "[[max_total_threads_per_threadgroup(256)]]"));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, shader, "[[max_total_threads_per_threadgroup(32)]]"));
    try t.expectEqual(@as(usize, 20), @sizeOf(ap.RelTableFromRawArgs));
    try t.expectEqual(@as(usize, 24), @sizeOf(ap.KvTarget));
    try t.expectEqual(@as(usize, 40), @sizeOf(ap.StaticKvConvPrepArgs));
    try t.expect(ap.max_kv_targets * @sizeOf(ap.KvTarget) <= 4096);
    try t.expect(!ap.canFuseKvConvPrep(false, true, 1, 1, 16, false));
    try t.expect(!ap.canFuseKvConvPrep(true, false, 1, 1, 16, false));
    try t.expect(!ap.canFuseKvConvPrep(true, true, 2, 2, 16, true));
    try t.expect(!ap.canFuseKvConvPrep(true, true, 1, 17, 16, false));
    try t.expect(!ap.canFuseKvConvPrep(true, true, 0, 0, 16, false));
    try t.expect(!ap.canFuseKvConvPrep(true, true, 65, 65, 16, false));
    try t.expect(ap.canFuseKvConvPrep(true, true, 1, 1, 16, false));
    try t.expect(ap.canFuseKvConvPrep(true, true, 1, 16, 16, false));
    try t.expect(ap.canFuseKvConvPrep(true, true, 2, 32, 16, false));
    try t.expect(ap.canFuseKvConvPrep(true, true, 64, 64, 16, false));
}

test "attention prep fuse: relTableFromRaw is bit-exact across local, global and row counts" {
    const a = t.allocator;
    const c = ap.Prep{};
    var prng = std.Random.DefaultPrng.init(0x164a_77e1);
    const rel_scale = try a.alloc(u16, rel_width);
    defer a.free(rel_scale);
    const proj = try a.alloc(u16, rel_dim * extent);
    defer a.free(proj);
    fillBf16(&prng, rel_scale, 2.5);
    fillBf16(&prng, proj, 0.75);
    for ([_]bool{ false, true }) |global| {
        for ([_]usize{ 1, 4, 8, 16, 32, 64 }) |rows| {
            const rel_raw = try a.alloc(u16, rows * rel_width);
            defer a.free(rel_raw);
            const rpos = try a.alloc(i32, rows);
            defer a.free(rpos);
            const rel_prep = try a.alloc(u16, rows * rel_width);
            defer a.free(rel_prep);
            const tab_ref = try a.alloc(u16, rows * heads * extent);
            defer a.free(tab_ref);
            const tab_fused = try a.alloc(u16, rows * heads * extent);
            defer a.free(tab_fused);
            fillBf16(&prng, rel_raw, 3.0);
            for (rpos, 0..) |*p, i| p.* = if (i % 3 == 0) @intCast(i * 17) else if (i % 3 == 1) @intCast(8191 + i) else @intCast(16384 + i * 257);
            unfusedRelTable(rows, global, c, rpos, rel_raw, rel_scale, proj, rel_prep, tab_ref);
            fusedRelTableFromRaw(rows, global, c, rpos, rel_raw, rel_scale, proj, tab_fused);
            try t.expectEqualSlices(u16, tab_ref, tab_fused);
        }
    }
}

fn checkStaticKvCase(a: std.mem.Allocator, prng: *std.Random.DefaultPrng, k_w: []const u16, v_w: []const u16, q_scale: []const u16, rel_scale: []const u16, n_segs: usize, seg_rows: usize, commit: bool, write_rel: bool, alias_hist: bool) !void {
    const c = ap.Prep{};
    const rings = [_]usize{ 32, 48, 64, 40, 32, 48, 64, 40 };
    const start_pos = [_]i32{ 30, 46, 62, 0, 127, 94, 0, 38 };
    const total = n_segs * seg_rows;
    const q_raw = try a.alloc(u16, total * query_width);
    defer a.free(q_raw);
    const rel_raw = try a.alloc(u16, total * rel_width);
    defer a.free(rel_raw);
    const k_raw = try a.alloc(u16, total * kv_width);
    defer a.free(k_raw);
    const v_raw = try a.alloc(u16, total * kv_width);
    defer a.free(v_raw);
    const rpos = try a.alloc(i32, total);
    defer a.free(rpos);
    fillBf16(prng, q_raw, 3.5);
    fillBf16(prng, rel_raw, 3.0);
    fillBf16(prng, k_raw, 4.0);
    fillBf16(prng, v_raw, 4.0);
    for (0..n_segs) |si| for (0..seg_rows) |r| {
        rpos[si * seg_rows + r] = start_pos[si] + @as(i32, @intCast(r));
    };
    const q_ref = try a.alloc(u16, total * query_width);
    defer a.free(q_ref);
    const q_fus = try a.alloc(u16, total * query_width);
    defer a.free(q_fus);
    const rel_ref = try a.alloc(u16, total * rel_width);
    defer a.free(rel_ref);
    const rel_fus = try a.alloc(u16, total * rel_width);
    defer a.free(rel_fus);
    @memset(rel_fus, 0xbeef);
    const k_tmp = try a.alloc(u16, total * kv_width);
    defer a.free(k_tmp);
    const v_tmp = try a.alloc(u16, total * kv_width);
    defer a.free(v_tmp);
    var pairs: [8]SegPair = undefined;
    var ref_segs: [8]HostSeg = undefined;
    var fus_segs: [8]HostSeg = undefined;
    for (0..n_segs) |si| {
        const row0 = si * seg_rows;
        pairs[si] = try SegPair.init(a, prng, k_raw[row0 * kv_width .. (row0 + seg_rows) * kv_width], v_raw[row0 * kv_width .. (row0 + seg_rows) * kv_width], row0, seg_rows, rings[si], commit, alias_hist);
        ref_segs[si] = pairs[si].ref;
        fus_segs[si] = pairs[si].fus;
    }
    defer for (0..n_segs) |si| pairs[si].deinit(a, alias_hist);
    unfusedStaticKvConvPrep(ref_segs[0..n_segs], k_w, v_w, q_raw, rel_raw, q_scale, rel_scale, rpos, q_ref, rel_ref, k_tmp, v_tmp, false, c);
    fusedStaticKvConvPrep(fus_segs[0..n_segs], k_w, v_w, q_raw, rel_raw, q_scale, rel_scale, rpos, q_fus, rel_fus, false, write_rel, c);
    try t.expectEqualSlices(u16, q_ref, q_fus);
    if (write_rel) try t.expectEqualSlices(u16, rel_ref, rel_fus) else for (rel_fus) |v| try t.expectEqual(@as(u16, 0xbeef), v);
    for (0..n_segs) |si| {
        try t.expectEqualSlices(u16, ref_segs[si].kc, fus_segs[si].kc);
        try t.expectEqualSlices(u16, ref_segs[si].vc, fus_segs[si].vc);
        try t.expectEqualSlices(u16, ref_segs[si].staged0, fus_segs[si].staged0);
        try t.expectEqualSlices(u16, ref_segs[si].staged1, fus_segs[si].staged1);
        try t.expectEqualSlices(u16, ref_segs[si].hist0, fus_segs[si].hist0);
        try t.expectEqualSlices(u16, ref_segs[si].hist1, fus_segs[si].hist1);
    }
}

test "attention prep fuse: staticKvConvPrep is bit-exact across segments, rows, commit, wrap and aliasing" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x164b_c0de);
    const k_w = try a.alloc(u16, kv_width * 4);
    defer a.free(k_w);
    const v_w = try a.alloc(u16, kv_width * 4);
    defer a.free(v_w);
    const q_scale = try a.alloc(u16, query_width);
    defer a.free(q_scale);
    const rel_scale = try a.alloc(u16, rel_width);
    defer a.free(rel_scale);
    fillBf16(&prng, k_w, 0.8);
    fillBf16(&prng, v_w, 0.8);
    fillBf16(&prng, q_scale, 2.0);
    fillBf16(&prng, rel_scale, 2.5);
    for ([_]usize{ 1, 2, 4, 8 }) |n_segs| {
        for ([_]usize{ 1, 2, 4, 8 }) |seg_rows| {
            for ([_]bool{ false, true }) |commit| {
                for ([_]bool{ false, true }) |write_rel| {
                    try checkStaticKvCase(a, &prng, k_w, v_w, q_scale, rel_scale, n_segs, seg_rows, commit, write_rel, false);
                }
            }
        }
    }
    try checkStaticKvCase(a, &prng, k_w, v_w, q_scale, rel_scale, 1, 4, false, true, true);
}
