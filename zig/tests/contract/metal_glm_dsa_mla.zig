//! GLM-5.3's M5 NAX latent attention splits (glm_mla_attend_m5) and their merge under gates 1-4, via kernels.attend.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const kn = tf.glm_dsa.kernels;

const lat = 512;
const rope = 64;
const key = lat + rope;
const slot_keys = 4096;
const scale: f32 = 0.0625;
const u32f: f64 = 0x1p-24;

/// A score's 576 products, then a key's share of the latent sums: at most keys + 576 fp32 roundings deep.
fn depth(s: c.Shape) usize {
    return s.k + key;
}

/// One decode row at the full 2048-key top-k over one Mac's 64 heads; four rows early in context over a rank's 32.
const served = [_]c.Shape{
    .{ .rows = 1, .n = 64, .k = 2048 },
    .{ .rows = 4, .n = 32, .k = 777 },
};

pub fn spec(name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .out = .f32,
        .nan = .propagate,
        // 32 heads a threadgroup, 16 keys a tile
        .tiles = .{ .{}, .{ .size = 32, .step = 16, .min = 16 }, .{ .size = 16, .step = 1, .min = 1 } },
        .served = &served,
        .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the opted-in M5 arithmetic rounds each probability to bf16 before P x V; that 2^-8 outweighs any accumulator change" },
    };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipes: kn.Pipelines,
    control: ?g.Gate,
    shape: c.Shape = undefined,
    runs: usize = 0,
    q: []f32 = &.{},
    cache: []u16 = &.{},
    keys: []u32 = &.{},
    /// Each (row, head)'s relative probability error from its scores and exp, for the derived allowance.
    err: []f64 = &.{},
    qlat: rig_.Ref = undefined,
    qrope: rig_.Ref = undefined,
    rows: rig_.Ref = undefined,
    list: rig_.Ref = undefined,
    kv: rig_.Ref = undefined,
    partial: rig_.Ref = undefined,
    olat: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: ?g.Gate) !Probe {
        const text = try tf.frags.source(device, a, sources.glm_dsa_mla_m5);
        defer a.free(text);
        // only the fields attend reads: the split M5 kernel, the merge, and no prompt-width kernel
        var p: kn.Pipelines = undefined;
        p.mla_legacy = false;
        p.mla_attend_m5_nosplit = null;
        p.mla_attend_m5 = try rig_.pipeline(device, text, "glm_mla_attend_m5");
        errdefer p.mla_attend_m5.?.deinit();
        p.merge = try rig_.pipeline(device, sources.glm_dsa_mla, "glm_mla_merge");
        p.attend = p.merge;
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipes = p, .control = control };
    }

    pub fn deinit(p: *Probe) void {
        inline for (.{ p.q, p.cache, p.keys, p.err }) |s| p.a.free(s);
        p.pipes.mla_attend_m5.?.deinit();
        p.pipes.merge.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Probe, name: []const u8) g.Kernel {
        return .{ .spec = spec(name), .ctx = p, .vt = &vt, .control = p.control };
    }

    const vt = g.hooks(Probe);

    fn bf(rng: std.Random, span: f32) f32 {
        return c.fromBf16(c.toBf16((rng.float(f32) * 2 - 1) * span));
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n > 64 or shape.k == 0 or shape.k > slot_keys / 2) return false;
        p.rig.reset();
        p.shape = shape;
        p.runs = 0;
        inline for (.{ &p.q, &p.cache, &p.keys, &p.err }) |s| {
            p.a.free(s.*);
            s.* = &.{};
        }
        const rows = shape.rows;
        const heads = shape.n;
        const nk = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        // queries and keys are bf16 values, so the kernel's bf16 operands are the reference's own
        p.q = try p.a.alloc(f32, rows * heads * key);
        for (p.q) |*v| v.* = bf(rng, 1);
        p.cache = try p.a.alloc(u16, slot_keys * key);
        for (p.cache, 0..) |*v, i| v.* = c.toBf16(if (i % key == 0) 0.5 + rng.float(f32) else (rng.float(f32) * 2 - 1));
        if (fill == .nonfinite) {
            // latent dimension 0 of every key is positive: +inf makes every score +inf, -inf every score -inf
            if (rows > 0) p.q[0] = std.math.inf(f32);
            if (rows > 1 and heads > 1) p.q[(heads + 1) * key] = -std.math.inf(f32);
        }
        p.keys = try p.a.alloc(u32, rows * nk);
        for (0..rows) |r| for (0..nk) |j| {
            p.keys[r * nk + j] = @intCast((j * 3 + r * 7) % slot_keys);
        };
        p.err = try p.a.alloc(f64, rows * heads);
        const qlat = try p.a.alloc(f32, rows * heads * lat);
        defer p.a.free(qlat);
        const qrope = try p.a.alloc(f32, rows * heads * rope);
        defer p.a.free(qrope);
        for (0..rows * heads) |rh| {
            @memcpy(qlat[rh * lat ..][0..lat], p.q[rh * key ..][0..lat]);
            @memcpy(qrope[rh * rope ..][0..rope], p.q[rh * key + lat ..][0..rope]);
        }
        // planted: the device sees non-finite queries as zero
        if (p.control == .nonfinite) for (qlat) |*v| {
            if (!std.math.isFinite(v.*)) v.* = 0;
        };
        p.qlat = try p.rig.input(std.mem.sliceAsBytes(qlat));
        p.qrope = try p.rig.input(std.mem.sliceAsBytes(qrope));
        const table = try p.a.alloc(kn.Row, rows);
        defer p.a.free(table);
        // planted: each row's list cut to its first key
        for (table, 0..) |*t, r| t.* = .{ .slot = 0, .pos = slot_keys - 1, .list = @intCast(r * nk), .nkeys = if (p.control == .shapes) 1 else @intCast(nk) };
        p.rows = try p.rig.input(std.mem.sliceAsBytes(table));
        p.list = try p.rig.input(std.mem.sliceAsBytes(p.keys));
        p.kv = try p.rig.input(std.mem.sliceAsBytes(p.cache));
        p.partial = try p.rig.scratch(rows * heads * kn.splits * (lat + 2) * 4);
        p.olat = try p.rig.output(rows * heads * lat * 4);
        return true;
    }

    pub fn run(p: *Probe) !void {
        defer p.runs += 1;
        const s = p.shape;
        // planted: every other run doubles the score scale
        const sc = if (p.control == .repeat and p.runs % 2 == 1) 2 * scale else scale;
        const args = kn.MlaArgs{ .rows = @intCast(s.rows), .heads = @intCast(s.n), .slot_keys = slot_keys, .proj_stride = 0, .q_stride = 0, .scale = sc, .kvb = 0, .kvb_scale = 0 };
        const ref = struct {
            fn of(r: rig_.Ref) kn.Ref {
                return .{ .buf = r.buf, .off = r.off };
            }
        }.of;
        const pass = p.rig.begin();
        kn.attend(&p.pipes, pass.e, ref(p.qlat), ref(p.qrope), ref(p.rows), ref(p.list), ref(p.kv), args, ref(p.partial), ref(p.olat));
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n * lat;
    }

    fn cacheAt(p: *Probe, j: usize, i: usize) f64 {
        return c.fromBf16(p.cache[j * key + i]);
    }

    /// Row r, head h: each listed key's score in float64 (or as `acc` would sum it), and its terms' magnitude.
    fn scores(p: *Probe, r: usize, h: usize, acc: ?c.Accum, order: g.Order, s: []f64, abs: []f64, t: []f64) void {
        const q = p.q[(r * p.shape.n + h) * key ..][0..key];
        for (s, abs, p.keys[r * p.shape.k ..][0..p.shape.k]) |*sj, *aj, kid| {
            var sum: f64 = 0;
            var mag: f64 = 0;
            for (t[0..key], q, 0..) |*term, qi, i| {
                term.* = @as(f64, qi) * p.cacheAt(kid, i);
                sum += term.*;
                mag += @abs(term.*);
            }
            sj.* = scale * (if (acc) |x| contract.rows.sumIn(x, order, t[0..key]) else sum);
            aj.* = scale * mag;
        }
    }

    /// Softmax over the listed keys, then the probability-weighted latent sums; `acc` null: float64 throughout.
    fn attention(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const nk = p.shape.k;
        const buf = try p.a.alloc(f64, 3 * nk + @max(nk, key));
        defer p.a.free(buf);
        const s = buf[0..nk];
        const abs = buf[nk .. 2 * nk];
        const pr = buf[2 * nk .. 3 * nk];
        const t = buf[3 * nk ..];
        for (0..p.shape.rows) |r| for (0..p.shape.n) |h| {
            p.scores(r, h, acc, order, s, abs, t);
            var m = -std.math.inf(f64);
            var worst: f64 = 0;
            for (s, abs) |v, x| {
                m = @max(m, v);
                worst = @max(worst, x);
            }
            var l: f64 = 0;
            for (pr, s) |*v, x| {
                v.* = @exp(x - m);
                l += v.*;
            }
            var spread: f64 = 0;
            for (s) |x| spread = @max(spread, @abs(x - m));
            const rh = r * p.shape.n + h;
            // a score's fp32 sums, then its difference from the maximum and exp: a probability's relative error
            if (mag != null) p.err[rh] = 2 * c.gamma(key + 1, u32f) * worst + u32f * spread + 4 * u32f;
            for (0..lat) |col| {
                var sum: f64 = 0;
                var size: f64 = 0;
                for (t[0..nk], pr, p.keys[r * nk ..][0..nk]) |*term, pj, kid| {
                    term.* = pj * p.cacheAt(kid, col);
                    sum += term.*;
                    size += @abs(term.*);
                }
                const o = rh * lat + col;
                want[o] = (if (acc) |x| contract.rows.sumIn(x, order, t[0..nk]) else sum) / l;
                if (mag) |mm| mm[o] = size / l;
            }
        };
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        return p.attention(null, .sequential, want, mag);
    }

    /// Declared arithmetic: each probability rounded to bf16 for P x V (2^-8 of each term), its own error, fp32 sums.
    pub fn bounds(p: *Probe, want: []const f64, mag: []const f64, allow: []f64) !void {
        const sums = c.gamma(@floatFromInt(p.shape.k + 8 * (p.shape.k / 16 + kn.splits) + 8), u32f);
        for (allow, want, mag, 0..) |*l, w, m, o| {
            const e = p.err[o / lat];
            l.* = m * (0x1p-8 + 3 * e + 3 * sums) + 2 * u32f * @abs(w) + 0x1p-140;
        }
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.attention(acc, order, out, null);
    }
};

pub const list = [_]struct { control: ?g.Gate, name: []const u8 }{
    .{ .control = null, .name = "metal glm dsa m5 glm_mla_attend_m5 bf16 cache, then glm_mla_merge" },
    .{ .control = .nonfinite, .name = "control: metal glm dsa m5 mla attend, non-finite queries zeroed on the device" },
    .{ .control = .repeat, .name = "control: metal glm dsa m5 mla attend, every other run at twice the scale" },
    .{ .control = .shapes, .name = "control: metal glm dsa m5 mla attend, each key list cut to one key" },
};
