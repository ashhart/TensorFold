//! The opt-in FP8 attention (nemotron_decision_fp8.cu): head-wide K and V scales, e4m3 packing, and the attention.
const std = @import("std");
const cuda = @import("cuda");
const gpu_check = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const rows_ = contract.rows;
const attn = @import("contract_attn.zig");
const common = @import("contract_nemotron_decision_common.zig");
const fp8 = common.fam.attention_fp8;

const D = common.head_dim;
const H = common.heads;
const KV = common.kv_heads;
const tile_rows = common.nd.rows_per_tile;
const smem = 65536;
/// rcp.approx and ex2.approx are within 2 ulps: the checks allow 4.
const approx: f32 = 4 * 0x1p-23;

const why = "e4m3 values cap the stress values near 2^13: P x V runs on FP8 tensor cores with fp32 sums, and gate 3 bounds them";

fn one(_: c.Shape) usize {
    return 1;
}

fn keyChain(s: c.Shape) usize {
    return s.k + 128;
}

/// Rows a pass holds (n: the 16 head scales, or 32 query heads; k: the most keys a row sees).
const scale_served = [_]c.Shape{ .{ .rows = 1, .n = 16, .k = 1 }, .{ .rows = 7, .n = 16, .k = 1 }, .{ .rows = 600, .n = 16, .k = 1 }, .{ .rows = 4096, .n = 16, .k = 1 } };
/// The run wrapper at edge row counts: one row, a 17-row read, a tile and one, past four tiles, a long pass.
const run_served = [_]c.Shape{ .{ .rows = 129, .n = H, .k = 40 }, .{ .rows = 1, .n = H, .k = 1 }, .{ .rows = 17, .n = H, .k = 17 }, .{ .rows = 33, .n = H, .k = 33 }, .{ .rows = 600, .n = H, .k = 300 } };
const attn_served = [_]c.Shape{ .{ .rows = 300, .n = H, .k = 130 }, .{ .rows = 1, .n = H, .k = 1 }, .{ .rows = 45, .n = H, .k = 33 }, .{ .rows = 800, .n = H, .k = 520 } };

pub const Case = struct {
    pub const Which = enum { amax, pack, own, shared, run };
    rig: common.Rig,
    arena: std.heap.ArenaAllocator,
    f: *const fp8.Fp8Attention,
    which: Which,
    control: bool,
    rows: usize = 0,
    k: []u16 = &.{},
    v: []u16 = &.{},
    q: []u16 = &.{},
    s: [16]u32 = @splat(0),
    kv: []u8 = &.{},
    seg: []i32 = &.{},
    tile: []i32 = &.{},
    of: []usize = &.{},
    dev: [6]u64 = @splat(0),
    kvs: u64 = 0,
    out: u64 = 0,
    msg: [240]u8 = undefined,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, f: *const fp8.Fp8Attention, which: Which, control: bool) !Case {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .f = f, .which = which, .control = control };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    fn attends(self: *const Case) bool {
        return self.which == .own or self.which == .shared;
    }

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.which) {
            .amax => if (self.control) "control nemotron_decision_fp8 tf_nd8_amax skips the last head" else "nemotron_decision_fp8 tf_nd8_amax",
            .pack => if (self.control) "control nemotron_decision_fp8 tf_nd8_pack skips the last head" else "nemotron_decision_fp8 tf_nd8_pack",
            .run => if (self.control) "control nemotron_decision_fp8 Fp8Attention.run omits the last tile" else "nemotron_decision_fp8 Fp8Attention.run (amax, pack, attention)",
            inline else => |w| if (self.control) "control nemotron_decision_fp8 tf_nd8_attn " ++ @tagName(w) ++ " omits the last tile" else "nemotron_decision_fp8 tf_nd8_attn " ++ @tagName(w),
        };
        if (self.attends()) return .{
            .name = name,
            .accum = .f32,
            .depth = keyChain,
            .ops = 2,
            .out = .bf16,
            .tiles = .{ .{ .size = tile_rows }, .{}, .{ .size = 128 } },
            .served = &attn_served,
            .sums = .{ .f16 = 0, .bf16 = 0, .why = why },
        };
        if (self.which == .run) return .{
            .name = name,
            .accum = .none,
            .depth = one,
            .out = .bf16,
            .tiles = .{ .{ .size = tile_rows }, .{}, .{} },
            .served = &run_served,
        };
        return .{
            .name = name,
            .accum = .none,
            .depth = one,
            .out = if (self.which == .amax) .f32 else .raw,
            .nan = .{ .stated = "a NaN drops its warp's values from the head's maximum; e4m3 codes saturate, NaN gives 0x7f" },
            .tiles = .{ .{ .size = if (self.which == .amax) 16 else tile_rows }, .{}, .{} },
            .served = &scale_served,
        };
    }

    const vt = common.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    pub fn count(self: *Case) usize {
        return switch (self.which) {
            .amax => 16,
            .pack => 16 * self.rows * D,
            else => self.rows * H * D,
        };
    }

    fn sv(self: *const Case, h: usize) f32 {
        return @bitCast(self.s[h]);
    }

    /// tf_nd8_amax: per warp the largest |bf16| bits (NaN above inf) / 448, at least 1e-12; per head the warps' max.
    fn scales(self: *const Case) [16]u32 {
        const blocks: usize = @min(128, (self.rows + 15) / 16);
        var out: [16]u32 = @splat(0);
        for (&out, 0..) |*o, h| {
            const src = if (h < 8) self.k else self.v;
            for (0..blocks * common.threads / 32) |w| {
                var mx: u16 = 0;
                for (0..32) |lane| {
                    var i = (w / 8) * common.threads + (w % 8) * 32 + lane;
                    while (i < self.rows * 16) : (i += blocks * common.threads) for (src[((i / 16) * KV + h % 8) * D + (i % 16) * 8 ..][0..8]) |b| {
                        mx = @max(mx, b & 0x7fff);
                    };
                }
                const a: f32 = @bitCast(@as(u32, mx) << 16);
                o.* = @max(o.*, @as(u32, @bitCast(common.fmaxf(1e-12, a / 448.0))));
            }
        }
        return out;
    }

    /// One head row's 16-value chunk as tf_nd8_pack lays it out: K in order, V interleaved halves.
    fn layout(h: usize, codes: *const [16]u8, out: []u8) void {
        for (0..16) |j| out[j] = if (h < 8) codes[j] else codes[(j % 2) * 8 + j / 2];
    }

    fn values(self: *Case, a: std.mem.Allocator, rng: std.Random, fill: g.Fill) !void {
        self.k = try a.alloc(u16, self.rows * KV * D);
        self.v = try a.alloc(u16, self.rows * KV * D);
        for ([_][]u16{ self.k, self.v }) |x| for (x, 0..) |*e, i| {
            e.* = c.toBf16(rng.floatNorm(f32) * (if (i % 97 == 5) @as(f32, 6) else 1));
        };
        if (fill == .nonfinite) {
            self.k[(0 * KV + 2) * D + 7] = c.toBf16(std.math.nan(f32));
            self.v[(@as(usize, @intFromBool(self.rows > 1)) * KV + 3) * D + 9] = c.toBf16(std.math.inf(f32));
            self.v[(@as(usize, if (self.rows > 2) 2 else 0) * KV + 4) * D + 10] = c.toBf16(-std.math.inf(f32));
        }
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0) return false;
        const scales_only = self.which == .amax or self.which == .pack;
        if (!scales_only and (shape.n != H or shape.k == 0)) return false;
        if (scales_only and shape.n != 16) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.rows = shape.rows;
        try self.values(a, rng, if (scales_only) fill else .random);
        if (scales_only) {
            self.s = self.scales();
            self.dev[0] = try self.rig.input(std.mem.sliceAsBytes(self.k));
            self.dev[1] = try self.rig.input(std.mem.sliceAsBytes(self.v));
            if (self.which == .pack) self.dev[2] = try self.rig.input(std.mem.sliceAsBytes(&self.s));
            self.out = try self.rig.output(self.count() * (if (self.which == .amax) @as(usize, 4) else 1));
            return true;
        }
        const sg = try common.segments(a, self.which == .shared, shape.rows, shape.k);
        self.seg = sg.seg;
        self.tile = sg.tile;
        self.of = try a.alloc(usize, shape.rows);
        for (0..self.seg.len / 4) |sn| for (0..@intCast(self.seg[4 * sn + 1])) |j| {
            self.of[@as(usize, @intCast(self.seg[4 * sn])) + j] = sn;
        };
        self.q = try a.alloc(u16, self.rows * H * D);
        for (self.q) |*e| e.* = attn.normal(rng);
        if (fill == .stress) self.stress(rng);
        if (self.which == .run) {
            if (fill == .nonfinite) self.q[3] = c.toBf16(std.math.nan(f32));
            for ([_][]const u8{ std.mem.sliceAsBytes(self.q), std.mem.sliceAsBytes(self.k), std.mem.sliceAsBytes(self.v), std.mem.sliceAsBytes(self.seg), std.mem.sliceAsBytes(self.tile) }, self.dev[0..5]) |bytes, *p| p.* = try self.rig.input(bytes);
            self.dev[5] = try self.rig.scratch(64);
            self.kvs = try self.rig.scratch(16 * self.rows * D);
            self.out = try self.rig.output(self.count() * 2);
            return true;
        }
        self.s = self.scales();
        // the attention's K and V codes: each value over its head's scale, rounded once
        self.kv = try a.alloc(u8, 16 * self.rows * D);
        for (0..16) |h| for (0..self.rows) |r| for (0..8) |chunk| {
            const src = if (h < 8) self.k else self.v;
            var codes: [16]u8 = undefined;
            for (&codes, 0..) |*cd, j| cd.* = common.e4m3(@floatCast(@as(f64, common.val(src[(r * KV + h % 8) * D + chunk * 16 + j])) / self.sv(h)));
            layout(h, &codes, self.kv[((h * self.rows + r) * 8 + chunk) * 16 ..][0..16]);
        };
        if (fill == .nonfinite) self.plant();
        for ([_][]const u8{ std.mem.sliceAsBytes(self.q), self.kv, std.mem.sliceAsBytes(&self.s), std.mem.sliceAsBytes(self.seg), std.mem.sliceAsBytes(self.tile) }, self.dev[0..5]) |bytes, *p| p.* = try self.rig.input(bytes);
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    /// NaN in a query; a K code of NaN (0x7f); +448 and -448 V codes rows others see.
    fn plant(self: *Case) void {
        self.q[(0 * H + 0) * D + 3] = c.toBf16(std.math.nan(f32));
        if (self.rows > 1) self.kv[((2 * self.rows + 1) * 8) * 16 + 4] = 0x7f;
        if (self.rows > 2) self.kv[(((8 + 1) * self.rows + 2) * 8) * 16 + 6] = 0x7f;
    }

    /// Gate 4: every key of a head alike (each p is exact), V integers to 16 mirrored over a segment's rows.
    fn stress(self: *Case, rng: std.Random) void {
        var key: [D]u16 = undefined;
        for (&key) |*e| e.* = attn.normal(rng);
        for (0..self.rows * KV) |i| @memcpy(self.k[i * D ..][0..D], &key);
        @memset(self.v, 0);
        for (0..self.seg.len / 4) |sg| {
            const x = self.seg[4 * sg ..][0..4];
            // shared: one read is the trunk and its first branch, contiguous rows; the other branches stay zero
            if (self.which == .shared and sg > 0) break;
            const len: usize = @intCast(if (self.which == .shared and self.seg.len >= 8) x[1] + self.seg[5] else x[1]);
            for (0..KV) |kh| for (0..D) |e| for (0..len / 2) |j| {
                const val: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 16));
                const r0: usize = @as(usize, @intCast(x[0])) + j;
                self.v[(r0 * KV + kh) * D + e] = c.toBf16(val);
                self.v[((r0 + len / 2) * KV + kh) * D + e] = c.toBf16((if (j < 8) @as(f32, 1) else 0) - val);
            };
            // pin each head's maximum at 28 (scale 1/16), so 28 and every integer to 16 are exact codes
            for (0..KV) |kh| self.v[(@as(usize, @intCast(x[0])) * KV + kh) * D + D - 1] = c.toBf16(28);
        }
    }

    fn scale() f32 {
        return @floatCast(1 / @sqrt(@as(f64, D)));
    }

    pub fn run(self: *Case) !void {
        const cut: usize = @intFromBool(self.control);
        const rows: i32 = @intCast(self.rows);
        switch (self.which) {
            .amax => {
                try self.rig.zero(self.out, 64);
                try common.launch(&self.rig, self.f.amax, @min(128, (self.rows + 15) / 16), 16 - cut, 0, .{ self.dev[0], self.dev[1], self.out, rows });
            },
            .run => {
                const sc: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.dev[5], .len = 64, .borrowed = true };
                try self.f.run(self.rig.s, self.dev[0], self.dev[1], self.dev[2], self.out, self.dev[3], self.dev[4], self.tile.len / 2 - cut, self.rows, sc, self.kvs, scale());
                try self.rig.s.synchronize();
            },
            .pack => try common.launch(&self.rig, self.f.pack, (self.rows + 31) / 32, 16 - cut, 0, .{ self.dev[0], self.dev[1], self.dev[2], self.out, rows }),
            else => try common.launch(&self.rig, self.f.attn, self.tile.len / 2 - cut, 8, smem, .{ self.dev[0], self.dev[1], self.dev[2], self.out, self.dev[3], self.dev[4], rows, scale() }),
        }
    }

    /// tf_nd8_pack's codes: rcp.approx of the scale is within `approx`, so each code lies between the ends' codes.
    fn packCheck(self: *Case, got: []const u8) ?[]const u8 {
        for (0..16) |h| for (0..self.rows) |r| for (0..8) |chunk| {
            const src = if (h < 8) self.k else self.v;
            const inv: f64 = 1 / @as(f64, self.sv(h));
            var lo: [16]u8 = undefined;
            var hi: [16]u8 = undefined;
            for (0..16) |j| {
                const x: f64 = common.val(src[(r * KV + h % 8) * D + chunk * 16 + j]);
                const s0: f32 = @floatCast(inv * (1 - approx));
                const s1: f32 = @floatCast(inv * (1 + approx));
                lo[j] = common.e4m3(@as(f32, @floatCast(x)) * s0);
                hi[j] = common.e4m3(@as(f32, @floatCast(x)) * s1);
            }
            var a: [16]u8 = undefined;
            var b: [16]u8 = undefined;
            layout(h, &lo, &a);
            layout(h, &hi, &b);
            const at = ((h * self.rows + r) * 8 + chunk) * 16;
            for (got[at..][0..16], a, b, 0..) |x, p, q, j| {
                const vx = common.e4m3Value(x);
                const vp = common.e4m3Value(p);
                const vq = common.e4m3Value(q);
                const nan = std.math.isNan(vp) or std.math.isNan(vq);
                if (nan and std.math.isNan(vx)) continue;
                if (!nan and vx >= @min(vp, vq) and vx <= @max(vp, vq)) continue;
                return std.fmt.bufPrint(&self.msg, "head {d} row {d} byte {d}: code 0x{x:0>2} outside 0x{x:0>2} to 0x{x:0>2}", .{ h, r, chunk * 16 + j, x, p, q }) catch "a code outside its range";
            }
        };
        return null;
    }

    fn keys(self: *const Case, row: usize) [2][2]usize {
        const s = self.seg[4 * self.of[row] ..][0..4];
        return .{ .{ @intCast(s[2]), @intCast(s[3]) }, .{ @intCast(s[0]), @intCast(s[1]) } };
    }

    /// A K or V code of key row `kr`, head `h` (V's 8 to 15), element e, dequantized.
    fn kvValue(self: *const Case, h: usize, kr: usize, e: usize) f64 {
        const chunk = e / 16;
        const j = e % 16;
        const pos = if (h < 8) j else (j % 8) * 2 + j / 8;
        return @as(f64, common.e4m3Value(self.kv[((h * self.rows + kr) * 8 + chunk) * 16 + pos])) * self.sv(h);
    }

    /// Output head i in float64 over the e4m3 query, keys and values; its bound: P's e4m3, ties, approximations, bf16.
    fn head(self: *Case, i: usize, q: []f64, slack: []f64, p: []f64, want: []f64, tol: []f64) void {
        const row = i / H;
        const h = i % H;
        const kh = h / (H / KV);
        var m: f32 = 1e-12;
        for (0..D) |e| m = common.fmaxf(m, @abs(common.val(self.q[(row * H + h) * D + e])));
        for (q, slack, 0..) |*qv, *sl, e| {
            const x = @as(f64, common.val(self.q[(row * H + h) * D + e])) * 448 / m;
            const code = common.e4m3(@floatCast(x));
            const lo = common.e4m3(@floatCast(x * (1 - approx)));
            const hi = common.e4m3(@floatCast(x * (1 + approx)));
            qv.* = @as(f64, common.e4m3Value(code)) * m / 448;
            sl.* = @abs(@as(f64, common.e4m3Value(hi)) - common.e4m3Value(lo)) * m / 448;
        }
        const spans = self.keys(row);
        var n: usize = 0;
        var top: f64 = -std.math.inf(f64);
        var shift: f64 = 0;
        for (spans) |span| for (0..span[1]) |j| {
            var s: f64 = 0;
            var d: f64 = 0;
            for (0..D) |e| {
                const kv = self.kvValue(kh, span[0] + j, e);
                s += q[e] * kv;
                d += slack[e] * @abs(kv);
            }
            p[n] = s * scale();
            top = if (std.math.isNan(p[n]) or std.math.isNan(top)) std.math.nan(f64) else @max(top, p[n]);
            shift = @max(shift, d * scale());
            n += 1;
        };
        var l: f64 = 0;
        for (p[0..n]) |*x| {
            x.* = @exp(x.* - top);
            l += x.*;
        }
        @memset(want, 0);
        var mag: [D]f64 = @splat(0);
        var all: [D]f64 = @splat(0);
        n = 0;
        for (spans) |span| for (0..span[1]) |j| {
            for (0..D) |e| {
                const v = self.kvValue(8 + kh, span[0] + j, e);
                want[e] += p[n] * v;
                mag[e] += p[n] * @abs(v);
                all[e] += @abs(v);
            }
            n += 1;
        };
        for (want, tol, mag, all) |*w, *t, mg, al| {
            w.* /= l;
            const spread = mg / l;
            t.* = spread * (0x1p-4 + 0x1p-12 + (@exp(2 * shift) - 1)) + al * 0x1p-18 + @abs(w.*) * 0x1p-7 + 1e-6;
        }
    }

    fn attnCheck(self: *Case, got: []const u8, at: g.Gate) !?[]const u8 {
        const a = self.arena.allocator();
        var most: usize = 1;
        for (0..self.rows) |r| {
            const k = self.keys(r);
            most = @max(most, k[0][1] + k[1][1]);
        }
        const q = try a.alloc(f64, D);
        const slack = try a.alloc(f64, D);
        const p = try a.alloc(f64, most);
        const want = try a.alloc(f64, D);
        const tol = try a.alloc(f64, D);
        var planted: usize = 0;
        for (0..self.rows * H) |i| {
            self.head(i, q, slack, p, want, tol);
            for (want, tol, 0..) |w, tl, e| {
                const x = c.read(.bf16, got, i * D + e);
                if (c.classOf(w) != .finite) planted += 1;
                if (c.classOf(x) != c.classOf(w)) return try std.fmt.bufPrint(&self.msg, "head {d} element {d}: {t} where float64 gives {t}", .{ i, e, c.classOf(x), c.classOf(w) });
                if (at != .nonfinite and std.math.isFinite(w) and !(@abs(x - w) <= tl)) return try std.fmt.bufPrint(&self.msg, "head {d} element {d} is {e:.6} where float64 gives {e:.6}: {d:.2} of the bound", .{ i, e, x, w, @abs(x - w) / tl });
            }
        }
        if (at == .nonfinite and planted == 0) return "the planted values make no reference output non-finite: no proof";
        return null;
    }

    /// The run wrapper's scales and codes against the amax and pack rules, then its output over those codes.
    fn runCheck(self: *Case, at: g.Gate) !?[]const u8 {
        const a = self.arena.allocator();
        const got = try a.dupe(u8, try self.rig.outputBytes());
        @memcpy(std.mem.sliceAsBytes(&self.s), (try self.rig.bytes(self.dev[5], 64))[0..64]);
        const want = self.scales();
        if (!std.mem.eql(u32, &want, &self.s)) return "Fp8Attention.run's head scales are not tf_nd8_amax's";
        self.kv = try a.dupe(u8, try self.rig.bytes(self.kvs, 16 * self.rows * D));
        if (self.packCheck(self.kv)) |problem| return problem;
        return self.attnCheck(got, at);
    }

    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        switch (self.which) {
            .amax => {
                const want = self.scales();
                return common.same(got, std.mem.sliceAsBytes(&want), .f32, &self.msg);
            },
            .pack => return self.packCheck(got),
            .run => return self.runCheck(at),
            else => return self.attnCheck(got, at),
        }
    }

    /// Gate 4: every p alike, so each output is its keys' mean value: summed in float64 or `acc`.
    fn means(self: *Case, acc: ?c.Accum, order: g.Order, out: []f64, mag: ?[]f64) !void {
        const a = self.arena.allocator();
        var most: usize = 1;
        for (0..self.rows) |r| {
            const k = self.keys(r);
            most = @max(most, k[0][1] + k[1][1]);
        }
        const t = try a.alloc(f64, most);
        const ones = try a.alloc(f64, most);
        @memset(ones, 1);
        for (0..self.rows * H) |i| {
            const row = i / H;
            const kh = (i % H) / (H / KV);
            const spans = self.keys(row);
            const n = spans[0][1] + spans[1][1];
            const l = if (acc) |ac| rows_.sumIn(ac, order, ones[0..n]) else @as(f64, @floatFromInt(n));
            for (0..D) |e| {
                var k: usize = 0;
                var abs: f64 = 0;
                for (spans) |span| for (0..span[1]) |j| {
                    t[k] = self.kvValue(8 + kh, span[0] + j, e);
                    abs += @abs(t[k]);
                    k += 1;
                };
                var s: f64 = 0;
                if (acc) |ac| {
                    s = rows_.sumIn(ac, order, t[0..n]);
                } else {
                    for (t[0..n]) |x| s += x;
                }
                out[i * D + e] = s / l;
                if (mag) |m| m[i * D + e] = abs / l;
            }
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (!self.attends()) return error.CheckedByItsOwnSteps;
        return self.means(null, .sequential, want, mag);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (!self.attends()) return error.NoSums;
        return self.means(acc, order, out, null);
    }
};
