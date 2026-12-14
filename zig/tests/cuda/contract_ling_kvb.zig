//! tf_ling_kvb (TF_LING_MLA_FAST=1) against float64, and beside the TFQ6 decode-lane path it replaces in serving.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = cuda.tfq3_format.tfq6;

const lw = 512; // the latent dims kv_b reads
const kw = 576; // a cache row: the latent, then the 64 roped columns the kernel must not read
const per = 256; // a head's outputs: 128 key dims, then 128 value dims
const rate = 10; // kv_b's TFQ6 rate_x2 on random inputs

fn bf(h: u16) f64 {
    return c.fromBf16(h);
}

/// mma's fp32 chain over the 512 latent dims.
fn depth(s: c.Shape) usize {
    return s.k + 1;
}

/// Keys of a prompt block (at most 512) by heads.
const shapes = [_]c.Shape{ .{ .rows = 512, .n = 8 * per, .k = lw }, .{ .rows = 300, .n = 4 * per, .k = lw }, .{ .rows = 130, .n = 2 * per, .k = lw }, .{ .rows = 7, .n = per, .k = lw } };

fn spec(control: bool) c.Spec {
    const name = if (control) "control: tf_ling_kvb with keys and values swapped" else "cuda ling ling_glue tf_ling_kvb (prompt keys and values on tensor cores, TF_LING_MLA_FAST=1)";
    return .{ .name = name, .accum = .f32, .depth = depth, .out = .bf16, .served = &shapes };
}

/// tf_ling_kvb as block_mla_prompt.keys calls it; on random inputs also the served path over the same rows.
pub const Kvb = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    k6: *const cuda.tfq6.Kernels,
    control: bool,
    shape: c.Shape = undefined,
    heads: usize = 0,
    lat: []f64 = &.{}, // [rows][576]
    w: []f64 = &.{}, // kv_b's bf16 copies [heads][256][512]: a head's key rows, then its value rows
    in: [3]u64 = @splat(0), // latent rows, wk, wv
    tw: ?cuda.tfq6.DenseWeight = null, // random inputs: the TFQ6 kv_b the copies come from
    out: u64 = 0,
    base: u64 = 0, // the served path's outputs

    pub fn deinit(self: *Kvb) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Kvb) void {
        const a = self.rig.gpu.gpa;
        a.free(self.lat);
        a.free(self.w);
        self.lat = &.{};
        self.w = &.{};
    }

    pub fn kernel(self: *Kvb) g.Kernel {
        return .{ .spec = spec(self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    const vt = blk: {
        var v = g.hooks(Kvb);
        v.check = compare;
        break :blk v;
    };

    /// Random rows and weights in [-1, 1); stress: integer terms in pairs that cancel, so only fp32 sums are exact.
    pub fn prepare(self: *Kvb, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k != lw or shape.n == 0 or shape.n % per != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.heads = shape.n / per;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const lat = try a.alloc(u16, shape.rows * kw);
        defer a.free(lat);
        const w = try a.alloc(u16, shape.n * lw);
        defer a.free(w);
        for (lat) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        self.tw = null;
        if (fill == .random) self.tw = try self.tfq(rng, w) else for (w) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (fill == .stress) {
            var order: [lw]usize = undefined;
            for (&order, 0..) |*o, i| o.* = i;
            rng.shuffle(usize, &order);
            const p = order[0 .. lw / 2];
            const q = order[lw / 2 ..];
            for (0..shape.rows) |r| for (p, q) |i, j| {
                lat[r * kw + i] = c.toBf16(@floatFromInt(1 + rng.uintLessThan(u32, 7)));
                lat[r * kw + j] = lat[r * kw + i];
            };
            for (0..shape.n) |o| for (p, q) |i, j| {
                const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 127));
                w[o * lw + i] = c.toBf16(if (rng.boolean()) v else -v);
                w[o * lw + j] = w[o * lw + i] ^ 0x8000;
            };
        }
        if (fill == .nonfinite) {
            lat[3 * kw + 5] = c.toBf16(std.math.nan(f32)); // key 3: every output NaN
            lat[4 * kw + 530] = c.toBf16(std.math.nan(f32)); // key 4, a roped column kv_b never reads
            w[9 * lw + 7] = c.toBf16(std.math.inf(f32)); // head 0, key dim 9: infinite for every key
            if (self.heads > 1) w[(per + 130) * lw + 100] = c.toBf16(-std.math.inf(f32)); // head 1, value dim 2
        }
        self.lat = try a.alloc(f64, lat.len);
        for (self.lat, lat) |*x, v| x.* = bf(v);
        self.w = try a.alloc(f64, w.len);
        for (self.w, w) |*x, v| x.* = bf(v);
        const wk = try a.alloc(u16, w.len);
        defer a.free(wk);
        const mid = w.len / 2;
        for (0..self.heads) |h| {
            @memcpy(wk[h * 128 * lw ..][0 .. 128 * lw], w[h * per * lw ..][0 .. 128 * lw]);
            @memcpy(wk[mid + h * 128 * lw ..][0 .. 128 * lw], w[(h * per + 128) * lw ..][0 .. 128 * lw]);
        }
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(lat));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(wk[0..mid]));
        self.in[2] = try self.rig.input(std.mem.sliceAsBytes(wk[mid..]));
        self.out = try self.rig.output(self.count() * 2);
        self.base = try self.rig.scratch(self.count() * 2);
        return true;
    }

    /// A random TFQ6 kv_b, and in `w` its bf16 copies, made as graph.absorbOf makes them: the lane on identity rows.
    fn tfq(self: *Kvb, rng: std.Random, w: []u16) !cuda.tfq6.DenseWeight {
        const a = self.rig.gpu.gpa;
        const n: u32 = @intCast(self.shape.n);
        const words = try a.alloc(u32, @intCast(try fmt.tensorU32Words(n, lw, rate)));
        defer a.free(words);
        const ns: usize = @intCast(fmt.matScales(n, lw));
        const h = try a.alloc(u16, ns + lw + n + lw * lw); // scales, su, sv, then the identity
        defer a.free(h);
        for (words) |*v| v.* = rng.int(u32);
        for (h[0..ns]) |*v| v.* = half(0.04 + rng.float(f32) * 0.16);
        for (h[ns..][0..lw]) |*v| v.* = half(if (rng.boolean()) @as(f32, 1) else -1);
        for (h[ns + lw ..][0..n]) |*v| v.* = half(0.5 + rng.float(f32));
        const eye = h[ns + lw + n ..];
        @memset(eye, 0);
        for (0..lw) |i| eye[i * lw + i] = 0x3f80; // bf16 1.0
        var in: [4]u64 = undefined;
        for (&in, [_][]const u16{ h[0..ns], h[ns..][0..lw], h[ns + lw ..][0..n], eye }) |*d, x| d.* = try self.rig.input(std.mem.sliceAsBytes(x));
        const tw: cuda.tfq6.DenseWeight = .{ .words = try self.rig.input(std.mem.sliceAsBytes(words)), .scales = in[0], .su = in[1], .sv = in[2], .n = n, .k = lw, .orig_n = n, .orig_k = lw, .rate_x2 = rate };
        const t = try self.rig.scratch(lw * n * 2);
        try self.k6.matvecDecodeA16(self.rig.s, tw, in[3], lw, t, n, lw, 1, false, false);
        try self.rig.s.synchronize();
        const tb = try self.rig.bytes(t, lw * n * 2);
        for (0..n) |o| for (0..lw) |d| {
            w[o * lw + d] = std.mem.readInt(u16, tb[(d * n + o) * 2 ..][0..2], .little);
        };
        return tw;
    }

    fn half(v: f32) u16 {
        return @bitCast(@as(f16, @floatCast(v)));
    }

    pub fn run(self: *Kvb) !void {
        const kv = if (self.control) [2]u64{ self.in[2], self.in[1] } else [2]u64{ self.in[1], self.in[2] };
        var x: cuda.Args = .{};
        inline for (.{ self.in[0], kv[0], kv[1], self.out }) |v| x.add(v);
        inline for (.{ self.shape.rows, kw, self.heads }) |v| x.add(@as(c_int, @intCast(v)));
        const grid: cuda.launch.Dim3 = .{ .x = @intCast((self.shape.rows + 127) / 128), .y = @intCast(2 * self.heads) };
        try cuda.launch.launch(self.f, .{ .grid = grid, .block = .{ .x = 256 } }, self.rig.s, &x);
        try self.rig.s.synchronize();
    }

    /// The served path's bytes: the TFQ6 kv_b on the decode lane over the same latent rows, as graph.Ops.lane runs it.
    fn laneBytes(self: *Kvb) ![]u8 {
        try self.k6.matvecDecodeA16(self.rig.s, self.tw.?, self.in[0], kw, self.base, self.shape.n, self.shape.rows, 1, false, false);
        try self.rig.s.synchronize();
        return self.rig.gpu.gpa.dupe(u8, try self.rig.bytes(self.base, self.count() * 2));
    }

    pub fn count(self: *Kvb) usize {
        return self.shape.rows * self.shape.n;
    }

    /// Output i's 512 products into `t`; returns their magnitude.
    fn terms(self: *const Kvb, i: usize, t: *[lw]f64) f64 {
        const r = i / self.shape.n;
        const o = i % self.shape.n;
        var m: f64 = 0;
        for (t, 0..) |*x, d| {
            x.* = self.lat[r * kw + d] * self.w[o * lw + d];
            m += @abs(x.*);
        }
        return m;
    }

    pub fn reference(self: *Kvb, want: []f64, mag: []f64) !void {
        var t: [lw]f64 = undefined;
        for (want, mag, 0..) |*w, *m, i| {
            m.* = self.terms(i, &t);
            w.* = contract.rows.sumIn(.none, .sequential, &t);
        }
    }

    pub fn simulate(self: *Kvb, acc: c.Accum, order: g.Order, out: []f64) !void {
        var t: [lw]f64 = undefined;
        for (out, 0..) |*o, i| {
            _ = self.terms(i, &t);
            o.* = bf(c.toBf16(@floatCast(contract.rows.sumIn(acc, order, &t))));
        }
    }

    /// The kernel within its float64 bar; the served path within two bars plus each copied weight's bf16 rounding.
    fn compare(ctx: *anyopaque, at: g.Gate) anyerror!?[]const u8 {
        const self: *Kvb = @ptrCast(@alignCast(ctx));
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const lane = if (self.tw != null) try self.laneBytes() else null;
        defer if (lane) |l| a.free(l);
        const n = self.count();
        const buf = try a.alloc(f64, 2 * n);
        defer a.free(buf);
        try self.reference(buf[0..n], buf[n..]);
        if (at == .nonfinite) {
            for (buf[0..n], 0..) |w, i| if (c.classOf(c.read(.bf16, got, i)) != c.classOf(w)) return "an output's class differs from float64's";
            return null;
        }
        var worst: [2]f64 = @splat(0);
        var same: usize = 0;
        for (buf[0..n], buf[n..], 0..) |w, m, i| {
            const bar = c.bound(spec(self.control), self.shape, w, m);
            const x = c.read(.bf16, got, i);
            worst[0] = @max(worst[0], @abs(x - w) / bar);
            const y = c.read(.bf16, lane orelse continue, i);
            if (x == y) same += 1;
            worst[1] = @max(worst[1], @abs(x - y) / (2 * bar + m * 0x1p-8));
        }
        if (lane != null and !g.quiet) std.debug.print("INFO kvb {d} keys x {d} heads{s}: {d} of {d} outputs equal the served path's bits; worst |kvb - served| {d:.3} of its bound, kvb {d:.3} of the bar\n", .{ self.shape.rows, self.heads, if (self.control) " (control)" else "", same, n, worst[1], worst[0] });
        if (!(worst[0] <= 1)) return "an output leaves the float64 bar";
        if (!(worst[1] <= 1)) return "an output differs from the served path's by more than the bf16 copies explain";
        return null;
    }
};

/// tf_ling_kvb on the ling_glue image (`lg`), its TFQ6 kv_b on `k6`; `control` swaps its keys and values.
pub fn init(gpu: check.Gpu, s: cuda.Stream, lg: cuda.Module, k6: *const cuda.tfq6.Kernels, control: bool) !Kvb {
    const f = try lg.function("tf_ling_kvb");
    try f.allowDynamicShared(1024); // sm_120 adds a 1 KiB reserve to the 48 KiB of static tiles
    return .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .k6 = k6, .control = control };
}
