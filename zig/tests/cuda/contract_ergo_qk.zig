//! Ergo QK normalization and interleaved rotary at intended head geometry, with an independent float64 oracle.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const sums = core.contract.rows;
const Rig = @import("contract_rig.zig").Rig;
const kv_heads = 8;
const eps: f64 = @as(f32, 1e-12);
const theta: f64 = 1e6;

/// cos and sin at the reference's points (docs/models/ergo.md rotary rows 1, 2); `i` is the pair's even element.
fn rotary(pos: i32, i: usize, dim: usize) [2]f64 {
    const expo: f32 = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(dim));
    const inv_freq: f32 = 1.0 / @as(f32, @floatCast(std.math.pow(f64, theta, expo)));
    const angle = @as(f64, @floatFromInt(pos)) * @as(f64, inv_freq);
    return .{ @as(f32, @floatCast(@cos(angle))), @as(f32, @floatCast(@sin(angle))) };
}

fn depth(s: c.Shape) usize {
    return 2 * ((s.k + 31) / 32) + 5;
}

pub fn spec(rope: bool, control: bool) c.Spec {
    return .{
        .name = if (rope) (if (control) "control ergo qk rope wrong position" else "ergo qk interleaved rope") else (if (control) "control ergo qk global wrong weight dtype" else "ergo qk global"),
        .accum = .f32,
        .depth = depth,
        .ops = 10,
        .mids = if (rope) 1 else 0,
        .out = .bf16,
        .tiles = .{ .{ .size = 16 }, .{ .size = 64 }, .{ .size = 128, .step = if (rope) 2 else 1 } },
        .served = @import("contract_ergo_shapes.zig").widths(64, 128),
        .sums = .{ .bf16 = 0, .why = "normalization and BF16 stores mask a 100x BF16-sum witness; FP16 square sums overflow" },
    };
}

pub const Qk = struct {
    rig: Rig,
    k: *const cuda.ergo.ErgoKernels,
    arena: std.heap.ArenaAllocator,
    rope: bool,
    control: bool = false,
    bf16w: bool = false,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x: []u16 = &.{},
    w: []f64 = &.{},
    pos: []i32 = &.{},
    dq: u64 = 0,
    dk: u64 = 0,
    qw: u64 = 0,
    kw: u64 = 0,
    dp: u64 = 0,
    wrong_pos: u64 = 0,
    serial_q: u64 = 0,
    serial_k: u64 = 0,

    pub fn deinit(self: *Qk) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn kernel(self: *Qk) g.Kernel {
        return .{ .spec = spec(self.rope, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }
    const vt = g.hooks(Qk);

    fn nq(self: *const Qk) usize {
        return self.shape.rows * self.shape.n * self.shape.k;
    }

    pub fn count(self: *Qk) usize {
        return self.shape.rows * (self.shape.n + kv_heads) * self.shape.k;
    }

    pub fn prepare(self: *Qk, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or (self.rope and s.k % 2 != 0)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        const a = self.arena.allocator();
        self.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.x = try a.alloc(u16, self.count());
        for (self.x) |*x| x.* = c.toBf16(if (fill == .stress) (if (rng.boolean()) @as(f32, 32) else -64) else rng.floatNorm(f32));
        if (fill == .nonfinite) {
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| {
                const at = i * s.n * s.k;
                if (at < self.nq()) self.x[at] = c.toBf16(v);
            }
        }
        const wf = try a.alloc(f32, 2 * s.k);
        const wh = try a.alloc(u16, wf.len);
        self.w = try a.alloc(f64, wf.len);
        for (wf, wh, self.w) |*f, *h, *w| {
            f.* = if (fill == .stress) 1 else 0.5 + rng.float(f32);
            h.* = c.toBf16(f.*);
            w.* = if (self.bf16w) c.fromBf16(h.*) else f.*;
        }
        self.qw = try self.rig.input(if (self.bf16w) std.mem.sliceAsBytes(wh[0..s.k]) else std.mem.sliceAsBytes(wf[0..s.k]));
        self.kw = try self.rig.input(if (self.bf16w) std.mem.sliceAsBytes(wh[s.k..]) else std.mem.sliceAsBytes(wf[s.k..]));
        self.pos = try a.alloc(i32, s.rows);
        const wrong = try a.alloc(i32, s.rows);
        for (self.pos, wrong, 0..) |*p, *w, r| {
            p.* = if (fill == .stress) 0 else @intCast(if (r % 7 == 6) 1048575 - r else (r * 7919) % 1048576);
            w.* = p.* + 1;
        }
        self.dp = try self.rig.input(std.mem.sliceAsBytes(self.pos));
        self.wrong_pos = try self.rig.input(std.mem.sliceAsBytes(wrong));
        self.dq = try self.rig.output(self.nq() * 2);
        self.dk = try self.rig.output((self.count() - self.nq()) * 2);
        self.serial_q = try self.rig.scratch(self.nq() * 2);
        self.serial_k = try self.rig.scratch((self.count() - self.nq()) * 2);
        return true;
    }

    fn upload(self: *Qk, ptr: u64, x: []const u16) !void {
        const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = ptr, .len = x.len * 2 };
        try b.upload(0, std.mem.sliceAsBytes(x));
    }

    fn launch(self: *Qk, q: u64, k: u64, p: u64, rows: u32, bad: bool) !void {
        const s = self.shape;
        if (self.rope) {
            try self.k.qkNormInterleavedRope(self.rig.s, q, k, self.qw, self.kw, p, rows, @intCast(s.n), kv_heads, @intCast(s.k), @intCast(s.n * s.k), @intCast(kv_heads * s.k), eps, theta, self.bf16w, self.bf16w);
        } else {
            try self.k.qkNormNope(self.rig.s, q, k, self.qw, self.kw, rows, @intCast(s.n), kv_heads, @intCast(s.k), @intCast(s.n * s.k), @intCast(kv_heads * s.k), eps, 0, self.bf16w or bad, self.bf16w or bad);
        }
    }

    pub fn run(self: *Qk) !void {
        try self.rig.s.synchronize();
        try self.upload(self.dq, self.x[0..self.nq()]);
        try self.upload(self.dk, self.x[self.nq()..]);
        try self.upload(self.serial_q, self.x[0..self.nq()]);
        try self.upload(self.serial_k, self.x[self.nq()..]);
        try self.launch(self.dq, self.dk, if (self.control) self.wrong_pos else self.dp, @intCast(self.shape.rows), self.control);
        var parallel = try cuda.Stream.init(self.rig.gpu.d, false);
        defer parallel.deinit();
        const original = self.rig.s;
        self.rig.s = parallel;
        defer self.rig.s = original;
        for (0..self.shape.rows) |r| {
            try self.launch(self.serial_q + r * self.shape.n * self.shape.k * 2, self.serial_k + r * kv_heads * self.shape.k * 2, self.dp + r * 4, 1, false);
        }
        try self.rig.s.synchronize();
        try original.synchronize();
    }

    fn oracle(self: *Qk, acc: c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const dim = self.shape.k;
        const terms = try self.arena.allocator().alloc(f64, dim);
        defer self.arena.allocator().free(terms);
        const sections = [_]struct { at: usize, heads: usize, wi: usize }{
            .{ .at = 0, .heads = self.shape.n, .wi = 0 },
            .{ .at = self.nq(), .heads = kv_heads, .wi = dim },
        };
        for (sections) |part| for (0..self.shape.rows) |r| for (0..part.heads) |h| {
            const base = part.at + (r * part.heads + h) * dim;
            for (terms, self.x[base..][0..dim]) |*t, x| {
                const v: f64 = c.fromBf16(x);
                t.* = v * v;
            }
            const inv = 1 / @sqrt(sums.sumIn(acc, order, terms) / @as(f64, @floatFromInt(dim)) + eps);
            for (0..dim) |i| {
                const value = @as(f64, c.fromBf16(self.x[base + i])) * inv * self.w[part.wi + i];
                want[base + i] = value;
                if (mag) |m| m[base + i] = @abs(value);
            }
            if (self.rope) {
                for (0..dim / 2) |pair| {
                    const i = 2 * pair;
                    const co, const si = rotary(self.pos[r], i, dim);
                    const x0 = want[base + i];
                    const x1 = want[base + i + 1];
                    want[base + i] = x0 * co - x1 * si;
                    want[base + i + 1] = x0 * si + x1 * co;
                    if (mag) |m| {
                        m[base + i] = @abs(x0 * co) + @abs(x1 * si);
                        m[base + i + 1] = @abs(x0 * si) + @abs(x1 * co);
                    }
                }
            }
        };
    }

    pub fn reference(self: *Qk, want: []f64, mag: []f64) !void {
        try self.oracle(.none, .sequential, want, mag);
    }

    pub fn simulate(self: *Qk, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.oracle(acc, order, out, null);
    }

    pub fn bounds(self: *Qk, want: []const f64, mag: []const f64, allow: []f64) !void {
        // Square-sum error passes through an inverse root; a full gamma is conservative for positive eps.
        const norm = c.gamma(@floatFromInt(depth(self.shape) + 8), c.unit(.f32));
        const mid = if (self.rope) c.unit(.bf16) * (1 + norm) else 0;
        for (want, mag, allow) |w, m, *a| {
            const prior = (norm + mid + 6 * c.unit(.f32) + 0x1p-29) * m;
            a.* = prior + c.unit(.bf16) * (@abs(w) + prior) + 0x1p-133;
        }
    }

    pub fn check(self: *Qk, gate: g.Gate) !?[]const u8 {
        const a = self.arena.allocator();
        const tmp = try a.alloc(f64, 3 * self.count());
        defer a.free(tmp);
        const want = tmp[0..self.count()];
        const mag = tmp[self.count() .. 2 * self.count()];
        const allow = tmp[2 * self.count() ..];
        try self.reference(want, mag);
        try self.bounds(want, mag, allow);
        const out = try self.rig.outputBytes();
        for (want, allow, 0..) |w, limit, i| {
            const got = c.read(.bf16, out, i);
            if (gate == .nonfinite) {
                if (c.classOf(got) != c.classOf(w)) return "QK nonfinite class differs from float64";
            } else if (!(got == w or @abs(got - w) <= limit)) return "QK exceeds its derived normalization and rotary bound";
        }
        const qb = self.nq() * 2;
        if (!std.mem.eql(u8, out[0..qb], try self.rig.bytes(self.serial_q, qb))) return "prompt Q differs from serial decode rows";
        if (!std.mem.eql(u8, out[qb..], try self.rig.bytes(self.serial_k, out.len - qb))) return "prompt K differs from serial decode rows";
        if (!try self.rig.intact()) return "QK changed a guard";
        return null;
    }
};

test "Ergo QK reference: the kernel's own rotary steps meet the reference's bound at every position" {
    const dim = 128;
    var prng = std.Random.DefaultPrng.init(0x6037);
    const r = prng.random();
    for ([_]i32{ 0, 1, 7919, 65535, 1048569, 1048575 }) |pos| for (0..dim / 2) |pair| {
        const i = 2 * pair;
        // a bf16 normed pair, then ergo.cu's steps: fp32 frequency, fp64 phase, trig kept in fp32, rotate, bf16 store
        const x0 = c.fromBf16(c.toBf16(@floatCast(r.floatNorm(f64))));
        const x1 = c.fromBf16(c.toBf16(@floatCast(r.floatNorm(f64))));
        const expo: f32 = @as(f32, @floatFromInt(i)) / @as(f32, dim);
        const inv_freq: f32 = 1.0 / @as(f32, @floatCast(std.math.pow(f64, theta, expo)));
        const angle = @as(f64, @floatFromInt(pos)) * @as(f64, inv_freq);
        const kc: f32 = @floatCast(@cos(angle));
        const ks: f32 = @floatCast(@sin(angle));
        const got = [2]f64{ c.fromBf16(c.toBf16(x0 * kc - x1 * ks)), c.fromBf16(c.toBf16(x0 * ks + x1 * kc)) };
        const co, const si = rotary(pos, i, dim);
        const want = [2]f64{ x0 * co - x1 * si, x0 * si + x1 * co };
        const mag = [2]f64{ @abs(x0 * co) + @abs(x1 * si), @abs(x0 * si) + @abs(x1 * co) };
        for (got, want, mag) |v, w, m| { // the bound's rotate and store terms (`bounds`, without the norm's)
            const prior = (6 * c.unit(.f32) + 0x1p-29) * m;
            try std.testing.expect(@abs(v - w) <= prior + c.unit(.bf16) * (@abs(w) + prior) + 0x1p-133);
        }
    };
}
