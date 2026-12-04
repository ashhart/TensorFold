//! Per-expert RMS normalization and weighted sum, compared with float64 and serial-row dispatches.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;
const Rig = @import("contract_rig.zig").Rig;
const top = 8;
const experts = 256;
const eps: f32 = 1e-12;

fn depth(s: c.Shape) usize {
    return (s.n + 31) / 32 + 5 + top;
}
pub fn spec(out_f32: bool, control: bool) c.Spec {
    return .{
        .name = if (control) "control ergo expert norm wrong input dtype" else if (out_f32) "ergo expert norm sum F32 output" else "ergo expert norm sum",
        .accum = .f32,
        .depth = depth,
        .ops = 8,
        .mids = 1,
        .out = if (out_f32) .f32 else .bf16,
        .tiles = .{ .{ .size = 16 }, .{ .size = 256 }, .{} },
        .served = @import("contract_ergo_shapes.zig").widths(8192, 8),
        .sums = .{ .bf16 = 0, .why = "BF16 per-expert normalization masks a 100x BF16-accumulator witness; FP16 square sums overflow" },
    };
}

pub const Expert = struct {
    rig: Rig,
    k: *const cuda.ergo.ErgoKernels,
    arena: std.heap.ArenaAllocator,
    in_f32: bool = true,
    out_f32: bool = false,
    bf16w: bool = false,
    control: bool = false,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x: []f64 = &.{},
    norm: []f64 = &.{},
    picks: []i32 = &.{},
    weights: []f32 = &.{},
    dx: u64 = 0,
    dn: u64 = 0,
    dp: u64 = 0,
    dw: u64 = 0,
    out: u64 = 0,
    serial: u64 = 0,

    pub fn deinit(self: *Expert) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn kernel(self: *Expert) g.Kernel {
        return .{ .spec = spec(self.out_f32, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }
    const vt = g.hooks(Expert);
    pub fn count(self: *Expert) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn prepare(self: *Expert, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k != top) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = s;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.x = try a.alloc(f64, self.count() * top);
        const xf = try a.alloc(f32, self.x.len);
        const xh = try a.alloc(u16, self.x.len);
        for (self.x, xf, xh) |*x, *f, *h| {
            f.* = if (fill == .stress) (if (rng.boolean()) @as(f32, 32) else -64) else rng.floatNorm(f32);
            h.* = c.toBf16(f.*);
            x.* = if (self.in_f32) f.* else c.fromBf16(h.*);
        }
        if (fill == .nonfinite) {
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, r| {
                const at = r * top * s.n;
                if (at < self.x.len) {
                    self.x[at] = v;
                    xf[at] = v;
                    xh[at] = c.toBf16(v);
                }
            }
        }
        self.norm = try a.alloc(f64, experts * s.n);
        const nf = try a.alloc(f32, self.norm.len);
        const nh = try a.alloc(u16, self.norm.len);
        for (self.norm, nf, nh) |*n, *f, *h| {
            f.* = if (fill == .stress) 1 else 0.5 + rng.float(f32);
            h.* = c.toBf16(f.*);
            n.* = if (self.bf16w) c.fromBf16(h.*) else f.*;
        }
        self.picks = try a.alloc(i32, s.rows * top);
        self.weights = try a.alloc(f32, s.rows * top);
        for (self.picks, self.weights, 0..) |*p, *w, i| {
            p.* = if (i % top == 7 and i / top % 3 == 1) -1 else @intCast((i * 17) % experts);
            w.* = if (fill == .stress) 0.125 else rng.float(f32);
        }
        self.dx = try self.rig.input(if (self.in_f32) std.mem.sliceAsBytes(xf) else std.mem.sliceAsBytes(xh));
        self.dn = try self.rig.input(if (self.bf16w) std.mem.sliceAsBytes(nh) else std.mem.sliceAsBytes(nf));
        self.dp = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        self.dw = try self.rig.input(std.mem.sliceAsBytes(self.weights));
        const len = self.count() * (if (self.out_f32) @as(usize, 4) else 2);
        self.out = try self.rig.output(len);
        self.serial = try self.rig.scratch(len);
        return true;
    }

    fn launch(self: *Expert, row: usize, nrows: usize, out: u64, bad: bool) !void {
        const n = self.shape.n;
        try self.k.expertRmsNormWeightedSum(self.rig.s, self.dx + row * top * n * (if (self.in_f32) @as(usize, 4) else 2), self.dn, self.dp + row * top * 4, self.dw + row * top * 4, out, @intCast(nrows), @intCast(n), experts, top, top, top, top, @intCast(n), eps, self.in_f32 and !bad, self.out_f32, self.bf16w);
    }
    pub fn run(self: *Expert) !void {
        try self.launch(0, self.shape.rows, self.out, self.control);
        var parallel = try cuda.Stream.init(self.rig.gpu.d, false);
        defer parallel.deinit();
        const original = self.rig.s;
        self.rig.s = parallel;
        defer self.rig.s = original;
        const elem: usize = if (self.out_f32) 4 else 2;
        for (0..self.shape.rows) |r| try self.launch(r, 1, self.serial + r * self.shape.n * elem, false);
        try self.rig.s.synchronize();
        try original.synchronize();
    }

    fn oracle(self: *Expert, acc: c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const a = self.arena.allocator();
        const terms = try a.alloc(f64, self.shape.n);
        defer a.free(terms);
        for (0..self.shape.rows) |r| {
            var inv: [top]f64 = @splat(0);
            for (&inv, 0..) |*v, slot| {
                if (self.picks[r * top + slot] < 0) continue;
                const base = (r * top + slot) * self.shape.n;
                for (terms, self.x[base..][0..self.shape.n]) |*t, x| t.* = x * x;
                v.* = 1 / @sqrt(rows.sumIn(acc, order, terms) / @as(f64, @floatFromInt(self.shape.n)) + eps);
            }
            for (0..self.shape.n) |j| {
                var add: [top]f64 = @splat(0);
                var magnitude: f64 = 0;
                for (&add, inv, 0..) |*term, v, slot| {
                    const e = self.picks[r * top + slot];
                    if (e < 0) continue;
                    const y = self.x[(r * top + slot) * self.shape.n + j] * v * self.norm[@as(usize, @intCast(e)) * self.shape.n + j];
                    term.* = y * self.weights[r * top + slot];
                    magnitude += @abs(term.*);
                }
                want[r * self.shape.n + j] = rows.sumIn(acc, order, &add);
                if (mag) |m| m[r * self.shape.n + j] = magnitude;
            }
        }
    }
    pub fn reference(self: *Expert, want: []f64, mag: []f64) !void {
        try self.oracle(.none, .sequential, want, mag);
    }
    pub fn simulate(self: *Expert, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.oracle(acc, order, out, null);
    }
    pub fn bounds(self: *Expert, want: []const f64, mag: []const f64, allow: []f64) !void {
        const work = c.gamma(@floatFromInt(depth(self.shape) + 8), c.unit(.f32));
        const narrow = c.unit(.bf16) * (1 + work);
        const unit: f64 = if (self.out_f32) c.unit(.f32) else c.unit(.bf16);
        for (want, mag, allow) |w, m, *v| {
            const before = (work + narrow) * m;
            v.* = before + unit * (@abs(w) + before) + (if (self.out_f32) @as(f64, 0x1p-149) else 0x1p-133);
        }
    }
    pub fn check(self: *Expert, gate: g.Gate) !?[]const u8 {
        const a = self.arena.allocator();
        const buf = try a.alloc(f64, 3 * self.count());
        defer a.free(buf);
        const w = buf[0..self.count()];
        const m = buf[self.count() .. 2 * self.count()];
        const allow = buf[2 * self.count() ..];
        try self.reference(w, m);
        try self.bounds(w, m, allow);
        const out = try self.rig.outputBytes();
        for (w, allow, 0..) |want, limit, i| {
            const got = c.read(if (self.out_f32) .f32 else .bf16, out, i);
            if (gate == .nonfinite) {
                if (c.classOf(got) != c.classOf(want)) return "expert finalize nonfinite class differs from float64";
            } else if (!(got == want or @abs(got - want) <= limit)) return "expert finalize exceeds its derived sum and normalization bound";
        }
        if (!std.mem.eql(u8, out, try self.rig.bytes(self.serial, out.len))) return "prompt expert finalize differs from decode rows";
        if (!try self.rig.intact()) return "expert finalize changed a guard";
        return null;
    }
};
