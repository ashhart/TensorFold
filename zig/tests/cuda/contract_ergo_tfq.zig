//! Ergo's two routed projections at all stored rates, with synthetic repeated tiles and independent scalar oracles.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const sums = core.contract.rows;
const fmt = cuda.tfq3_format.tfq5;
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_ergo_tfq_ref.zig");
const top = 8;
const experts = 256;
const eps: f32 = 1e-12;

fn depth(s: c.Shape) usize {
    return 51 + s.k / 128;
}
pub fn spec(down: bool, control: bool) c.Spec {
    return .{
        .name = if (down) (if (control) "control ergo routed down wrong input dtype" else "ergo routed down norm sum") else (if (control) "control ergo routed up wrong input dtype" else "ergo routed up"),
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .nan = .{ .stated = "routed up maps NaN projection values to zero before squaring; routed down propagates nonfinite arithmetic" },
        .tiles = .{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 128, .step = 128, .min = 128 } },
        .served = if (down) @import("contract_ergo_shapes.zig").widths(8192, 4096) else @import("contract_ergo_shapes.zig").widths(4096, 8192),
        .sums = .{ .f16 = 100, .bf16 = 0, .exact = false, .why = "these BF16 activation and normalization fixtures mask a 100x BF16-sum witness; the larger stress inputs overflow FP16 sums" },
    };
}

pub const Projection = struct {
    rig: Rig,
    k: *const cuda.tfq5.Kernels,
    arena: std.heap.ArenaAllocator,
    down: bool,
    control: bool = false,
    rate: u32,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    layer: cuda.tfq5.MoeLayer = undefined,
    matrix: *ref.Matrix = undefined,
    input_f32: bool = false,
    x: []f32 = &.{},
    picks: []i32 = &.{},
    weights: []f32 = &.{},
    norm: []f32 = &.{},
    dx: u64 = 0,
    dp: u64 = 0,
    dw: u64 = 0,
    dn: u64 = 0,
    out: u64 = 0,
    serial: u64 = 0,

    pub fn deinit(self: *Projection) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn kernel(self: *Projection) g.Kernel {
        return .{ .spec = spec(self.down, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }
    const vt = g.hooks(Projection);
    pub fn count(self: *Projection) usize {
        return self.shape.rows * self.shape.n * (if (self.down) @as(usize, 1) else top);
    }
    pub fn prepare(self: *Projection, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k == 0 or s.n % 128 != 0 or s.k % 128 != 0 or (self.down and s.n > 8192)) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = s;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const nslots: usize = if (self.down) top else 1;
        self.x = try a.alloc(f32, s.rows * nslots * s.k);
        for (0..s.rows) |r| {
            var tile: [128]f32 = undefined;
            for (&tile) |*v| v.* = if (fill == .stress) @as(f32, @floatFromInt(rng.intRangeAtMost(i8, -4, 4))) * 131072 else c.fromBf16(c.toBf16(rng.floatNorm(f32)));
            if (fill == .nonfinite and r < 3) tile[0] = ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) })[r];
            for (0..nslots) |slot| for (0..s.k / 128) |bc| @memcpy(self.x[(r * nslots + slot) * s.k + bc * 128 ..][0..128], &tile);
        }
        self.picks = try a.alloc(i32, s.rows * top);
        self.weights = try a.alloc(f32, s.rows * top);
        for (self.picks, self.weights, 0..) |*p, *w, i| {
            p.* = @intCast((i * 17) % experts);
            w.* = @as(f32, @floatFromInt(1 + i % top)) / 32;
        }
        const block_words = 256 * self.rate;
        const words = try a.alloc(u32, (s.n / 128) * (s.k / 128) * block_words);
        for (words[0..block_words]) |*w| w.* = rng.int(u32);
        for (1..words.len / block_words) |i| @memcpy(words[i * block_words ..][0..block_words], words[0..block_words]);
        const tables = fmt.buildCanonicalPwV5();
        self.matrix = try a.create(ref.Matrix);
        self.matrix.* = try ref.Matrix.init(words[0..block_words], self.rate, &tables.lut_fp16, 0.0625);
        self.matrix.diagonal = true;
        const scales = try a.alloc(u16, (s.n / 128) * (s.k / 128));
        @memset(scales, @bitCast(@as(f16, 0.0625)));
        const metas = try a.alloc(fmt.mixed.ExpertMeta, experts);
        for (metas) |*m| {
            m.* = std.mem.zeroes(fmt.mixed.ExpertMeta);
            m.flags = 60;
            m.up_rate_x2 = self.rate;
            m.down_rate_x2 = self.rate;
        }
        const signs = try a.alloc(u16, @max(s.n, s.k));
        for (signs, 0..) |*v, i| v.* = @bitCast(@as(f16, if (i % 2 == 0) 1 else -1));
        self.layer = .{ .words = try self.rig.input(std.mem.sliceAsBytes(words)), .scales = try self.rig.input(std.mem.sliceAsBytes(scales)), .su_sv = try self.rig.input(std.mem.sliceAsBytes(signs)), .metas = try self.rig.input(std.mem.sliceAsBytes(metas)), .lut_fp16 = try self.rig.input(std.mem.sliceAsBytes(&tables.lut_fp16)), .dims = @intCast(if (self.down) s.n else s.k), .inter = @intCast(if (self.down) s.k else s.n), .experts = experts, .has_gate = false };
        self.norm = try a.alloc(f32, experts * self.layer.dims);
        for (self.norm, 0..) |*n, i| n.* = 0.5 + @as(f32, @floatFromInt((i / self.layer.dims) % 5)) / 8;
        const xh = try a.alloc(u16, self.x.len);
        for (xh, self.x) |*h, x| h.* = c.toBf16(x);
        self.dx = try self.rig.input(if (self.input_f32) std.mem.sliceAsBytes(self.x) else std.mem.sliceAsBytes(xh));
        self.dp = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        self.dw = try self.rig.input(std.mem.sliceAsBytes(self.weights));
        self.dn = try self.rig.input(std.mem.sliceAsBytes(self.norm));
        self.out = try self.rig.output(self.count() * 2);
        self.serial = try self.rig.scratch(self.count() * 2);
        return true;
    }
    fn launch(self: *Projection, row: usize, nrows: usize, out: u64, bad: bool) !void {
        const slots: usize = if (self.down) top else 1;
        if (self.down) {
            try self.k.moeErgoDownRmsNormSum(self.rig.s, self.layer, self.dx + row * slots * self.shape.k * (if (self.input_f32) @as(usize, 4) else 2), self.dn, self.dp + row * top * 4, top, self.dw + row * top * 4, top, out, @intCast(self.shape.n), nrows, top, eps, self.input_f32 != bad, false, false);
        } else {
            try self.k.moeErgoUpRelu2(self.rig.s, self.layer, self.dx + row * self.shape.k * (if (self.input_f32) @as(usize, 4) else 2), self.shape.k, self.dp + row * top * 4, top, out, nrows, top, self.input_f32 != bad, false);
        }
    }
    pub fn run(self: *Projection) !void {
        try self.launch(0, self.shape.rows, self.out, self.control);
        var parallel = try cuda.Stream.init(self.rig.gpu.d, false);
        defer parallel.deinit();
        const original = self.rig.s;
        self.rig.s = parallel;
        defer self.rig.s = original;
        const slots: usize = if (self.down) 1 else top;
        for (0..self.shape.rows) |r| try self.launch(r, 1, self.serial + r * slots * self.shape.n * 2, false);
        try self.rig.s.synchronize();
        try original.synchronize();
    }
    fn oracle(self: *Projection, acc: c.Accum, order: g.Order, out: []f64, error_bound: ?[]f64) !void {
        const a = self.arena.allocator();
        const terms = try a.alloc(f64, self.shape.n);
        defer a.free(terms);
        for (0..self.shape.rows) |r| {
            const in_slots: usize = if (self.down) top else 1;
            var projected: [128]f64 = undefined;
            var pe: [128]f64 = undefined;
            self.matrix.project(self.x[r * in_slots * self.shape.k ..][0..128], self.shape.k, acc, order, &projected, &pe);
            if (!self.down) {
                for (0..top) |slot| for (0..self.shape.n) |j| {
                    const v = if (projected[j % 128] > 0) projected[j % 128] else 0;
                    const err = pe[j % 128];
                    const work = 2 * v * err + err * err + c.unit(.f32) * v * v;
                    const at = (r * top + slot) * self.shape.n + j;
                    out[at] = v * v;
                    if (error_bound) |e| e[at] = work + c.unit(.bf16) * (v * v + work) + 0x1p-133;
                };
            } else {
                var exact_sq: f64 = 0;
                var perturb_sq: f64 = 0;
                for (terms, 0..) |*t, j| {
                    t.* = projected[j % 128] * projected[j % 128];
                    exact_sq += t.*;
                    perturb_sq += pe[j % 128] * pe[j % 128];
                }
                const inv = 1 / @sqrt(sums.sumIn(acc, order, terms) / @as(f64, @floatFromInt(self.shape.n)) + eps);
                const eta = @sqrt(perturb_sq / @max(exact_sq, @as(f64, eps)));
                if (std.math.isFinite(eta) and eta >= 0.25) return error.UnboundedNormPerturbation;
                for (0..self.shape.n) |j| {
                    var add: [top]f64 = undefined;
                    var err: f64 = 0;
                    for (&add, 0..) |*v, slot| {
                        const id: usize = @intCast(self.picks[r * top + slot]);
                        const nw = self.norm[id * self.shape.n + j];
                        const normalized = projected[j % 128] * inv * nw;
                        const norm_err = @abs(inv * nw) * (pe[j % 128] + @abs(projected[j % 128]) * eta / (1 - eta)) + c.gamma(@floatFromInt((self.shape.n + 255) / 256 + 12), c.unit(.f32)) * @abs(normalized);
                        v.* = normalized * self.weights[r * top + slot];
                        err += @abs(self.weights[r * top + slot]) * (norm_err + c.unit(.bf16) * (@abs(normalized) + norm_err));
                    }
                    const at = r * self.shape.n + j;
                    out[at] = sums.sumIn(acc, order, &add);
                    err += c.gamma(top, c.unit(.f32)) * @abs(out[at]);
                    if (error_bound) |e| e[at] = err + c.unit(.bf16) * (@abs(out[at]) + err) + 0x1p-133;
                }
            }
        }
    }
    pub fn reference(self: *Projection, want: []f64, mag: []f64) !void {
        try self.oracle(.none, .sequential, want, mag);
    }
    pub fn simulate(self: *Projection, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.oracle(acc, order, out, null);
    }
    pub fn bounds(_: *Projection, _: []const f64, mag: []const f64, allow: []f64) !void {
        @memcpy(allow, mag);
    }
    pub fn check(self: *Projection, gate: g.Gate) !?[]const u8 {
        const tmp = try self.arena.allocator().alloc(f64, 2 * self.count());
        const want = tmp[0..self.count()];
        const allow = tmp[self.count()..];
        try self.reference(want, allow);
        const out = try self.rig.outputBytes();
        for (want, allow, 0..) |w, limit, i| {
            const got = c.read(.bf16, out, i);
            if (gate == .nonfinite) {
                if (c.classOf(got) != c.classOf(w)) return "routed projection nonfinite class differs from float64";
            } else if (!(got == w or @abs(got - w) <= limit)) return "routed projection exceeds its propagated Hadamard and normalization bound";
        }
        if (!std.mem.eql(u8, out, try self.rig.bytes(self.serial, out.len))) return "prompt routed projection differs from decode rows";
        if (!try self.rig.intact()) return "routed projection changed a guard";
        return null;
    }
};
