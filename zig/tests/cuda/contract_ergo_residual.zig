//! Fused Ergo residual boundaries, including optional shared output and next-layer input.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const Rig = @import("contract_rig.zig").Rig;
const ref = @import("contract_ergo_residual_ref.zig");

fn depth(s: c.Shape) usize {
    return (s.n + 255) / 256 + 16;
}
pub fn spec(shared: bool, control: bool) c.Spec {
    return .{
        .name = if (control) "control ergo residual missing shared branch" else if (shared) "ergo residual norm shared" else "ergo residual norm",
        .accum = .f32,
        .depth = depth,
        .out = .f32,
        .tiles = .{ .{ .size = 16 }, .{ .size = 256 }, .{} },
        .served = comptime @import("contract_ergo_shapes.zig").widths(8192, 8192) ++ @as([]const c.Shape, &.{.{ .rows = 2, .n = 8193, .k = 8192 }}),
        .sums = .{ .f16 = 100, .bf16 = if (shared) 0 else 100, .exact = false, .why = "two intermediate BF16 nodes can mask narrow-sum error in shared boundaries; unshared FP16 square sums overflow" },
    };
}

pub const Residual = struct {
    rig: Rig,
    k: *const cuda.ergo.ErgoKernels,
    arena: std.heap.ArenaAllocator,
    shared: bool = false,
    control: bool = false,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    branch: []u16 = &.{},
    sh: []u16 = &.{},
    residual: []f32 = &.{},
    post: []f32 = &.{},
    scale: []f32 = &.{},
    next: []f32 = &.{},
    sw: []f32 = &.{},
    p: cuda.ergo.ErgoKernels.ResidualNormArgs = undefined,
    serial: u64 = 0,
    serial_next: u64 = 0,

    pub fn deinit(self: *Residual) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn kernel(self: *Residual) g.Kernel {
        return .{ .spec = spec(self.shared, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }
    const vt = g.hooks(Residual);
    pub fn count(self: *Residual) usize {
        return self.shape.rows * self.shape.n;
    }
    pub fn prepare(self: *Residual, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.k != 8192) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = s;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.branch = try a.alloc(u16, self.count());
        self.sh = try a.alloc(u16, self.count());
        self.residual = try a.alloc(f32, self.count());
        for (self.branch, self.sh, self.residual) |*b, *h, *r| {
            b.* = c.toBf16(if (fill == .stress) (if (rng.boolean()) @as(f32, 32) else -64) else rng.floatNorm(f32));
            h.* = c.toBf16(if (fill == .stress) (if (rng.boolean()) @as(f32, 32) else -64) else rng.floatNorm(f32));
            r.* = rng.floatNorm(f32) / 4;
        }
        if (fill == .nonfinite) {
            for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, r| if (r < s.rows) {
                self.branch[r * s.n] = c.toBf16(v);
            };
        }
        self.post = try a.alloc(f32, s.n);
        self.scale = try a.alloc(f32, s.n);
        self.next = try a.alloc(f32, s.n);
        self.sw = try a.alloc(f32, s.n);
        for (self.post, self.scale, self.next, self.sw, 0..) |*p, *sc, *nw, *sw, i| {
            p.* = if (fill == .stress) 1 else 0.5 + rng.float(f32);
            sc.* = @as(f32, @floatFromInt(i % 6)) - 1;
            nw.* = 0.5 + rng.float(f32);
            sw.* = 0.5 + rng.float(f32);
        }
        self.p = .{
            .branch_bf16 = try self.rig.input(std.mem.sliceAsBytes(self.branch)),
            .residual_in = try self.rig.input(std.mem.sliceAsBytes(self.residual)),
            .post_w = try self.rig.input(std.mem.sliceAsBytes(self.post)),
            .residual_scale = try self.rig.input(std.mem.sliceAsBytes(self.scale)),
            .next_w = try self.rig.input(std.mem.sliceAsBytes(self.next)),
            .shared_bf16 = if (self.shared) try self.rig.input(std.mem.sliceAsBytes(self.sh)) else 0,
            .shared_scale = try self.rig.input(std.mem.sliceAsBytes(self.sw)),
            .shared_scale_bf16 = false,
            .residual_out = try self.rig.output(self.count() * 4),
            .next_input_bf16 = try self.rig.scratch(self.count() * 2),
            .num_tokens = @intCast(s.rows),
            .hidden = @intCast(s.n),
        };
        self.serial = try self.rig.scratch(self.count() * 4);
        self.serial_next = try self.rig.scratch(self.count() * 2);
        return true;
    }
    pub fn run(self: *Residual) !void {
        var p = self.p;
        if (self.control) p.shared_bf16 = 0;
        try self.k.residualNorm(self.rig.s, p);
        var parallel = try cuda.Stream.init(self.rig.gpu.d, false);
        defer parallel.deinit();
        const original = self.rig.s;
        self.rig.s = parallel;
        defer self.rig.s = original;
        for (0..self.shape.rows) |r| {
            p = self.p;
            p.num_tokens = 1;
            p.branch_bf16 += r * self.shape.n * 2;
            p.residual_in += r * self.shape.n * 4;
            if (p.shared_bf16 != 0) p.shared_bf16 += r * self.shape.n * 2;
            p.residual_out = self.serial + r * self.shape.n * 4;
            p.next_input_bf16 = self.serial_next + r * self.shape.n * 2;
            try self.k.residualNorm(self.rig.s, p);
        }
        try self.rig.s.synchronize();
        try original.synchronize();
    }
    fn oracle(self: *Residual, acc: c.Accum, order: g.Order, result: ref.Result) !void {
        const n = self.shape.n;
        for (0..self.shape.rows) |r| {
            const at = r * n;
            try ref.evaluate(self.arena.allocator(), .{ .branch = self.branch[at..][0..n], .residual = self.residual[at..][0..n], .shared = if (self.shared) self.sh[at..][0..n] else null, .post = self.post, .scale = self.scale, .next = self.next, .shared_w = self.sw }, acc, order, .{ .residual = result.residual[at..][0..n], .error_bound = result.error_bound[at..][0..n], .next = result.next[at..][0..n], .next_error = result.next_error[at..][0..n] });
        }
    }
    fn allocResult(self: *Residual, out: []f64) !ref.Result {
        const mem = try self.arena.allocator().alloc(f64, 3 * self.count());
        return .{ .residual = out, .error_bound = mem[0..self.count()], .next = mem[self.count() .. 2 * self.count()], .next_error = mem[2 * self.count() ..] };
    }
    pub fn reference(self: *Residual, want: []f64, mag: []f64) !void {
        const r = try self.allocResult(want);
        try self.oracle(.none, .sequential, r);
        @memcpy(mag, r.error_bound);
    }
    pub fn bounds(_: *Residual, _: []const f64, mag: []const f64, allow: []f64) !void {
        @memcpy(allow, mag);
    }
    pub fn simulate(self: *Residual, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.oracle(acc, order, try self.allocResult(out));
    }
    pub fn check(self: *Residual, gate: g.Gate) !?[]const u8 {
        const want = try self.arena.allocator().alloc(f64, self.count());
        const r = try self.allocResult(want);
        try self.oracle(.none, .sequential, r);
        const out = try self.rig.outputBytes();
        for (want, r.error_bound, 0..) |w, limit, i| {
            const got = c.read(.f32, out, i);
            if (gate == .nonfinite) {
                if (c.classOf(got) != c.classOf(w)) return "residual nonfinite class differs from float64";
            } else if (!(got == w or @abs(got - w) <= limit)) return "residual exceeds propagated normalization and BF16-node bound";
        }
        const next_bytes = try self.arena.allocator().dupe(u8, try self.rig.bytes(self.p.next_input_bf16, self.count() * 2));
        for (r.next, r.next_error, 0..) |w, limit, i| {
            const got = c.read(.bf16, next_bytes, i);
            if (gate == .nonfinite) {
                if (c.classOf(got) != c.classOf(w)) return "next-input nonfinite class differs from float64";
            } else if (!(got == w or @abs(got - w) <= limit)) return "next input exceeds propagated residual norm bound";
        }
        if (!std.mem.eql(u8, out, try self.rig.bytes(self.serial, out.len))) return "prompt residual differs from decode rows";
        if (!std.mem.eql(u8, next_bytes, try self.rig.bytes(self.serial_next, next_bytes.len))) return "prompt next input differs from decode rows";
        if (!try self.rig.intact()) return "residual boundary changed a guard";
        return null;
    }
};
