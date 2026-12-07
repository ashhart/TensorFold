//! Ergo routing: float64 sigmoid and selection, warp-specific NaN rules, and serial-row equality.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const rows = core.contract.rows;
const Rig = @import("contract_rig.zig").Rig;
const scale: f32 = cuda.ergo.default_routed_scaling_factor_f32;
const top = 8;

fn depth(_: c.Shape) usize {
    return 5;
}

pub fn spec(control: bool) c.Spec {
    return .{
        .name = if (control) "control ergo router wrong scale" else "ergo sigmoid router",
        .accum = .f32,
        .depth = depth,
        .ops = 10,
        .out = .f32,
        .store = .bf16, // the reference's weight: w / (sum + 1e-20) * routed_scaling_factor, then bf16
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "the reference's bf16 weight store masks the probability sum's precision" },
        .nan = .{ .stated = "selection follows the warp comparator even for NaN; a NaN probability sum gives NaN weights, as w / (sum + 1e-20) does" },
        .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 32, .min = top } },
        .served = &.{ .{ .rows = 1, .n = top, .k = 256 }, .{ .rows = 128, .n = top, .k = 256 } },
    };
}

/// The reference's weight in its order (docs/models/ergo.md, router row): the bf16 store is the spec's `store`.
fn weight(p: f64, sum: f64) f64 {
    return p / (sum + @as(f64, @as(f32, 1e-20))) * @as(f64, scale); // the kernel adds fp32 1e-20
}

const Pick = struct { id: i32 = -1, score: f64 = -std.math.inf(f64), p: f64 = 0 };
fn better(a: Pick, b: Pick) bool {
    return b.id >= 0 and (a.id < 0 or b.score > a.score or (b.score == a.score and b.id < a.id));
}

pub fn select(logits: []const f32, bias: []const f32, ids: *[top]i32, probs: *[top]f64) void {
    for (0..top) |slot| {
        var lanes: [32]Pick = @splat(.{});
        for (&lanes, 0..) |*best, lane| {
            var e = lane;
            while (e < logits.len) : (e += 32) {
                var taken = false;
                for (ids[0..slot]) |old| if (old == e) {
                    taken = true;
                };
                if (taken) continue;
                const p = 1 / (1 + @exp(-@as(f64, logits[e])));
                const next: Pick = .{ .id = @intCast(e), .score = p + bias[e], .p = p };
                if (better(best.*, next)) best.* = next;
            }
        }
        var offset: usize = 16;
        while (offset > 0) : (offset /= 2) {
            const before = lanes;
            for (&lanes, 0..) |*best, lane| if (better(before[lane], before[lane ^ offset])) {
                best.* = before[lane ^ offset];
            };
        }
        ids[slot] = lanes[0].id;
        probs[slot] = lanes[0].p;
    }
}

pub const Router = struct {
    rig: Rig,
    k: *const cuda.ergo.ErgoKernels,
    arena: std.heap.ArenaAllocator,
    control: bool = false,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x: []f32 = &.{},
    bias: []f32 = &.{},
    dx: u64 = 0,
    db: u64 = 0,
    ids: u64 = 0,
    out: u64 = 0,
    serial_ids: u64 = 0,
    serial_out: u64 = 0,

    pub fn deinit(self: *Router) void {
        self.rig.deinit();
        self.arena.deinit();
    }
    pub fn kernel(self: *Router) g.Kernel {
        return .{ .spec = spec(self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }
    const vt = g.hooks(Router);
    pub fn count(self: *Router) usize {
        return self.shape.rows * top;
    }

    pub fn prepare(self: *Router, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n != top or s.k < top) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = s;
        const a = self.arena.allocator();
        self.x = try a.alloc(f32, s.rows * s.k);
        self.bias = try a.alloc(f32, s.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.bias, 0..) |*v, e| v.* = if (fill == .stress) 0 else @as(f32, @floatFromInt(e % 11)) / 8;
        for (self.x, 0..) |*v, i| v.* = if (fill == .stress) (if (i % s.k == 0) 20 else if (i % s.k < top) @floatCast(-@log(@as(f64, 4095))) else -20) else rng.floatNorm(f32);
        if (fill == .nonfinite) {
            self.x[0] = std.math.nan(f32);
            if (s.rows > 1) self.x[s.k + 1] = std.math.inf(f32);
            if (s.rows > 2) self.x[2 * s.k + 2] = -std.math.inf(f32);
        }
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.db = try self.rig.input(std.mem.sliceAsBytes(self.bias));
        self.ids = try self.rig.scratch(self.count() * 4);
        self.out = try self.rig.output(self.count() * 4);
        self.serial_ids = try self.rig.scratch(self.count() * 4);
        self.serial_out = try self.rig.scratch(self.count() * 4);
        return true;
    }

    pub fn run(self: *Router) !void {
        try self.k.sigmoidTopkRouter(self.rig.s, self.dx, self.db, self.ids, self.out, @intCast(self.shape.rows), @intCast(self.shape.k), top, @intCast(self.shape.k), top, if (self.control) 1 else scale);
        var parallel = try cuda.Stream.init(self.rig.gpu.d, false);
        defer parallel.deinit();
        const original = self.rig.s;
        self.rig.s = parallel;
        defer self.rig.s = original;
        for (0..self.shape.rows) |r| {
            try self.k.sigmoidTopkRouter(self.rig.s, self.dx + r * self.shape.k * 4, self.db, self.serial_ids + r * top * 4, self.serial_out + r * top * 4, 1, @intCast(self.shape.k), top, @intCast(self.shape.k), top, scale);
        }
        try self.rig.s.synchronize();
        try original.synchronize();
    }

    fn oracle(self: *Router, acc: c.Accum, order: g.Order, want: []f64, mag: ?[]f64) void {
        for (0..self.shape.rows) |r| {
            var ids: [top]i32 = undefined;
            var probs: [top]f64 = undefined;
            select(self.x[r * self.shape.k ..][0..self.shape.k], self.bias, &ids, &probs);
            const sum = rows.sumIn(acc, order, &probs);
            for (probs, 0..) |p, j| {
                const w = weight(p, sum);
                want[r * top + j] = w;
                if (mag) |m| m[r * top + j] = @abs(w);
            }
        }
    }
    pub fn reference(self: *Router, want: []f64, mag: []f64) !void {
        self.oracle(.none, .sequential, want, mag);
    }
    pub fn simulate(self: *Router, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.oracle(acc, order, out, null);
    }

    pub fn check(self: *Router, gate: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        const id_bytes = try self.arena.allocator().dupe(u8, try self.rig.bytes(self.ids, self.count() * 4));
        for (0..self.shape.rows) |r| {
            var ids: [top]i32 = undefined;
            var probs: [top]f64 = undefined;
            select(self.x[r * self.shape.k ..][0..self.shape.k], self.bias, &ids, &probs);
            const sum = rows.sumIn(.none, .sequential, &probs);
            for (probs, ids, 0..) |p, id, j| {
                const at = r * top + j;
                if (std.mem.readInt(i32, id_bytes[4 * at ..][0..4], .little) != id) return "router selected a different expert";
                const want = weight(p, sum);
                const got = c.read(.f32, out, at);
                if (gate == .nonfinite) {
                    if (c.classOf(got) != c.classOf(want)) return "router violates its stated nonfinite rule";
                } else if (!(got == want or @abs(got - want) <= c.bound(spec(false), self.shape, want, @abs(want)))) return "router weight differs from the float64 sigmoid formula";
            }
        }
        if (!std.mem.eql(u8, out, try self.rig.bytes(self.serial_out, out.len))) return "prompt router weights differ from decode rows";
        if (!std.mem.eql(u8, id_bytes, try self.rig.bytes(self.serial_ids, id_bytes.len))) return "prompt router ids differ from decode rows";
        if (!try self.rig.intact()) return "router changed a guard";
        return null;
    }
};

test "Ergo router: equal scores pick lower ids and bias selects without changing sigmoid weights" {
    const logits: [256]f32 = @splat(0);
    var bias: [256]f32 = @splat(0);
    var ids: [top]i32 = undefined;
    var p: [top]f64 = undefined;
    select(&logits, &bias, &ids, &p);
    for (ids, p, 0..) |id, prob, i| {
        try std.testing.expectEqual(@as(i32, @intCast(i)), id);
        try std.testing.expectEqual(@as(f64, 0.5), prob);
    }
    bias[200] = 1;
    select(&logits, &bias, &ids, &p);
    try std.testing.expectEqual(@as(i32, 200), ids[0]);
    try std.testing.expectEqual(@as(f64, 0.5), p[0]);
}

test "Ergo router reference: the kernel's fp32 weight and bf16 store meet the reference's bound" {
    var prng = std.Random.DefaultPrng.init(0x6037);
    const r = prng.random();
    const bias: [256]f32 = @splat(0);
    for (0..64) |_| {
        var logits: [256]f32 = undefined;
        for (&logits) |*l| l.* = @floatCast(r.floatNorm(f64) * 4);
        var ids: [top]i32 = undefined;
        var probs: [top]f64 = undefined;
        select(&logits, &bias, &ids, &probs);
        // ergo.cu: each pick's fp32 sigmoid, their fp32 sum, then w / (sum + 1e-20f) * scale in fp32 and its bf16
        var p32: [top]f32 = undefined;
        var sum32: f32 = 0;
        for (&p32, ids) |*p, id| {
            p.* = 1.0 / (1.0 + @exp(-logits[@intCast(id)]));
            sum32 += p.*;
        }
        const sum = rows.sumIn(.none, .sequential, &probs);
        for (p32, probs) |p, p64| {
            const got: f64 = c.fromBf16(c.toBf16(p / (sum32 + 1e-20) * scale));
            const want = weight(p64, sum);
            try std.testing.expect(@abs(got - want) <= c.bound(spec(false), .{ .rows = 1, .n = top, .k = 256 }, want, @abs(want)));
        }
    }
}
