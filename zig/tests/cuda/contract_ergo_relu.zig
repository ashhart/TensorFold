//! Ergo's activation against a scalar float64 formula and exact serial-row launches.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const Rig = @import("contract_rig.zig").Rig;

fn depth(_: c.Shape) usize {
    return 0;
}

pub fn spec(control: bool) c.Spec {
    return .{
        .name = if (control) "control ergo relu squared missing tail" else "ergo relu squared",
        .accum = .none,
        .depth = depth,
        .ops = 1,
        .out = .bf16,
        .nan = .{ .stated = "NaN and nonpositive inputs produce positive zero; positive infinity is preserved" },
        .tiles = .{ .{ .size = 16 }, .{ .size = 256 }, .{} },
        .served = comptime @import("contract_ergo_shapes.zig").widths(8192, 1) ++ @as([]const c.Shape, &.{.{ .rows = 128, .n = 32768, .k = 1 }}),
    };
}

pub fn scalar(x: f64) f64 {
    const r = if ((@as(u64, @bitCast(x)) & 0x7fff_ffff_ffff_ffff) > 0x7ff0_0000_0000_0000) 0 else if (x > 0) x else 0;
    return r * r;
}

pub const Relu = struct {
    rig: Rig,
    k: *const cuda.ergo.ErgoKernels,
    control: bool = false,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x: []u16 = &.{},
    dx: u64 = 0,
    dy: u64 = 0,
    serial: u64 = 0,

    pub fn deinit(self: *Relu) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    pub fn kernel(self: *Relu) g.Kernel {
        return .{ .spec = spec(self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    const vt = g.hooks(Relu);

    pub fn prepare(self: *Relu, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != 1) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.x = try self.arena.allocator().alloc(u16, self.count());
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (self.x) |*v| v.* = c.toBf16(4 * rng.floatNorm(f32));
        if (fill == .nonfinite) {
            const special = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), -0.0 };
            for (special, 0..) |v, i| if (i < self.x.len) {
                self.x[i] = c.toBf16(v);
            };
        }
        self.x[self.x.len - 1] = c.toBf16(1.5);
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.dy = try self.rig.output(self.x.len * 2);
        self.serial = try self.rig.scratch(self.x.len * 2);
        return true;
    }

    pub fn run(self: *Relu) !void {
        try self.k.relu2Bf16(self.rig.s, self.dx, self.dy, self.count() - @intFromBool(self.control));
        var parallel = try cuda.Stream.init(self.rig.gpu.d, false);
        defer parallel.deinit();
        const original = self.rig.s;
        self.rig.s = parallel;
        defer self.rig.s = original;
        for (0..self.shape.rows) |r| {
            const off = r * self.shape.n * 2;
            try self.k.relu2Bf16(self.rig.s, self.dx + off, self.serial + off, self.shape.n);
        }
        try self.rig.s.synchronize();
        try original.synchronize();
    }

    pub fn count(self: *Relu) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Relu, want: []f64, mag: []f64) !void {
        for (self.x, want, mag) |h, *w, *m| {
            w.* = scalar(c.fromBf16(h));
            m.* = @abs(w.*);
        }
    }

    pub fn check(self: *Relu, _: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        for (self.x, 0..) |h, i| {
            const want = c.toBf16(@floatCast(scalar(c.fromBf16(h))));
            if (std.mem.readInt(u16, out[2 * i ..][0..2], .little) != want)
                return "activation differs from the independent float64 formula rounded once";
        }
        if (!std.mem.eql(u8, out, try self.rig.bytes(self.serial, out.len)))
            return "prompt activation differs from serial decode rows";
        if (!try self.rig.intact()) return "activation changed a guard";
        return null;
    }
};

test "Ergo activation: every BF16 input agrees with one float64 square and final RNE" {
    for (0..65536) |i| {
        const v = c.fromBf16(@intCast(i));
        const r: f32 = if ((@as(u32, @bitCast(v)) & 0x7fff_ffff) > 0x7f80_0000) 0 else if (v > 0) v else 0;
        const expected = c.toBf16(@floatCast(scalar(v)));
        try std.testing.expectEqual(expected, c.toBf16(r * r));
    }
}
