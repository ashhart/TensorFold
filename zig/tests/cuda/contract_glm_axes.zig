//! GLM-5.4's rope on rows at a time, a height and a width (tf_glm_rope_axes) under the contract, against float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const cols = 64;

/// The axis (time, height, width) pair i turns by: 8, 12 and 12 of the 32.
pub const axis = [32]u8{ 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 1, 1, 2, 1, 1, 2, 2, 2 };

/// Shifts as image rows have them, up to thousands of rows back, no two rows alike; one row more than the pass.
pub fn shifts(a: std.mem.Allocator, rng: std.Random, rows: usize) ![]const [3]i32 {
    const out = try a.alloc([3]i32, rows + 1);
    for (out, 0..) |*s, r| {
        const back = -@as(i32, @intCast(r)) - rng.intRangeAtMost(i32, 0, 4000);
        s.* = .{ back, back + rng.intRangeAtMost(i32, 1, 90), back + rng.intRangeAtMost(i32, 91, 180) };
    }
    return out;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

const served = [_]c.Shape{ .{ .rows = 1, .n = 64, .k = cols }, .{ .rows = 8, .n = 64, .k = cols }, .{ .rows = 256, .n = 32, .k = cols } };

/// The engine's call (cuda_axes.zig) over rows and heads: the MLA's pairs, or the indexer's (`fused`).
pub const Rope = struct {
    rig: rig_.Rig,
    ops: cuda.Module,
    fused: bool,
    late: bool = false, // the control: each row takes the next row's shifts
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    shift: []const [3]i32 = &.{},
    freqs: [cols / 2]f32 = undefined,
    in: [4]u64 = @splat(0), // the rows, the position, the frequencies, the shifts
    out: u64 = 0,
    const at = 70_000;

    const vt = g.hooks(Rope);

    pub fn kernel(self: *Rope) g.Kernel {
        const name = if (self.late) "control: GLM-5.4 rope takes each image row's axes a row late" else if (self.fused) "cuda glm tf_glm_rope_axes, the indexer's queries" else "cuda glm tf_glm_rope_axes, the attention's rows";
        return .{ .spec = .{ .name = name, .accum = .none, .depth = noSums, .out = .bf16, .served = &served }, .ctx = self, .vt = &vt, .control = if (self.late) .shapes else null };
    }

    pub fn deinit(self: *Rope) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    pub fn prepare(self: *Rope, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != cols) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.shape = shape;
        self.x = try a.alloc(u16, self.count());
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 8 - 4);
        if (fill == .nonfinite) {
            self.x[4] = c.toBf16(std.math.nan(f32));
            self.x[self.x.len / 2 + 9] = c.toBf16(std.math.inf(f32));
        }
        self.shift = try shifts(a, rng, shape.rows);
        self.freqs = cuda.mla.ropeFreqs(8.0e6);
        const pos: i32 = at;
        self.in = .{ try self.rig.input(std.mem.sliceAsBytes(self.x)), try self.rig.input(std.mem.asBytes(&pos)), try self.rig.input(std.mem.sliceAsBytes(&self.freqs)), try self.rig.input(std.mem.sliceAsBytes(self.shift)) };
        self.out = try self.rig.output(self.x.len * 2);
        return true;
    }

    pub fn run(self: *Rope) !void {
        const x: glm.axes.Axes = .{ .at = self.in[3], .ops = self.ops };
        const n = self.shape.n;
        try (if (self.late) x.from(1) else x).rope(self.rig.s, .{ .x = self.in[0], .x_row = n * cols, .x_head = cols, .out = self.out, .o_row = n * cols, .o_head = cols }, self.shape.rows, n, self.in[1], self.in[2], self.fused);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const Rope) usize {
        return self.shape.rows * self.shape.n * cols;
    }

    pub fn reference(self: *Rope, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, o| {
            const r = o / (self.shape.n * cols);
            const i = o % cols / 2;
            const p: f32 = @floatFromInt(at + @as(i64, @intCast(r)) + self.shift[r][axis[i]]);
            const angle: f64 = self.freqs[i] * p; // the fp32 product, as the kernel forms it
            const own: f64 = c.fromBf16(self.x[o]);
            const other: f64 = c.fromBf16(self.x[o ^ 1]);
            const turned = other * @sin(angle);
            w.* = own * @cos(angle) + if (o % 2 == 0) -turned else turned;
            m.* = @abs(own * @cos(angle)) + @abs(turned);
        }
    }

    /// sincosf's 2 ulp, two products and the add: within 8 units of the terms.
    pub fn bounds(_: *Rope, _: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, mag) |*l, m| l.* += if (std.math.isFinite(m)) 8 * 0x1p-24 * m * (1 + 0x1p-7) else 0;
    }

    pub fn simulate(_: *Rope, _: c.Accum, _: g.Order, _: []f64) !void {
        return error.NoSums;
    }
};
