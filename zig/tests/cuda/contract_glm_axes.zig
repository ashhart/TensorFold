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

/// The engine's three launches (cuda_dsa_block.zig): writeLatent's keys, ropeQueries' and, in place, indexQueries'.
pub const Use = enum { keys, queries, indexer };
pub const Fault = enum { none, late, packed_heads }; // the next row's shifts; heads `cols` apart

const q_lora = 2048;
const lw = 512; // a latent row's columns, before its roped ones
const qk = 192; // a query head's columns, before its roped ones

/// Where the roped columns sit, in elements: the first one, a row's stride and a head's, in the input and the output.
const Layout = struct { x: usize, x_row: usize, x_head: usize, out: usize, o_row: usize, o_head: usize };

fn layoutOf(use: Use, heads: usize) Layout {
    const row = lw + cols;
    return switch (use) {
        .keys => .{ .x = q_lora + lw, .x_row = q_lora + row, .x_head = 0, .out = lw, .o_row = row, .o_head = 0 },
        .queries => .{ .x = qk, .x_row = heads * (qk + cols), .x_head = qk + cols, .out = lw, .o_row = heads * row, .o_head = row },
        .indexer => .{ .x = 0, .x_row = heads * 128, .x_head = 128, .out = 0, .o_row = heads * 128, .o_head = 128 },
    };
}

/// One key a row; 22 and 21 heads, as three ranks split them, and one rank's 64; the indexer's 32.
fn served(use: Use) []const c.Shape {
    return switch (use) {
        .keys => &.{ .{ .rows = 1, .n = 1, .k = cols }, .{ .rows = 8, .n = 1, .k = cols }, .{ .rows = 1024, .n = 1, .k = cols } },
        .queries => &.{ .{ .rows = 1, .n = 22, .k = cols }, .{ .rows = 8, .n = 21, .k = cols }, .{ .rows = 256, .n = 22, .k = cols }, .{ .rows = 8, .n = 64, .k = cols } },
        .indexer => &.{ .{ .rows = 1, .n = 32, .k = cols }, .{ .rows = 8, .n = 32, .k = cols }, .{ .rows = 256, .n = 32, .k = cols } },
    };
}

/// The engine's call (cuda_axes.zig) at a launch's strides; the output's other columns must keep their bytes.
pub const Rope = struct {
    rig: rig_.Rig,
    ops: cuda.Module,
    use: Use,
    fault: Fault = .none,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    at_: Layout = undefined,
    x: []u16 = &.{},
    old: []u16 = &.{}, // the output before the launch: in place, the input
    shift: []const [3]i32 = &.{},
    freqs: [cols / 2]f32 = undefined,
    in: [5]u64 = @splat(0), // the rows, the position, the frequencies, the shifts, the output's first bytes
    out: u64 = 0,
    const at = 70_000;

    const vt = g.hooks(Rope);

    pub fn kernel(self: *Rope) g.Kernel {
        const name = switch (self.fault) {
            .late => "control: GLM-5.4 rope takes each image row's axes a row late",
            .packed_heads => "control: GLM-5.4 rope takes the heads as if no columns lay between them",
            .none => switch (self.use) {
                .keys => "cuda glm tf_glm_rope_axes, the attention's keys",
                .queries => "cuda glm tf_glm_rope_axes, the attention's queries",
                .indexer => "cuda glm tf_glm_rope_axes, the indexer's queries in place",
            },
        };
        return .{ .spec = .{ .name = name, .accum = .none, .depth = noSums, .out = .bf16, .in_place = self.use == .indexer, .served = served(self.use) }, .ctx = self, .vt = &vt, .control = if (self.fault != .none) .shapes else null };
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
        const l = layoutOf(self.use, shape.n);
        self.at_ = l;
        self.x = try a.alloc(u16, shape.rows * l.x_row);
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 8 - 4);
        if (fill == .nonfinite) {
            self.x[l.x + 4] = c.toBf16(std.math.nan(f32));
            self.x[shape.rows / 2 * l.x_row + shape.n / 2 * l.x_head + l.x + 9] = c.toBf16(std.math.inf(f32));
        }
        self.old = if (self.use == .indexer) self.x else try a.alloc(u16, self.count());
        if (self.use != .indexer) for (self.old) |*v| {
            v.* = c.toBf16(rng.float(f32) * 8 - 4);
        };
        self.shift = try shifts(a, rng, shape.rows);
        self.freqs = cuda.mla.ropeFreqs(8.0e6);
        const pos: i32 = at;
        self.in = .{ try self.rig.input(std.mem.sliceAsBytes(self.x)), try self.rig.input(std.mem.asBytes(&pos)), try self.rig.input(std.mem.sliceAsBytes(&self.freqs)), try self.rig.input(std.mem.sliceAsBytes(self.shift)), try self.rig.input(std.mem.sliceAsBytes(self.old)) };
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *Rope) !void {
        const x: glm.axes.Axes = .{ .at = self.in[3], .ops = self.ops };
        const l = self.at_;
        const close = self.fault == .packed_heads;
        try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.out, .len = self.count() * 2 }).copyFrom(0, self.in[4], self.count() * 2, self.rig.s.handle);
        const from = if (self.use == .indexer) self.out else self.in[0];
        try (if (self.fault == .late) x.from(1) else x).rope(self.rig.s, .{ .x = from + l.x * 2, .x_row = l.x_row, .x_head = if (close) cols else l.x_head, .out = self.out + l.out * 2, .o_row = l.o_row, .o_head = if (close) cols else l.o_head }, self.shape.rows, self.shape.n, self.in[1], self.in[2], self.use == .indexer);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *const Rope) usize {
        return self.shape.rows * self.at_.o_row;
    }

    const Turned = struct { row: usize, x: usize, d: usize }; // x: the head's first roped column in the input

    /// Output `o` as a roped column, or null where it lies between two heads'.
    fn turned(self: *const Rope, o: usize) ?Turned {
        const l = self.at_;
        const row = o / l.o_row;
        const head = if (l.o_head == 0) 0 else o % l.o_row / l.o_head;
        const col = o % l.o_row - head * l.o_head;
        if (col < l.out or col >= l.out + cols) return null;
        return .{ .row = row, .x = row * l.x_row + head * l.x_head + l.x, .d = col - l.out };
    }

    pub fn reference(self: *Rope, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*w, *m, o| {
            const t = self.turned(o) orelse {
                w.* = c.fromBf16(self.old[o]);
                m.* = 0;
                continue;
            };
            const i = t.d / 2;
            const p: f32 = @floatFromInt(at + @as(i64, @intCast(t.row)) + self.shift[t.row][axis[i]]);
            const angle: f64 = self.freqs[i] * p; // the fp32 product, as the kernel forms it
            const own: f64 = c.fromBf16(self.x[t.x + t.d]);
            const other = c.fromBf16(self.x[t.x + (t.d ^ 1)]) * @sin(angle);
            w.* = own * @cos(angle) + if (t.d % 2 == 0) -other else other;
            m.* = @abs(own * @cos(angle)) + @abs(other);
        }
    }

    /// sincosf's 2 ulp, two products and the add: within 8 units of the terms; nothing where no head turns.
    pub fn bounds(self: *Rope, _: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, mag, 0..) |*l, m, o| {
            if (self.turned(o) == null) l.* = 0 else if (std.math.isFinite(m)) l.* += 8 * 0x1p-24 * m * (1 + 0x1p-7);
        }
    }

    pub fn simulate(_: *Rope, _: c.Accum, _: g.Order, _: []f64) !void {
        return error.NoSums;
    }
};
