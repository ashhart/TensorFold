//! Muse BF16 prompt attention on SM 121, compared with the generic one-split kernel.
const std = @import("std");
const cuda = @import("cuda");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const Rig = @import("contract_rig.zig").Rig;

const width = 32 * 128;
const kv_width = 2 * 128;
const window = 2048;
const ring = window + 1024;
pub const generic = "tf_mg_gqa_flash_mma";
pub const symbols = [_][:0]const u8{ "tf_mg_gqa_prefill_full", "tf_mg_gqa_prefill_sliding" };

// k counts the keys up to and including the first query, before the sliding mask.
const served = [_]c.Shape{
    .{ .rows = 17, .n = width, .k = 31 },
    .{ .rows = 1, .n = width, .k = 1 },
    .{ .rows = 129, .n = width, .k = window },
    .{ .rows = 33, .n = width, .k = ring },
    .{ .rows = 1024, .n = width, .k = 4096 },
};

fn depth(s: c.Shape) usize {
    return 128 + (s.k + s.rows + 30) / 32 * 33;
}

pub const Case = struct {
    rig: Rig,
    f: cuda.Function,
    old: cuda.Function,
    sliding: bool,
    control: bool,
    shape: c.Shape = undefined,
    slots: usize = undefined,
    q: u64 = undefined,
    k: u64 = undefined,
    v: u64 = undefined,
    gate: u64 = undefined,
    pos: u64 = undefined,
    out: u64 = undefined,
    baseline: u64 = undefined,
    transposed: u64 = undefined,
    fill: g.Fill = undefined,

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case, comptime symbol: [:0]const u8) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: transposed V " ++ symbol else "cuda muse_glimmer_attn " ++ symbol,
                .replaces = generic,
                .accum = .f32,
                .depth = depth,
                .out = .bf16,
                .ops = 2,
                .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 32 } },
                .served = &served,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
            .input_group = symbol,
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        self.fill = fill;
        self.slots = if (self.sliding) ring else shape.k + shape.rows - 1;
        var arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const pos = try a.alloc(i64, shape.rows);
        for (pos, 0..) |*p, i| p.* = @intCast(shape.k - 1 + i);
        self.pos = try self.rig.input(std.mem.sliceAsBytes(pos));
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const v = try a.alloc(u16, self.slots * kv_width);
        const k = try a.alloc(u16, v.len);
        const q = try a.alloc(u16, self.count());
        const gate = try a.alloc(u16, q.len);
        for ([_][]u16{ q, k, v, gate }) |buf| {
            if (fill == .random) {
                for (buf) |*x| x.* = c.toBf16(rng.float(f32) * 2 - 1);
            } else @memset(buf, 0);
        }
        if (fill == .nonfinite) {
            v[0] = c.toBf16(std.math.nan(f32));
            v[1] = c.toBf16(std.math.inf(f32));
            v[2] = c.toBf16(-std.math.inf(f32));
        }
        if (fill == .stress) {
            for (stress, 0..) |x, i| {
                const slot = (shape.k - 4 + i) % self.slots;
                @memset(v[slot * kv_width ..][0..kv_width], c.toBf16(x));
            }
        }
        self.q = try self.rig.input(std.mem.sliceAsBytes(q));
        self.k = try self.rig.input(std.mem.sliceAsBytes(k));
        self.v = try self.rig.input(std.mem.sliceAsBytes(v));
        self.gate = try self.rig.input(std.mem.sliceAsBytes(gate));
        if (self.control) {
            // Omitting .trans interchanges the token and feature in an 8x8 fragment.
            for (0..@min(8, self.slots)) |i| for (0..i) |j| {
                std.mem.swap(u16, &v[i * kv_width + j], &v[j * kv_width + i]);
            };
            self.transposed = try self.rig.input(std.mem.sliceAsBytes(v));
        }
        self.out = try self.rig.output(q.len * 2);
        self.baseline = try self.rig.scratch(q.len * 2);
        return true;
    }

    fn launch(self: *Case, f: cuda.Function, v: u64, dst: u64) !void {
        var args: cuda.Args = .{};
        for ([_]u64{ self.q, self.k, v, self.gate, dst, 0, 0, 0, self.pos, 0, 0 }) |p| args.add(p);
        args.add(@as(i32, @intCast(self.shape.rows)));
        args.add(@as(i32, 32));
        args.add(@as(i32, 2));
        args.add(@as(i64, @intCast(self.slots)));
        args.add(@as(i32, if (self.sliding) window else 0));
        args.add(@as(i32, 1));
        args.add(@as(f32, 1.0 / @sqrt(128.0)));
        const grid: cuda.Dim3 = .{ .x = 8, .y = @intCast((self.shape.rows + 15) / 16) };
        try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = 128 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn run(self: *Case) !void {
        try self.launch(self.f, if (self.control) self.transposed else self.v, self.out);
    }

    pub fn replaced(self: *Case) ![]const u8 {
        try self.launch(self.old, self.v, self.baseline);
        return self.rig.bytes(self.baseline, self.count() * 2);
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * width;
    }

    // Zero scores and gate make the exact result half the mean of the visible values.
    const stress = [_]f32{ 0x1p20, 1, -0x1p20 };

    fn visible(self: *Case, row: usize) usize {
        const n = self.shape.k + row;
        return if (self.sliding) @min(window, n) else n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        for (0..self.shape.rows) |r| {
            const row = want[r * width ..][0..width];
            if (self.fill == .nonfinite) {
                @memset(row, 0);
                for (0..16) |h| {
                    row[h * 128] = std.math.nan(f64);
                    row[h * 128 + 1] = std.math.inf(f64);
                    row[h * 128 + 2] = -std.math.inf(f64);
                }
            } else {
                const inv = 0.5 / @as(f64, @floatFromInt(self.visible(r)));
                @memset(row, inv);
                @memset(mag[r * width ..][0..width], (0x1p21 + 1) * inv);
            }
        }
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const terms = try self.rig.gpu.gpa.alloc(f64, self.shape.k + self.shape.rows);
        defer self.rig.gpu.gpa.free(terms);
        @memset(terms, 0);
        for (stress, 0..) |x, i| terms[self.shape.k - 4 + i] = x;
        for (0..self.shape.rows) |r| {
            const end = self.shape.k + r;
            const n = self.visible(r);
            const sum = contract.rows.sumIn(acc, order, terms[end - n .. end]);
            @memset(out[r * width ..][0..width], sum * 0.5 / @as(f64, @floatFromInt(n)));
        }
    }
};
