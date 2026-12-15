//! The joint schema head's CUDA span contract: piece sums, both lexical layouts, and span means.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Fns = @import("qwen35").joint_schema.Fns;

pub const Which = enum {
    sums,
    table_sums,
    row_major_sums,
    means,

    fn isTable(which: Which) bool {
        return which == .table_sums or which == .row_major_sums;
    }
};

/// A span's rows in this piece, one chain from the sum it carries in.
fn chain(s: c.Shape) usize {
    return s.rows + 1;
}

fn one(_: c.Shape) usize {
    return 1;
}

/// rows: a piece's rows (the table's ids), n: spans, k: the hidden width; a 1,024-row piece of Clef-Flash, and less.
const served = [_]c.Shape{ .{ .rows = 1024, .n = 24, .k = 4096 }, .{ .rows = 64, .n = 9, .k = 1024 }, .{ .rows = 1, .n = 3, .k = 4096 } };
const dim_tiles = [3]c.Tile{ .{}, .{}, .{ .size = 256 } };
/// Where the piece starts in the prompt: spans begin before it, inside it and after it.
const first = 300;
const vocab = 97;
const clef_vocab = 248320;
const lex_served = served ++ [_]c.Shape{ .{ .rows = 1024, .n = 1024, .k = 4096 }, .{ .rows = 16384, .n = 6, .k = 4096 } };
const row_major_served = [_]c.Shape{
    .{ .rows = 1024, .n = 24, .k = 2048 },
    .{ .rows = 1, .n = 3, .k = 2048 },
    .{ .rows = 1024, .n = 1024, .k = 2048 },
    .{ .rows = 16384, .n = 6, .k = 2048 },
};
const lex_tiles = [3]c.Tile{ .{}, .{}, .{ .size = 256, .step = 64, .min = 64 } };

pub fn spec(which: Which, control: bool) c.Spec {
    return switch (which) {
        .sums, .table_sums, .row_major_sums => .{
            .name = switch (which) {
                .sums => if (control) "control shapes: joint schema span sums drop last row" else "cuda joint schema tf_js_span_sums (piece rows)",
                .table_sums => if (control) "control shapes: joint schema lex sums read row-major layout" else "cuda joint schema tf_js_lex_sums_v2 (packed table rows by id)",
                .row_major_sums => if (control) "control shapes: joint schema row-major lex sums read packed layout" else "cuda joint schema tf_js_lex_sums_v2 (row-major table rows by id)",
                .means => unreachable,
            },
            .accum = .f32,
            .depth = chain,
            .out = .f32,
            .in_place = true,
            .tiles = if (which.isTable()) lex_tiles else dim_tiles,
            .served = if (which == .row_major_sums) &row_major_served else if (which == .table_sums) &lex_served else &served,
            .nan = .propagate,
        },
        .means => .{ .name = if (control) "control shapes: joint schema span means omit division" else "cuda joint schema tf_js_span_means", .accum = .none, .depth = one, .ops = 1, .out = .bf16, .tiles = dim_tiles, .served = &served },
    };
}

pub const Spans = struct {
    rig: rig_.Rig,
    which: Which,
    fns: Fns,
    control: bool,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    rows: []u16 = &.{}, // piece rows, or the table
    ids: []i32 = &.{},
    spans: []i32 = &.{},
    start: []f32 = &.{}, // the sums carried in, or the means' sums
    d_rows: u64 = 0,
    d_ids: u64 = 0,
    d_spans: u64 = 0,
    out: u64 = 0,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, fns: Fns, ctl: cuda.Module, which: Which, control: bool) !Spans {
        var f = fns;
        if (control) switch (which) {
            .sums => f.k.span_sums = try ctl.function("tf_ctl_js_span_short"),
            .table_sums => f.k.lex_sums_v2 = try ctl.function("tf_ctl_js_lex_rowmajor"),
            .row_major_sums => {}, // Feed the production launcher the wrong layout in run().
            .means => f.k.span_means = try ctl.function("tf_ctl_js_means_undivided"),
        };
        return .{ .rig = .{ .gpu = gpu, .s = s }, .which = which, .fns = f, .control = control, .arena = .init(gpu.gpa) };
    }

    pub fn deinit(self: *Spans) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Spans) g.Kernel {
        return .{ .spec = spec(self.which, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    const vt = g.hooks(Spans);

    /// Spans around the piece [first, first + rows): before, over its start, inside, over its end, after, around it.
    fn spanOf(i: usize, rows: usize, rng: std.Random) [2]i32 {
        const r: i32 = @intCast(rows);
        const f: i32 = first;
        const lo: i32, const hi: i32 = switch (i % 6) {
            0 => .{ f - 40, f - 3 },
            1 => .{ f - 7, f + @min(r, 5) },
            2 => .{ f + @divFloor(r, 3), f + @divFloor(r, 3) + 1 + @as(i32, @intCast(rng.uintLessThan(u32, @intCast(@max(1, @divFloor(r, 2)))))) },
            3 => .{ f + r - @min(r, 4), f + r + 20 },
            4 => .{ f + r, f + r + 9 },
            else => .{ f - 2, f + r + 2 },
        };
        return .{ lo, @max(hi, lo + 1) };
    }

    pub fn prepare(self: *Spans, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        if (self.which.isTable() and shape.k % 64 != 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        const a = self.arena.allocator();
        self.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.spans = try a.alloc(i32, 2 * shape.n);
        for (0..shape.n) |i| {
            const sp = spanOf(i, shape.rows, rng);
            self.spans[2 * i] = sp[0];
            self.spans[2 * i + 1] = sp[1];
        }
        const table = self.which.isTable();
        // Lexical sums take complete spans, clipped here to the piece used by the piece-row reference.
        if (table) for (0..shape.n) |i| {
            const o = self.overlapOf(i);
            self.spans[2 * i] = @intCast(o[0]);
            self.spans[2 * i + 1] = @intCast(o[1]);
        };
        self.start = try a.alloc(f32, shape.n * shape.k);
        self.ids = try a.alloc(i32, first + shape.rows + 64);
        const hidden: usize = if (self.which == .row_major_sums) 2048 else 4096;
        const full = table and shape.rows == 1024 and shape.n == 1024 and shape.k == hidden;
        // Complete tiles keep the packed negative control in bounds even on the small row-major fixture.
        const nv: usize = if (full) clef_vocab else if (self.which == .row_major_sums) 128 else vocab;
        for (self.ids, 0..) |*v, p| v.* = @intCast((p * 7919 + 17) % nv);
        // Reach row-tile seams and the last vocabulary row, with repeated ids in later prompt positions.
        for ([_]usize{ 0, 7, 8, 63, 64, nv - 1 }, 0..) |id, i| self.ids[first + i] = @intCast(id);
        self.ids[first + shape.rows - 1] = @intCast(nv - 1);
        self.rows = try a.alloc(u16, (if (table) nv else shape.rows) * shape.k);
        for (self.rows) |*v| v.* = c.toBf16(switch (fill) {
            .stress => 0,
            else => rng.float(f32) * 8 - 4,
        });
        for (self.start, 0..) |*v, i| v.* = if (self.which == .means) @floatFromInt(@as(i32, @intCast(i % 41)) - 20) else if (fill == .stress) 0 else rng.float(f32) * 2 - 1;
        // gate 4's rows: 2048, a small integer, -2048, a small one: fp32 keeps the small ones, fp16 and bf16 lose them
        if (fill == .stress and self.which != .means) for (0..shape.rows) |i| {
            const r = self.rows[self.row(first + i) * shape.k ..][0..shape.k];
            for (r, 0..) |*v, d| {
                const big: f32 = if (d % 2 == 0) 2048 else -2048;
                v.* = c.toBf16(switch (i % 4) {
                    0 => big,
                    2 => -big,
                    else => @floatFromInt(1 + d % 7),
                });
            }
        };
        if (fill == .nonfinite) {
            const plant = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
            if (self.which == .means) {
                for (plant, 0..) |p, i| self.start[i * 7 % self.start.len] = p;
            } else for (plant, 0..) |p, i| {
                // a piece row the second span covers: its first rows
                self.rows[self.row(first + i % shape.rows) * shape.k + i * 7 % shape.k] = c.toBf16(p);
            }
        }
        self.d_spans = try self.rig.input(std.mem.sliceAsBytes(self.spans));
        if (self.which == .means) {
            self.d_rows = try self.rig.input(std.mem.sliceAsBytes(self.start));
            self.out = try self.rig.output(shape.n * shape.k * 2);
            return true;
        }
        if (self.which == .table_sums) {
            const lane = try a.alloc(u16, (nv + 127) / 128 * 128 * shape.k);
            defer a.free(lane);
            cuda.qmmf.packBf16(lane, self.rows, nv, shape.k);
            self.d_rows = try self.rig.input(std.mem.sliceAsBytes(lane));
        } else self.d_rows = try self.rig.input(std.mem.sliceAsBytes(self.rows));
        self.d_ids = if (table) try self.rig.input(std.mem.sliceAsBytes(self.ids)) else 0;
        self.out = try self.rig.output(self.start.len * 4);
        return true;
    }

    pub fn run(self: *Spans) !void {
        const s = self.shape;
        if (self.which == .means) {
            try self.fns.spanMeans(self.rig.s, self.d_rows, self.d_spans, s.n, s.k, self.out);
        } else {
            try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.out, .len = self.start.len * 4 }).upload(0, std.mem.sliceAsBytes(self.start));
            if (self.which.isTable()) {
                const row_major = self.which == .row_major_sums and !self.control;
                try self.fns.lexSums(self.rig.s, self.d_rows, self.d_ids, s.k, self.d_spans, s.n, self.out, row_major);
            } else try self.fns.spanSums(self.rig.s, self.d_rows, first, s.rows, s.k, self.d_spans, s.n, self.out);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Spans) usize {
        return self.shape.n * self.shape.k;
    }

    /// The table row (or the piece row) prompt row p reads.
    fn row(self: *Spans, p: usize) usize {
        return if (self.which.isTable()) @intCast(self.ids[p]) else p - first;
    }

    fn overlapOf(self: *Spans, i: usize) [2]usize {
        const lo: usize = @intCast(@max(self.spans[2 * i], first));
        const hi: usize = @intCast(@min(self.spans[2 * i + 1], first + @as(i32, @intCast(self.shape.rows))));
        return .{ lo, @max(lo, hi) };
    }

    pub fn reference(self: *Spans, want: []f64, mag: []f64) !void {
        const k = self.shape.k;
        for (0..self.shape.n) |i| for (0..k) |d| {
            const at = i * k + d;
            if (self.which == .means) {
                want[at] = self.start[at] / @as(f64, @floatFromInt(self.spans[2 * i + 1] - self.spans[2 * i]));
                mag[at] = 0;
                continue;
            }
            var s: f64 = self.start[at];
            var raw: f32 = self.start[at];
            var m: f64 = @abs(s);
            const o = self.overlapOf(i);
            for (o[0]..o[1]) |p| {
                const v = c.fromBf16(self.rows[self.row(p) * k + d]);
                s += v;
                raw += v;
                m += @abs(v);
            }
            want[at] = if (self.which.isTable()) raw else s;
            mag[at] = m;
        };
    }

    /// Both layouts must give the raw rows' FP32 chain, including the sum carried in, without another rounding.
    pub fn bounds(self: *Spans, _: []const f64, _: []const f64, allow: []f64) !void {
        if (self.which.isTable()) @memset(allow, 0);
    }

    /// The kernel's one chain a span, from the carried sum, in `acc` (every order is that chain).
    pub fn simulate(self: *Spans, acc: c.Accum, _: g.Order, out: []f64) !void {
        const k = self.shape.k;
        for (0..self.shape.n) |i| for (0..k) |d| {
            var s = rnd(acc, self.start[i * k + d]);
            const o = self.overlapOf(i);
            for (o[0]..o[1]) |p| s = rnd(acc, s + rnd(acc, c.fromBf16(self.rows[self.row(p) * k + d])));
            out[i * k + d] = s;
        };
    }
};

fn rnd(acc: c.Accum, v: f64) f64 {
    return switch (acc) {
        .f32 => @as(f32, @floatCast(v)),
        .f16 => @as(f16, @floatCast(v)),
        .bf16 => c.fromBf16(c.toBf16(@floatCast(v))),
        .none => v,
    };
}
