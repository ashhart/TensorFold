//! Clef-2 attention uses both KV groups, or one as an exact-split rank does. Each control omits the last block.
const std = @import("std");
const cuda = @import("cuda");
const ct = @import("core").contract;
const c = ct.spec;
const g = ct.gates;
const gpu_check = @import("check.zig");
const common = @import("contract_clef_common.zig");
const bf = common.bf;
const launch = common.launch;

fn number(i: usize) f64 {
    return @floatFromInt(i);
}

fn depth(s: c.Shape) usize {
    return s.k;
}

fn dims(comptime widths: []const usize, comptime n: usize, comptime k: usize) []const c.Shape {
    return comptime blk: {
        var items: [widths.len]c.Shape = undefined;
        for (&items, widths) |*item, rows| item.* = .{ .rows = rows, .n = n, .k = k };
        const shapes = items;
        break :blk &shapes;
    };
}

const special = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32) };

pub const Case = struct {
    pub const Which = enum { rotary, prepare, index_vectors, select_groups, softmax, combine, tile_mma_score, tile_mma_value };

    rig: common.Rig,
    func: cuda.Function,
    which: Which,
    control: bool,
    name: []const u8,
    group: []const u8,
    n: usize = 0,
    start: usize = 0,
    // The second KV group alone through offset views, as sdpa launches it for one exact-split rank.
    half: bool = false,
    fill: g.Fill = .random,
    // Each input keeps its original host bytes for the independent reference.
    arena: std.heap.ArenaAllocator,
    inputs: [6][]u16 = undefined,
    floats: []f32 = &.{},
    running: []f32 = &.{},
    prev: []f32 = &.{},
    mask: []u8 = &.{},
    ptr: [9]u64 = undefined,

    pub fn init(gpu: gpu_check.Gpu, stream: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        return switch (which) {
            inline else => |w| blk: {
                const id = "full_attn." ++ @tagName(w);
                const name = "clef_cuda " ++ id;
                break :blk .{
                    .rig = .{ .gpu = gpu, .s = stream },
                    .arena = .init(gpu.gpa),
                    .func = try module.function(ct.registry.clefSymbol(id)),
                    .which = w,
                    .control = control,
                    .name = if (control) "control " ++ name ++ " missing final block" else name,
                    .group = name,
                };
            },
        };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = common.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        const served = switch (self.which) {
            .rotary => dims(&.{ 9, 1, 7, 8, 8192 }, 64, 0),
            .prepare => dims(&.{ 8, 1, 7, 9 }, 5120, 256),
            .index_vectors => dims(&.{ 5, 3, 4, 2052, 2053 }, 512, 128),
            .select_groups => dims(&.{ 2052, 2053, 2055, 2056, 8192 }, 512, 4),
            .softmax => dims(&.{ 7, 1, 127, 128, 129, 257, 2053, 3, 130, 258 }, 128, 128),
            .combine => dims(&.{ 7, 1, 127, 128, 129, 257, 3, 130, 258 }, 256, 2),
            .tile_mma_score => dims(&.{ 5, 1, 127, 128, 129 }, 128, 256),
            .tile_mma_value => dims(&.{ 5, 1, 127, 128, 129 }, 256, 128),
        };
        return .{
            .ctx = self,
            .vt = &vt,
            .input_group = self.group,
            .control = if (self.control) .shapes else null,
            .spec = .{
                .name = self.name,
                .served = served,
                .in_place = self.which == .softmax or self.which == .combine,
                .depth = depth,
                .accum = if (self.which == .rotary) .none else .f32,
                .out = switch (self.which) {
                    .select_groups => .raw,
                    .tile_mma_score, .tile_mma_value, .softmax => .f32,
                    else => .bf16,
                },
                .nan = switch (self.which) {
                    .rotary => .{ .stated = "integer positions only, every sine and cosine is finite" },
                    .select_groups => .{ .stated = "ReLU drops NaN and negative infinity, positive infinity ranks first, ties are stable" },
                    .softmax => .{ .stated = "masked scores are ignored, fmax ignores NaNs, visible NaNs propagate into the denominator" },
                    else => .propagate,
                },
            },
        };
    }

    fn words(self: *Case, slot: usize, len: usize, rng: std.Random) ![]u16 {
        const x = try self.arena.allocator().alloc(u16, len);
        for (x) |*v| v.* = c.toBf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) * 0.25);
        self.inputs[slot] = x;
        return x;
    }

    fn bind(self: *Case, slots: usize) !void {
        for (0..slots) |i| self.ptr[i] = try self.rig.input(std.mem.sliceAsBytes(self.inputs[i]));
    }

    fn plant(x: []u16, stride: usize) void {
        for (special, 0..) |v, i| x[i * stride] = c.toBf16(v);
        x[3 * stride + 1] = c.toBf16(-std.math.inf(f32));
    }

    // 256² + (k-1) × 2² overflows half and changes rounded RMS in every BF16 summation order.
    fn stress(x: []u16, stride: usize) void {
        for (x, 0..) |*v, i| v.* = c.toBf16(if (i % stride == 0) 256 else 2);
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const expected = self.kernel().spec.served[0];
        if (shape.rows == 0 or shape.rows > 8192 or shape.n != expected.n or shape.k != expected.k) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const a = self.arena.allocator();
        const n = switch (self.which) {
            .select_groups => @max(shape.rows, 2052),
            .softmax, .combine => if (fill == .stress) @as(usize, 129) else shape.rows,
            .tile_mma_score, .tile_mma_value => if (fill == .stress) @as(usize, 128) else shape.rows,
            else => shape.rows,
        };
        self.n = n;
        self.half = (self.which == .softmax or self.which == .combine) and (n == 3 or n == 130 or n == 258);
        self.start = if (n == 129 or n == 257 or n == 130 or n == 258) 128 else 0;
        self.fill = fill;
        const groups = (n + 3) / 4;
        const p = &self.ptr;
        switch (self.which) {
            .rotary => p[0] = try self.rig.output(n * 64 * 2),
            .prepare, .index_vectors => {
                const index = self.which == .index_vectors;
                const dim: usize = if (index) 128 else 256;
                const q = try self.words(0, n * (if (index) @as(usize, 640) else 8192), rng);
                if (!index) {
                    _ = try self.words(1, n * 512, rng);
                    _ = try self.words(2, n * 512, rng);
                }
                const w: usize = if (index) 1 else 3;
                const qw = try self.words(w, dim, rng);
                const kw = try self.words(w + 1, dim, rng);
                const cs = try self.words(w + 2, n * 64, rng);
                // Vary signs while keeping query norms away from BF16 midpoints.
                for (q, 0..) |*v, i| v.* = c.toBf16(@as(f32, @floatFromInt(1 + i % 4)) * (if (v.* & 0x8000 == 0) @as(f32, 1) else -1));
                if (fill == .nonfinite) {
                    plant(q, if (index) 640 else 8192);
                    if (!index) plant(self.inputs[1], 512);
                } else if (fill == .stress) {
                    stress(q, dim);
                    if (!index) stress(self.inputs[1], dim);
                    @memset(qw, 0);
                    @memset(kw, 0);
                    for (cs, 0..) |*v, i| v.* = c.toBf16(if (i % 2 == 0) 1 else 0);
                }
                try self.bind(w + 3);
                p[w + 3] = try self.rig.output(n * (if (index) @as(usize, 512) else 4096) * 2);
                p[w + 4] = try self.rig.output((if (index) groups * 128 else n * 512) * 2);
                if (!index) p[8] = try self.rig.output(n * 512 * 2);
            },
            .select_groups => {
                const x = try a.alloc(u16, n * groups * 4);
                self.inputs[0] = x;
                @memset(x, 0);
                for (2051..n) |row| {
                    const scores = x[row * 4 * groups ..][0 .. 4 * groups];
                    if (fill == .stress) {
                        @memset(scores[0..groups], c.toBf16(256));
                        scores[groups + 512] = c.toBf16(0.03125);
                    } else {
                        for (scores) |*v| v.* = c.toBf16(@floatFromInt(rng.intRangeAtMost(i8, -4, 7)));
                        if (fill == .nonfinite) {
                            for (special, 0..) |v, i| scores[i] = c.toBf16(v);
                            scores[groups + 3] = c.toBf16(-std.math.inf(f32));
                        }
                    }
                }
                try self.bind(1);
                p[1] = try self.rig.output(n * groups);
            },
            .tile_mma_score, .tile_mma_value => {
                const score = self.which == .tile_mma_score;
                const k: usize = if (score) 256 else 128;
                const l = try self.words(0, n * 16 * k, rng);
                const r = try self.words(1, n * 512, rng);
                if (fill == .nonfinite) plant(l, k);
                if (fill == .stress) {
                    stress(l, k);
                    if (score) stress(r, k) else for (r, 0..) |*v, i| {
                        v.* = c.toBf16(if (i / 256 % 128 == 0) 256 else 2);
                    }
                }
                try self.bind(2);
                p[2] = try self.rig.output(self.count() * 4);
            },
            .softmax, .combine => try self.prepareTile(rng),
        }
        return true;
    }

    fn prepareTile(self: *Case, rng: std.Random) !void {
        const a = self.arena.allocator();
        const n = self.n;
        const p = &self.ptr;
        const soft = self.which == .softmax;
        self.floats = try a.alloc(f32, n * 16 * (if (soft) @as(usize, 128) else 256));
        self.prev = try a.alloc(f32, n * 16 * 4);
        for (self.floats) |*x| x.* = @as(f32, @floatFromInt(rng.intRangeAtMost(i8, -4, 4))) * (if (soft) @as(f32, 16) else 0.25);
        for (0..n * 16) |i| {
            self.prev[i * 4 ..][0..4].* = if (soft) .{ 1, 32, 0, 0 } else .{ 0, 4, 0.25, 0.125 };
        }
        if (self.fill == .nonfinite) {
            const at: usize = if (self.half) 8 * n else 0;
            for (special, 0..) |v, i| self.floats[(at + 8 + i) * (if (soft) @as(usize, 128) else 256)] = v;
            self.floats[(at + 11) * (if (soft) @as(usize, 128) else 256) + 1] = -std.math.inf(f32);
        }
        if (self.fill == .stress) {
            // Measure 128 + 2^-6 in softmax and cancellation in the gated combination.
            @memset(self.floats, if (soft) 0 else -255.96875);
            for (0..n * 16) |i| {
                self.prev[i * 4 ..][0..4].* = if (soft) .{ 6, 128, 0, 0 } else .{ 0, 1, 1, 1 };
            }
        }
        p[0] = try self.rig.input(std.mem.sliceAsBytes(self.floats));
        p[1] = try self.rig.input(std.mem.sliceAsBytes(self.prev));
        if (soft) {
            self.mask = try a.alloc(u8, n * ((n + 3) / 4));
            for (self.mask, 0..) |*v, i| v.* = @intFromBool(i % 3 != 0);
            p[2] = try self.rig.input(self.mask);
            // Bind state first so gate 4 reads the FP32 denominator.
            p[3] = try self.rig.output(self.prev.len * 4);
            p[4] = try self.rig.output(self.floats.len * 2);
        } else {
            const qg = try self.words(0, n * 8192, rng);
            self.running = try a.alloc(f32, n * 4096);
            for (self.running, 0..) |*x, i| x.* = if (self.fill == .stress) 256 else @floatFromInt(i % 17);
            if (self.fill == .stress) @memset(qg, 0);
            p[2] = try self.rig.input(std.mem.sliceAsBytes(self.running));
            p[3] = try self.rig.input(std.mem.sliceAsBytes(qg));
            // A middle chunk keeps the running sums and finishes the positions whose last keys it holds.
            p[4] = if (self.start + 128 < n) try self.rig.output(self.running.len * 4) else try self.rig.scratch(self.running.len * 4);
            p[5] = try self.rig.output(self.running.len * 2);
        }
    }

    pub fn run(self: *Case) !void {
        const p = self.ptr;
        const n = self.n;
        const groups = (n + 3) / 4;
        const len: i32 = @intCast(n);
        const start: i32 = @intCast(self.start);
        const omit: usize = @intFromBool(self.control);
        const active = n - self.start;
        const m: u64 = if (self.half) n * 8 else 0;
        const r = &self.rig;
        switch (self.which) {
            .rotary => try launch(r, self.func, (n + 7) / 8 - omit, 1, 256, .{ p[0], len }),
            .prepare => try launch(r, self.func, n * 18 - omit, 1, 256, .{ p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], len }),
            .index_vectors => try launch(r, self.func, n * 4 + groups - omit, 1, 128, .{ p[0], p[1], p[2], p[3], p[4], p[5], len }),
            .select_groups => try launch(r, self.func, n - omit, 1, 256, .{ p[0], p[1], @as(i32, @intCast(groups)) }),
            .softmax => {
                try common.copy(r, p[3], p[1], self.prev.len * 4);
                try launch(r, self.func, active - omit, 1, if (self.half) 128 else 256, .{ p[0] + m * 512, p[2], p[4] + m * 256, p[3] + m * 16, len, start });
            },
            .combine => {
                try common.copy(r, p[4], p[2], self.running.len * 4);
                const heads: u64 = if (self.half) 8 else 0;
                try launch(r, self.func, (if (self.half) 8 * active else 16 * active) - omit, 1, 256, .{ p[0] + m * 1024, p[1] + m * 16, p[4] + m * 1024, p[3] + heads * 1024, p[5] + heads * 512, len, start });
            },
            .tile_mma_score, .tile_mma_value => {
                const per: usize = if (self.which == .tile_mma_score) 2 else 4;
                try launch(r, self.func, active * per - omit, 2, 128, .{ p[0], p[1], p[2], len, start });
            },
        }
    }

    pub fn count(self: *Case) usize {
        const n = self.n;
        return switch (self.which) {
            .rotary => n * 64,
            .prepare => n * 5120,
            .index_vectors => n * 512 + (n + 3) / 4 * 128,
            .select_groups => n * ((n + 3) / 4),
            .softmax => n * 16 * 4,
            .combine => n * 4096 * (if (self.start + 128 < n) @as(usize, 2) else 1),
            .tile_mma_value => n * 4096,
            .tile_mma_score => n * 2048,
        };
    }

    fn vectorRows(self: *Case, out: []f64, acc: c.Accum, order: g.Order) void {
        const index = self.which == .index_vectors;
        const n = self.n;
        const dim: usize = if (index) 128 else 256;
        const w: usize = if (index) 1 else 3;
        const queries = n * (if (index) @as(usize, 4) else 16);
        const keys = if (index) (n + 3) / 4 else n * 2;
        for (0..queries + keys) |i| {
            const is_q = i < queries;
            const t = if (is_q) i else i - queries;
            const pos = if (index) (if (is_q) t / 4 else t * 4) else if (is_q) t / 8 % n else t % n;
            const h = if (index) t % 4 else if (is_q) (t / (8 * n)) * 8 + t % 8 else t / n;
            const weight = self.inputs[w + @as(usize, @intFromBool(!is_q))];
            var x: [256]f64 = undefined;
            var sq: [256]f64 = undefined;
            for (0..dim) |d| {
                if (index and !is_q) {
                    var pool: [4]f64 = @splat(0);
                    for (0..@min(4, n - pos)) |j| pool[j] = c.fromBf16(self.inputs[0][(pos + j) * 640 + 512 + d]);
                    x[d] = bf(ct.rows.sumIn(acc, order, &pool) * 0.25);
                } else if (index) {
                    x[d] = c.fromBf16(self.inputs[0][pos * 640 + h * 128 + d]);
                } else if (is_q) {
                    x[d] = c.fromBf16(self.inputs[0][(pos * 16 + h) * 512 + d]);
                } else {
                    const src = (pos * 2 + h) * 256 + d;
                    x[d] = c.fromBf16(self.inputs[1][src]);
                    out[(i + keys) * dim + d] = c.fromBf16(self.inputs[2][src]);
                }
                sq[d] = x[d] * x[d];
            }
            const scale = 1.0 / @sqrt(ct.rows.sumIn(acc, order, sq[0..dim]) / number(dim) + 1e-6);
            for (0..dim) |d| x[d] = bf(x[d] * scale * (1.0 + @as(f64, c.fromBf16(weight[d]))));
            for (0..dim) |d| {
                const j = pos * 64 + 2 * (d % 32);
                const cs = self.inputs[w + 2];
                const other = if (d < 32) -x[d ^ 32] else x[d ^ 32];
                out[i * dim + d] = if (d >= 64) x[d] else bf(bf(x[d] * c.fromBf16(cs[j])) + bf(other * c.fromBf16(cs[j + 1])));
            }
        }
    }

    // A histogram checks the stable top 512 independently of the device's radix sort.
    fn selection(self: *Case, out: []f64, acc: c.Accum, order: g.Order) void {
        const groups = (self.n + 3) / 4;
        @memset(out, 255);
        for (2051..self.n) |row| {
            const complete = (row + 1) / 4;
            var keys: [2048]u8 = undefined;
            var hist: [30]usize = @splat(0);
            for (0..complete) |j| {
                var terms: [4]f64 = undefined;
                for (&terms, 0..) |*x, h| {
                    const v = c.fromBf16(self.inputs[0][(4 * row + h) * groups + j]);
                    x.* = if (v > 0) v else 0;
                }
                const value = ct.rows.sumIn(acc, order, &terms);
                const key: u8 = if (self.fill == .stress) @intFromBool(value > 256) else if (std.math.isInf(value)) 29 else @intFromFloat(value);
                keys[j] = key;
                hist[key] += 1;
            }
            var remaining: usize = 512;
            var cutoff: usize = hist.len - 1;
            while (hist[cutoff] < remaining) : (cutoff -= 1) remaining -= hist[cutoff];
            for (keys[0..complete], 0..) |key, j| {
                const tie = key == cutoff and remaining != 0;
                out[row * groups + j] = if (key > cutoff or tie) 1 else 0;
                if (tie) remaining -= 1;
            }
        }
    }

    fn mma(self: *Case, out: []f64, acc: c.Accum, order: g.Order) void {
        const score = self.which == .tile_mma_score;
        const width: usize = if (score) 128 else 256;
        const k: usize = if (score) 256 else 128;
        const n = self.n;
        const l = self.inputs[0];
        const r = self.inputs[1];
        var terms: [256]f64 = undefined;
        for (out, 0..) |*v, i| {
            const row = i / width;
            const col = i % width;
            const b = row / (n * 8);
            if (row / 8 % n < self.start) {
                v.* = std.math.nan(f64);
                continue;
            }
            var sum: f64 = 0;
            for (0..k) |d| {
                const key = self.start + (if (score) col else d);
                const offset = (b * n + key) * 256 + (if (score) d else col);
                const rhs: f64 = if (key < n) c.fromBf16(r[offset]) else 0;
                const product = c.fromBf16(l[row * k + d]) * rhs;
                if (self.fill == .stress) terms[d] = product else sum += product;
            }
            if (self.fill == .stress) {
                // The stress rows and columns are identical, including both KV groups.
                @memset(out, ct.rows.sumIn(acc, order, terms[0..k]));
                return;
            }
            v.* = sum;
        }
    }

    fn softmax(self: *Case, out: []f64, acc: c.Accum, order: g.Order, probs: ?[]const u8) bool {
        const n = self.n;
        for (0..16 * n) |row| {
            const pos = row / 8 % n;
            if (pos < self.start or (self.half and row < 8 * n)) {
                for (0..4) |j| out[row * 4 + j] = self.prev[row * 4 + j];
                if (probs) |bytes| for (0..128) |j| {
                    if (!std.math.isNan(c.read(.bf16, bytes, row * 128 + j))) return false;
                };
                continue;
            }
            const full = (pos + 1) / 4;
            const old_max: f64 = if (self.start == 0) -std.math.inf(f64) else self.prev[row * 4];
            var peak = old_max;
            var terms: [129]f64 = undefined;
            for (0..128) |j| {
                const key = self.start + j;
                const valid = key <= pos and (full <= 512 or key / 4 >= full or self.mask[pos * ((n + 3) / 4) + key / 4] != 0);
                terms[j] = if (valid) @as(f64, self.floats[row * 128 + j]) * (std.math.log2e / 16.0) else -std.math.inf(f64);
                if (terms[j] > peak) peak = terms[j];
            }
            for (0..128) |j| {
                terms[j] = @exp2(terms[j] - peak);
                if (probs) |bytes| {
                    if (!matches(c.read(.bf16, bytes, row * 128 + j), bf(terms[j]), 0)) return false;
                }
            }
            const rescale = if (peak > old_max) @exp2(old_max - peak) else 1.0;
            terms[128] = if (self.start == 0) 0 else self.prev[row * 4 + 1] * rescale;
            const denom = ct.rows.sumIn(acc, order, &terms);
            const alpha = if (self.start + 128 >= n) 1.0 / denom else 1.0;
            out[row * 4 ..][0..4].* = .{ peak, denom, alpha, alpha * rescale };
        }
        return true;
    }

    // Positions before the chunk are untouched; in a middle chunk those whose last keys it holds finish there.
    fn combine(self: *Case, out: []f64, acc: c.Accum, order: g.Order) void {
        const n = self.n;
        const middle = self.start + 128 < n;
        const y = if (middle) out[n * 4096 ..] else out;
        @memset(y, std.math.nan(f64));
        for (self.floats, 0..) |v, i| {
            const row = i / 256;
            const pos = row / 8 % n;
            if (middle) out[i] = self.running[i];
            if (pos < self.start or (self.half and row < 8 * n)) continue;
            const prev = self.prev[row * 4 ..][0..4];
            const old: f64 = if (self.start == 0) 0 else @as(f64, prev[3]) * self.running[i];
            if (middle and pos >= self.start + 128) {
                out[i] = old + v;
                continue;
            }
            const inv: f32 = 1.0 / prev[1];
            const x = if (middle) (old + v) * inv else ct.rows.sumIn(acc, order, &.{ @as(f64, prev[2]) * v, old });
            const head = row / (n * 8) * 8 + row % 8;
            const dst = pos * 16 + head;
            const gate: f64 = c.fromBf16(self.inputs[0][dst * 512 + 256 + i % 256]);
            y[dst * 256 + i % 256] = bf(bf(x) * bf(1.0 / (1.0 + @exp(-gate))));
        }
    }

    fn evaluate(self: *Case, out: []f64, acc: c.Accum, order: g.Order) void {
        switch (self.which) {
            .rotary => {
                for (0..32) |d| {
                    const freq = std.math.pow(f64, 1e7, -number(d) / 32);
                    for (0..self.n) |pos| {
                        const angle = number(pos) * freq;
                        out[pos * 64 + 2 * d] = @cos(angle);
                        out[pos * 64 + 2 * d + 1] = @sin(angle);
                    }
                }
            },
            .prepare, .index_vectors => self.vectorRows(out, acc, order),
            .select_groups => self.selection(out, acc, order),
            .tile_mma_score, .tile_mma_value => self.mma(out, acc, order),
            .softmax => _ = self.softmax(out, acc, order, null),
            .combine => self.combine(out, acc, order),
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        self.evaluate(want, .none, .sequential);
        // All stress products and sums are exact dyadics in FP32.
        for (mag, want) |*m, v| m.* = @abs(v);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.evaluate(out, acc, order);
    }

    pub fn bounds(self: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        // Stress references already include the BF16 store and sit away from midpoints.
        if (self.fill == .stress) switch (self.which) {
            .prepare, .index_vectors, .combine => @memset(allow, 0),
            else => {},
        };
    }

    fn matches(got: f64, want: f64, allowance: f64) bool {
        return c.classOf(got) == c.classOf(want) and (!std.math.isFinite(want) or @abs(got - want) <= allowance);
    }

    pub fn check(self: *Case, _: c.Gate) !?[]const u8 {
        const bytes = try self.rig.outputBytes();
        const want = try self.rig.gpu.gpa.alloc(f64, self.count());
        defer self.rig.gpu.gpa.free(want);
        if (self.which == .softmax) {
            if (!self.softmax(want, .none, .sequential, bytes[want.len * 4 ..])) return "incorrect masked BF16 exponential";
        } else self.evaluate(want, .none, .sequential);
        const middle = self.which == .combine and self.start + 128 < self.n;
        const half = want.len / 2;
        for (want, 0..) |v, i| {
            const got = if (!middle) c.read(self.kernel().spec.out, bytes, i) else if (i < half) c.read(.f32, bytes, i) else c.read(.bf16, bytes[half * 4 ..], i - half);
            const allowance: f64 = switch (self.which) {
                // BF16 store, FP32 frequency and angle, then sin/cos.
                .rotary => @abs(v) * 0x1p-8 + 0x1p-22 * (1 + number(i / 64) * std.math.pow(f64, 1e7, -number(i % 64 / 2) / 32)),
                // Four subtrees and a prior contribution, plus exp2 and reciprocal.
                .softmax => c.gamma(32, c.unit(.f32)) * @abs(v),
                else => 0,
            };
            if (!matches(got, v, allowance)) {
                if (!self.control) std.debug.print("{s} n={d} output {d}: got {e}, expected {e}\n", .{ self.name, self.n, i, got, v });
                return "attention output differs from the host reference";
            }
        }
        return null;
    }
};
