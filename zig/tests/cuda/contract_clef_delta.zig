//! Clef-2 Gated DeltaNet, including padding and history at 64-token boundaries.
const std = @import("std");
const cuda = @import("cuda");
const check_gpu = @import("check.zig");
const contract = @import("core").contract;
const c = contract.spec;
const g = contract.gates;
const h = @import("contract_clef_common.zig");
const bf = h.bf;
const heads = 32;
const chunk = 64;
const dim = 128;
const rows = heads * chunk;
const cells = rows * dim;
const pairs = rows * chunk;
const states = heads * dim * dim;

fn lengths(comptime k: usize) [7]c.Shape {
    var list: [7]c.Shape = undefined;
    for ([_]usize{ 64, 1, 3, 63, 65, 127, 128 }, 0..) |n, i|
        list[i] = .{ .rows = n, .n = heads, .k = k };
    return list;
}
const scans = lengths(chunk);
const normalized = lengths(dim);
const fixed = [_]c.Shape{.{ .rows = chunk, .n = heads, .k = dim }};
fn depth(shape: c.Shape) usize {
    return if (shape.k == chunk) 12 else 8;
}

pub const Case = struct {
    pub const Which = enum { decay, prepare, triangular, cast_read, correct, accumulate, finish };
    rig: h.Rig,
    arena: std.heap.ArenaAllocator,
    which: Which,
    control: bool,
    f: cuda.Function,
    n: usize = 0,
    start: usize = 0,
    host: [4][]f32 = undefined,
    src: [4]u64 = @splat(0),
    dst: [7]u64 = @splat(0),

    pub fn init(gpu: check_gpu.Gpu, stream: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const symbol = switch (which) {
            inline else => |w| contract.registry.clefSymbol("delta." ++ @tagName(w)),
        };
        return .{ .rig = .{ .gpu = gpu, .s = stream }, .arena = .init(gpu.gpa), .which = which, .control = control, .f = try module.function(symbol) };
    }
    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = h.hooks(Case);
    pub fn kernel(self: *Case) g.Kernel {
        const name: []const u8 = switch (self.which) {
            inline else => |w| if (self.control) "control clef_cuda delta." ++ @tagName(w) else "clef_cuda delta." ++ @tagName(w),
        };
        const reduction = self.which != .cast_read and self.which != .triangular;
        return .{
            .spec = .{
                .name = name,
                .accum = if (reduction) .f32 else .none,
                .depth = depth,
                .out = switch (self.which) {
                    .finish, .correct, .cast_read => .bf16,
                    else => .f32,
                },
                .served = switch (self.which) {
                    .decay => &scans,
                    .prepare, .finish => &normalized,
                    else => &fixed,
                },
                .in_place = switch (self.which) {
                    .triangular, .correct, .accumulate, .finish => true,
                    else => false,
                },
                .nan = .{ .stated = "each output class matches its scalar formula, including padding and in-place outputs" },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    fn input(self: *Case, slot: usize, len: usize, wide: bool, rng: std.Random) ![]f32 {
        const x = try self.arena.allocator().alloc(f32, len);
        self.host[slot] = x;
        for (x) |*v| v.* = if (wide) rng.float(f32) * 2 - 1 else @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -8, 8))) / 8;
        return x;
    }

    fn upload(self: *Case, slot: usize, wide: bool) !void {
        const x = self.host[slot];
        if (wide) {
            self.src[slot] = try self.rig.input(std.mem.sliceAsBytes(x));
        } else {
            const bits = try self.arena.allocator().alloc(u16, x.len);
            for (bits, x) |*b, v| b.* = c.toBf16(v);
            self.src[slot] = try self.rig.input(std.mem.sliceAsBytes(bits));
        }
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.n = shape.rows;
        self.start = (self.n - 1) / chunk * chunk;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n = self.n;
        const bad = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
        switch (self.which) {
            .decay => {
                const x = try self.input(0, n * heads, false, rng);
                const bias = try self.input(1, heads, false, rng);
                const rate = try self.input(2, heads, false, rng);
                if (fill == .stress) {
                    @memset(x, 32);
                    x[0] = 65536;
                    @memset(bias, 0);
                    @memset(rate, 0);
                }
                if (fill == .nonfinite) @memcpy(x[0..3], &bad);
                for (0..3) |j| try self.upload(j, false);
                self.dst[0] = try self.rig.output(rows * 4);
            },
            .prepare => {
                const x = try self.input(0, n * 8192, false, rng);
                const kernel_weights = try self.input(1, 8192 * 4, false, rng);
                const b = try self.input(2, n * heads, false, rng);
                const cum = try self.input(3, rows, true, rng);
                if (fill == .stress) {
                    for (x, 0..) |*v, i| v.* = if (i % dim == 0) 2048 else 8;
                    for (kernel_weights, 0..) |*v, i| v.* = if (i % 4 == 3) 1 else 0;
                    @memset(b, 0);
                    @memset(cum, 0);
                }
                if (fill == .nonfinite) for (bad, 0..) |v, i| {
                    x[i * dim] = v;
                    x[4096 + i * dim] = v;
                };
                for (0..4) |j| try self.upload(j, j == 3);
                // The FP32 faded key is first so gate 4 observes its norm before BF16 storage.
                self.dst[6] = try self.rig.output(cells * 4);
                self.dst[5] = try self.rig.output(cells * 4);
                for (0..5) |j| self.dst[j] = try self.rig.output(cells * 2);
            },
            .triangular => {
                const x = try self.input(0, pairs, false, rng);
                _ = try self.input(1, pairs, false, rng);
                _ = try self.input(2, rows, true, rng);
                if (fill == .nonfinite) @memcpy(x[0..3], &bad);
                for (0..3) |j| try self.upload(j, j == 2);
                self.dst[0] = try self.rig.output(pairs * 4);
                self.dst[1] = try self.rig.output(pairs * 2);
                for (2..4) |j| self.dst[j] = try self.rig.output(2 * heads * 8);
                for (4..6) |j| self.dst[j] = try self.rig.scratch(cells * 4);
            },
            .cast_read, .correct, .accumulate => {
                const len: usize = if (self.which == .accumulate) states else cells;
                const x = try self.input(0, len + 1, true, rng);
                if (fill == .nonfinite) @memcpy(x[0..3], &bad);
                if (fill == .stress) @memset(x, 65535);
                try self.upload(0, true);
                if (self.which != .cast_read) {
                    const change = try self.input(1, len, false, rng);
                    if (fill == .stress) @memset(change, if (self.which == .correct) @as(f32, 65536) else -65536);
                    try self.upload(1, false);
                }
                if (self.which == .accumulate) {
                    const cum = try self.input(2, rows, true, rng);
                    if (fill == .stress) @memset(cum, 0);
                    try self.upload(2, true);
                    self.dst[1] = try self.rig.output(len * 4);
                }
                self.dst[0] = try self.rig.output(len * 2);
            },
            .finish => {
                const past = try self.input(0, cells, false, rng);
                const cur = try self.input(1, cells, false, rng);
                const z = try self.input(2, n * heads * dim, false, rng);
                const scale = try self.input(3, dim, false, rng);
                if (fill == .stress) {
                    for (past, 0..) |*v, i| v.* = if (i % dim == 0) 258 else 1;
                    @memset(cur, 0);
                    @memset(z, 0);
                    @memset(scale, 1);
                }
                if (fill == .nonfinite) for (bad, 0..) |v, i| {
                    past[i * dim] = v;
                };
                for (0..4) |j| try self.upload(j, false);
                self.dst[0] = try self.rig.output(z.len * 2);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const x = self.src;
        const y = self.dst;
        const r = &self.rig;
        const start: i32 = @intCast(self.start);
        const n: i32 = @intCast(self.n);
        const ctl = self.control;
        switch (self.which) {
            .decay => try h.launch(r, self.f, heads, 1, chunk, .{ x[0], x[1], if (ctl) x[1] else x[2], y[0], start, n }),
            .prepare => try h.launch(r, self.f, cells / 512, 1, 128, .{ x[0], x[1], x[2], x[3], y[0], y[1], y[2], if (ctl) y[4] else y[3], if (ctl) y[3] else y[4], y[5], y[6], start, n }),
            .triangular => {
                try h.copy(r, y[1], x[1], pairs * 2);
                try h.launch(r, self.f, pairs / 256, 1, 256, .{ x[0], y[1], x[2], y[0], if (ctl) y[5] else y[4], if (ctl) y[4] else y[5], y[2], y[3] });
            },
            .cast_read => try h.launch(r, self.f, cells / 256, 1, 256, .{ if (ctl) x[0] + 4 else x[0], y[0] }),
            .correct => {
                if (ctl) try r.zero(y[0], cells * 2) else try h.copy(r, y[0], x[1], cells * 2);
                try h.launch(r, self.f, cells / 256, 1, 256, .{ x[0], y[0] });
            },
            .accumulate => {
                if (ctl) try r.zero(y[1], states * 4) else try h.copy(r, y[1], x[0], states * 4);
                try h.launch(r, self.f, states / 256, 1, 256, .{ y[1], y[0], x[1], x[2] });
            },
            .finish => {
                try h.copy(r, y[0], x[2], self.n * heads * dim * 2);
                try h.launch(r, self.f, cells / 512, 1, 128, .{ x[0], if (ctl) x[0] else x[1], y[0], x[3], start, n });
            },
        }
    }

    fn near(got: f64, want: f64, allowance: f64) bool {
        return c.classOf(got) == c.classOf(want) and (!std.math.isFinite(want) or @abs(got - want) <= allowance);
    }

    // The dyadic 4-tap inputs have exact FP32 sums. Keep both BF16 stores.
    fn conv(self: *const Case, t: usize, col: usize) f64 {
        if (t >= self.n) return 0;
        var sum: f64 = 0;
        for (0..4) |tap| {
            if (t + tap >= 3) sum += @as(f64, self.host[0][(t + tap - 3) * 8192 + col]) * self.host[1][col * 4 + tap];
        }
        const u = bf(sum);
        return bf(u / (1 + @exp(-u)));
    }

    fn checkPrepare(self: *const Case, out: []const u8) ?[]const u8 {
        const cum = self.host[3];
        for (0..rows) |row| {
            const head = row / chunk;
            const t = self.start + row % chunk;
            const beta = if (t < self.n) bf(1 / (1 + @exp(-@as(f64, self.host[2][t * heads + head])))) else 0;
            var q: [dim]f64 = undefined;
            var k: [dim]f64 = undefined;
            var qq: f64 = 0;
            var kk: f64 = 0;
            for (0..dim) |j| {
                const col = head / 2 * dim + j;
                q[j] = self.conv(t, col);
                k[j] = self.conv(t, col + 2048);
                qq += q[j] * q[j];
                kk += k[j] * k[j];
            }
            const left = @exp(@as(f64, cum[row]));
            const right = @exp(@as(f64, cum[(head + 1) * chunk - 1]) - cum[row]);
            for (0..dim) |j| {
                const i = row * dim + j;
                const query = q[j] / @sqrt((qq + 1e-6) * dim);
                const key = k[j] / @sqrt(kk + 1e-6);
                const faded = key * beta * left;
                const vb = self.conv(t, 4096 + head * dim + j) * beta;
                // Eight adds along a square-sum path, rsqrt, exp and at most three products.
                if (!near(c.read(.f32, out, i), faded, @abs(faded) * 2e-6)) return "faded key";
                if (!near(c.read(.f32, out, cells + i), vb, 0)) return "scaled value";
                for ([_]f64{ query, key, key * beta, query * left, key * right }, 0..) |v, p| {
                    const got = c.read(.bf16, out[8 * cells ..], p * cells + i);
                    if (!near(got, v, @abs(v) * (c.unit(.bf16) + 2e-6))) return "Q/K tile";
                }
            }
        }
        return null;
    }

    fn checkFinish(self: *const Case, out: []const u8) ?[]const u8 {
        const z = self.host[2];
        const first = self.start * heads * dim;
        for (z[0..first], 0..) |v, i| if (c.read(.bf16, out, i) != v) return "earlier chunk overwritten";
        for (0..heads) |head| {
            for (self.start..self.n) |t| {
                const row = head * chunk + t - self.start;
                var y: [dim]f64 = undefined;
                var sum: f64 = 0;
                for (&y, 0..) |*v, j| {
                    const i = row * dim + j;
                    v.* = bf(@as(f64, self.host[0][i]) + self.host[1][i]);
                    sum += v.* * v.*;
                }
                const inv = 1 / @sqrt(sum / dim + 1e-6);
                for (y, 0..) |v, j| {
                    const i = (t * heads + head) * dim + j;
                    const got = c.read(.bf16, out, i);
                    const gate = 1 / (1 + @exp(-@as(f64, z[i])));
                    // Bracket rsqrtf across possible BF16 midpoints before the weight multiply.
                    for ([_]f64{ 1 - 3e-7, 1 + 3e-7 }) |edge| {
                        const want = bf(bf(v * inv * edge) * self.host[3][j]) * gate;
                        if (near(got, want, @abs(want) * (c.unit(.bf16) + 4e-7))) break;
                    } else return "RMS gate";
                }
            }
        }
        return null;
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        const x = self.host[0];
        switch (self.which) {
            .decay => for (0..heads) |head| {
                var prefix: f64 = 0;
                for (0..chunk) |j| {
                    const t = self.start + j;
                    if (t < self.n) {
                        const u = @as(f64, x[t * heads + head]) + self.host[1][head];
                        const plus = if (u > 20) u else @log(1 + @exp(u));
                        prefix -= @exp(@as(f64, self.host[2][head])) * plus;
                    }
                    if (!near(c.read(.f32, out, head * chunk + j), prefix, @abs(prefix) * 2e-6)) return "decay prefix";
                }
            },
            .prepare => return self.checkPrepare(out),
            .triangular => {
                const cum = self.host[2];
                for (x, 0..) |v, i| {
                    const row = i / chunk;
                    const col = i % chunk;
                    const scale = if (col <= row % chunk) @exp(@as(f64, cum[row]) - cum[row / chunk * chunk + col]) else 0;
                    const system = v * scale;
                    const local = self.host[1][i] * scale;
                    if (!near(c.read(.f32, out, i), system, @abs(system) * 4e-7)) return "triangular system";
                    if (!near(c.read(.bf16, out[4 * pairs ..], i), local, @abs(local) * (c.unit(.bf16) + 4e-7))) return "local tile";
                }
                const table = out[6 * pairs ..];
                for (0..2 * heads) |i| {
                    const lhs = self.dst[0] + (i % heads) * chunk * chunk * 4;
                    const rhs = (if (i < heads) self.dst[4] else self.dst[5]) + (i % heads) * chunk * dim * 4;
                    if (std.mem.readInt(u64, table[i * 8 ..][0..8], .little) != lhs) return "TRSM factor pointer";
                    if (std.mem.readInt(u64, table[(2 * heads + i) * 8 ..][0..8], .little) != rhs) return "TRSM RHS pointer";
                }
            },
            .cast_read, .correct => for (0..cells) |i| {
                const update: f64 = if (self.which == .correct) self.host[1][i] else 0;
                if (!near(c.read(.bf16, out, i), bf(x[i] - update), 0)) return "BF16 conversion";
            },
            .accumulate => for (0..states) |i| {
                const factor = @exp(@as(f64, self.host[2][(i / (dim * dim) + 1) * chunk - 1]));
                const prev = x[i] * factor;
                const change = self.host[1][i];
                const got = c.read(.f32, out, i);
                if (!near(got, prev + change, (@abs(prev) + @abs(change)) * 5e-7)) return "FP32 recurrence";
                if (!near(c.read(.bf16, out[4 * states ..], i), bf(got), 0)) return "state mirror";
            },
            .finish => return self.checkFinish(out),
        }
        return null;
    }

    // Gate 4 reads the first head's scan or first output row. The shape gate checks all outputs.
    pub fn count(self: *Case) usize {
        return if (self.which == .decay) chunk else dim;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        try self.simulate(.none, .sequential, want);
    }

    pub fn bounds(self: *Case, want: []const f64, _: []const f64, allow: []f64) !void {
        for (want, allow) |v, *limit| limit.* = if (self.which == .prepare) @abs(v) * 2e-6 else 0x1p-133;
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const sumIn = contract.rows.sumIn;
        var terms: [dim]f64 = @splat(0);
        const x = self.host[0];
        switch (self.which) {
            .decay => {
                // Zero bias and log rate, all valid inputs in the linear softplus branch.
                for (0..self.n) |i| terms[i] = -x[i * heads];
                for (out, 0..) |*v, i| v.* = sumIn(acc, order, terms[0 .. i + 1]);
            },
            .correct, .accumulate => for (out, 0..) |*v, i| {
                const change = self.host[1][i];
                const sum = sumIn(acc, order, &.{ x[i], if (self.which == .correct) -change else change });
                v.* = if (self.which == .correct) bf(sum) else sum;
            },
            .prepare, .finish => {
                // One large square and 127 small ones. FP32 exactly sums the integers.
                var values: [dim]f64 = undefined;
                for (&values, 0..) |*v, i| {
                    v.* = if (self.which == .prepare) self.conv(0, 2048 + i) else bf(x[i] + self.host[1][i]);
                    terms[i] = v.* * v.*;
                }
                const sum = sumIn(acc, order, &terms);
                for (out, values) |*v, y| {
                    v.* = if (self.which == .prepare) 0.5 * y / @sqrt(sum + 1e-6) else bf(0.5 * bf(y / @sqrt(sum / dim + 1e-6)));
                }
            },
            .cast_read, .triangular => unreachable,
        }
    }
};
