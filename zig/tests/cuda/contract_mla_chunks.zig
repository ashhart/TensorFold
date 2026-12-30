//! The mla image's chunk tiles under the contract: r16, its split form, the sink merge, and k16w (mla-k16w).
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const pages = @import("contract_glm_pages.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;

const lw = 512; // the latent: the values
const kw = 576; // q and key rows: the latent, then the 64 roped columns
const chunk = 512;
pub const att_scale: f32 = 0.07216878364870322; // 1 / sqrt(192), as fp32
const soft_why = "online softmax over 512-key chunks, then the chunk merge: no input makes its sums exact in fp32";

fn bf(h: u16) f64 {
    return c.fromBf16(h);
}

/// A key's 576 products, then a chunk's 512 keys and the merge's chunks.
fn attnDepth(s: c.Shape) usize {
    return kw + chunk + s.k / chunk + 1;
}

const chunk_shapes = [_]c.Shape{ .{ .rows = 8, .n = 32 * lw, .k = 2 * chunk }, .{ .rows = 4, .n = 64 * lw, .k = 2 * chunk }, .{ .rows = 64, .n = 32 * lw, .k = chunk } };
// and a few keys, where a bf16 weight's error stands clear of the scores'
const wp_shapes = chunk_shapes ++ [_]c.Shape{.{ .rows = 8, .n = 32 * lw, .k = 64 }};
// the sink merge: four chunks (a 2,048-key window, 32 heads) and one (64 heads), as Hy4-flash's two attention shapes
const sink_shapes = [_]c.Shape{ .{ .rows = 8, .n = 32 * lw, .k = 4 * chunk }, .{ .rows = 4, .n = 64 * lw, .k = chunk }, .{ .rows = 64, .n = 32 * lw, .k = 2 * chunk } };

/// A planted fault, each a control red at gate 3.
pub const Fault = enum {
    none,
    next_head, // tf_mla_chunks_r16 and its fp32-weight form: each head's queries are the next head's
    bf16_weights, // tf_mla_chunks_r16 where tf_mla_chunks_r16_wp is registered
    no_stride, // tf_mla_chunks_split_r16: a rank's page z read as chunk z, not z * world + rank
    part_short, // tf_mla_merge_part: one chunk short of a rank's chunks
    no_sink, // tf_mla_merge_sink: every head's sink left out (-inf)
    merge_lg, // tf_mla_merge_k16w: a row's chunks counted under lg - 1, so the merge drops some
};

fn name(split: bool, sink: bool, lg: ?c_int, fault: Fault, wp: bool) []const u8 {
    if (wp) return switch (fault) {
        .none => "cuda mla tf_mla_chunks_r16_wp (fp32 softmax weights, dense over a linear cache), with tf_glm_merge",
        .next_head => "control: mla tf_mla_chunks_r16_wp reads each head's queries from the next head",
        else => "control: mla tf_mla_chunks_r16 rounds the weights to bf16 where tf_mla_chunks_r16_wp keeps fp32",
    };
    if (lg) |v| return switch (fault) {
        .none => if (v == 0) "cuda mla tf_mla_chunks_k16w and tf_mla_merge_k16w, rows from 1,024 keys on wider chunks (lg 0)" else "cuda mla tf_mla_chunks_k16w and tf_mla_merge_k16w (16-key stages, two blocks an SM, 512-key chunks)",
        .next_head => "control: mla tf_mla_chunks_k16w reads each head's queries from the next head",
        else => "control: mla tf_mla_merge_k16w counts a row's chunks under a smaller lg than tf_mla_chunks_k16w",
    };
    return switch (fault) {
        .none => if (sink) "cuda mla tf_mla_chunks_r16 and tf_mla_merge_sink (each head's sink, a zero-value key, counted once)" else if (split) "cuda mla tf_mla_chunks_split_r16 and tf_mla_merge_part (a split cache's two halves), with tf_glm_merge" else "cuda mla tf_mla_chunks_r16 (576-wide q and keys, dense over a linear cache), with tf_glm_merge",
        .next_head => "control: mla tf_mla_chunks_r16 reads each head's queries from the next head",
        .no_stride => "control: mla tf_mla_chunks_split_r16 reads a rank's page z as chunk z",
        .part_short => "control: mla tf_mla_merge_part merges one chunk short of the rank's",
        .no_sink => "control: mla tf_mla_merge_sink leaves every head's sink out",
        .merge_lg, .bf16_weights => unreachable,
    };
}

/// tf_mla_chunks_r16 as cuda.mla.Mla.chunks calls it: rows x heads x 576 queries, keys 0..pos + r of a linear cache.
pub const Chunks = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    merge: cuda.Function,
    fault: Fault = .none,
    shape: c.Shape = undefined,
    q: []u16 = &.{},
    cache: []u16 = &.{},
    tol: []f64 = &.{},
    at: usize = 0,
    nch: usize = 0,
    heads: usize = 0,
    in: [3]u64 = @splat(0), // q, cache, the merge's counts (unread when dense)
    pos: u64 = 0,
    parts: [3]u64 = @splat(0),
    out: u64 = 0,
    split: ?[2]cuda.Function = null, // tf_mla_chunks_split_r16 and tf_mla_merge_part: the split form (splitRun)
    sink: ?cuda.Function = null, // tf_mla_merge_sink in place of `merge`, with `sinks`
    sinks: []f32 = &.{}, // a head's sink, -2 to 8: from a few percent of the merge's mass to most of it
    sinks_d: u64 = 0,
    halves: [2]u64 = @splat(0), // the split form's caches: each rank's chunks 2 j + rank as page j
    got: [3]u64 = @splat(0), // the split form's [2] merged partials: o, m, l
    wp: bool = false, // `f` is tf_mla_chunks_r16_wp: fp32 weights, so its bound has no bf16 one
    lg: ?c_int = null, // tf_mla_chunks_k16w and tf_mla_merge_k16w as `f` and `merge`, chunks widened under lg

    pub fn deinit(self: *Chunks) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Chunks) void {
        const a = self.rig.gpu.gpa;
        a.free(self.q);
        a.free(self.cache);
        a.free(self.tol);
        a.free(self.sinks);
        self.q = &.{};
        self.cache = &.{};
        self.tol = &.{};
        self.sinks = &.{};
    }

    pub fn kernel(self: *Chunks) g.Kernel {
        const served: []const c.Shape = if (self.sink != null) &sink_shapes else if (self.wp) &wp_shapes else &chunk_shapes;
        const s: c.Spec = .{ .name = name(self.split != null, self.sink != null, self.lg, self.fault, self.wp), .accum = .f32, .depth = attnDepth, .ops = 8, .out = .bf16, .served = served, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = soft_why } };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.fault != .none) .shapes else null };
    }

    const vt = g.hooks(Chunks);

    /// Queries and keys in [-1, 1); row r at position k - rows / 2 + r, so the rows straddle a chunk edge.
    pub fn prepare(self: *Chunks, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n % lw != 0 or shape.rows == 0 or shape.k == 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.heads = shape.n / lw;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.at = shape.k - @min(shape.k, shape.rows / 2);
        const span = self.at + shape.rows;
        self.nch = (span + chunk - 1) / chunk;
        self.q = try a.alloc(u16, shape.rows * self.heads * kw);
        self.cache = try a.alloc(u16, span * kw);
        for (self.q) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (self.wp) for (0..shape.rows * self.heads) |i| if (i % 2 == 1) @memset(self.q[i * kw ..][0..lw], 0); // scored by the roped columns alone
        for (self.cache) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) {
            self.q[3] = c.toBf16(std.math.nan(f32));
            self.q[kw + 540] = c.toBf16(std.math.nan(f32)); // head 1, a roped column
            self.cache[9] = c.toBf16(std.math.inf(f32));
            self.cache[2 * kw + 530] = c.toBf16(-std.math.inf(f32)); // key 2, a roped column: scores only
        }
        const p: i32 = @intCast(self.at);
        const cnt: i32 = 0;
        if (self.fault == .next_head) {
            const moved = try a.alloc(u16, self.q.len);
            defer a.free(moved);
            @memset(moved, 0);
            @memcpy(moved[0 .. moved.len - kw], self.q[kw..]);
            self.in[0] = try self.rig.input(std.mem.sliceAsBytes(moved));
        } else self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.cache));
        self.in[2] = try self.rig.input(std.mem.asBytes(&cnt));
        self.pos = try self.rig.input(std.mem.asBytes(&p));
        if (self.sink != null) {
            self.sinks = try a.alloc(f32, self.heads);
            for (self.sinks) |*v| v.* = -2 + 10 * rng.float(f32);
            const planted = try a.alloc(f32, self.heads);
            defer a.free(planted);
            for (planted, self.sinks) |*x, v| x.* = if (self.fault == .no_sink) -std.math.inf(f32) else v;
            self.sinks_d = try self.rig.input(std.mem.sliceAsBytes(planted));
        }
        const n = self.nch * shape.rows * self.heads;
        self.parts = .{ try self.rig.scratch(n * lw * 4), try self.rig.scratch(n * 4), try self.rig.scratch(n * 4) };
        self.out = try self.rig.output(shape.rows * self.heads * lw * 2);
        if (self.split != null) try splitPrepare(self);
        return true;
    }

    pub fn run(self: *Chunks) !void {
        if (self.split) |f| return splitRun(self, f[0], f[1]);
        if (self.lg) |lg| return wideRun(self, lg);
        const rows: i64 = @intCast(self.shape.rows);
        const heads: i64 = @intCast(self.heads);
        const smem = cuda.mla.chunksSmem(cuda.mla.heads_tile);
        var a: cuda.Args = .{};
        inline for (.{ self.in[0], self.in[1], self.pos, @as(u64, 0), @as(u64, 0), self.parts[0], self.parts[1], self.parts[2], rows, heads, @as(i64, 0), att_scale, @as(c_int, 0), @as(u64, 0), @as(i64, 0) }) |v| a.add(v);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.heads + 15) / 16), .z = @intCast(self.nch) }, .block = .{ .x = 256 }, .shared = smem }, self.rig.s, &a);
        if (self.sink) |f| {
            var k: cuda.Args = .{};
            inline for (.{ self.parts[0], self.parts[1], self.parts[2], self.sinks_d, self.out, rows, heads, @as(c_int, @intCast(self.nch)) }) |v| k.add(v);
            try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(self.heads) }, .block = .{ .x = 128 } }, self.rig.s, &k);
            return self.rig.s.synchronize();
        }
        var m: cuda.Args = .{};
        inline for (.{ self.parts[0], self.parts[1], self.parts[2], self.out, self.in[2], rows, heads, @as(c_int, @intCast(self.nch)), @as(c_int, 0) }) |v| m.add(v);
        try cuda.launch.launch(self.merge, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(self.heads) }, .block = .{ .x = 128 } }, self.rig.s, &m);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Chunks) usize {
        return self.shape.rows * self.heads * lw;
    }

    /// Row r, head h: softmax(q . k scale) . v over keys 0..at + r and any sink, sums in `acc` (null: f64), into `o`.
    fn attend(self: *Chunks, r: usize, h: usize, acc: ?c.Accum, order: g.Order, o: []f64, tol: ?[]f64) !void {
        const a = self.rig.gpu.gpa;
        const n = self.at + r + 1;
        const s = try a.alloc(f64, 3 * n);
        defer a.free(s);
        const ds = s[n .. 2 * n];
        const p = s[2 * n ..];
        var terms: [kw]f64 = undefined;
        var most = -std.math.inf(f64);
        const sc: f64 = att_scale;
        for (0..n) |i| {
            var abs: f64 = 0;
            for (&terms, 0..) |*x, d| {
                x.* = bf(self.q[(r * self.heads + h) * kw + d]) * bf(self.cache[i * kw + d]);
                abs += @abs(x.*);
            }
            s[i] = (if (acc) |k| pages.sumIn(k, order, &terms) else pages.sumIn(.none, .sequential, &terms)) * sc;
            ds[i] = abs * sc * (kw + 8) * 0x1p-24;
            most = pages.maxNan(most, s[i]);
        }
        const sink: ?f64 = if (self.sinks.len > 0) self.sinks[h] else null;
        if (sink) |v| most = pages.maxNan(most, v);
        for (p, s[0..n]) |*x, v| x.* = @exp(v - most);
        const keys = if (acc) |k| pages.sumIn(k, order, p) else pages.sumIn(.none, .sequential, p);
        const l = if (sink) |v| keys + @exp(v - most) else keys;
        const pe: f64 = if (self.wp) 0x1p-21 + 3 * 0x1p-24 * @as(f64, @floatFromInt(n)) else 0x1p-8; // p: bf16, or its exp and three fp32 sums
        const col = try a.alloc(f64, n);
        defer a.free(col);
        for (o, 0..) |*od, d| {
            var spread: f64 = 0;
            for (col, p, 0..) |*x, w, i| {
                const v = bf(self.cache[i * kw + d]);
                x.* = w * v;
                spread += w * @abs(v) * (pe + ds[i]);
            }
            od.* = (if (acc) |k| pages.sumIn(k, order, col) else pages.sumIn(.none, .sequential, col)) / l;
            if (tol) |t| t[d] = @abs(od.*) * 0x1p-8 + spread / l + 1e-30;
        }
    }

    /// float64 o = sum p v / sum p, p = exp(s - max); bound: bf16 out and p (2^-8 each), 584 2^-24 scale sum |q k|.
    pub fn reference(self: *Chunks, want: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        a.free(self.tol);
        self.tol = try a.alloc(f64, want.len);
        for (0..self.shape.rows) |r| for (0..self.heads) |h| {
            const at = (r * self.heads + h) * lw;
            try self.attend(r, h, null, .sequential, want[at..][0..lw], self.tol[at..][0..lw]);
        };
        for (mag, want) |*m, w| m.* = @abs(w);
    }

    pub fn bounds(self: *Chunks, _: []const f64, _: []const f64, allow: []f64) !void {
        for (allow, self.tol) |*l, t| l.* = if (std.math.isFinite(t)) t else std.math.floatMax(f64);
    }

    pub fn simulate(self: *Chunks, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (0..self.shape.rows) |r| for (0..self.heads) |h| {
            const at = (r * self.heads + h) * lw;
            try self.attend(r, h, acc, order, out[at..][0..lw], null);
            for (out[at..][0..lw]) |*v| v.* = bf(c.toBf16(@floatCast(v.*)));
        };
    }
};

/// Chunks' 16-key form: tf_mla_chunks_k16w, then tf_mla_merge_k16w over each row's own chunks, as served.
fn wideRun(self: *Chunks, lg: c_int) !void {
    const rows: i64 = @intCast(self.shape.rows);
    const heads: i64 = @intCast(self.heads);
    var a: cuda.Args = .{};
    inline for (.{ self.in[0], self.in[1], self.pos, self.parts[0], self.parts[1], self.parts[2], rows, heads, att_scale, lg }) |v| a.add(v);
    try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.heads + 15) / 16), .z = @intCast(self.nch) }, .block = .{ .x = 256 }, .shared = cuda.mla.occSmem() }, self.rig.s, &a);
    const mlg: c_int = if (self.fault == .merge_lg) lg - 1 else lg;
    var m: cuda.Args = .{};
    inline for (.{ self.parts[0], self.parts[1], self.parts[2], self.out, rows, heads, self.pos, mlg }) |v| m.add(v);
    try cuda.launch.launch(self.merge, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(self.heads), .z = lw / 128 }, .block = .{ .x = 32 } }, self.rig.s, &m);
    try self.rig.s.synchronize();
}

/// Chunks' split form: each half of a split cache by tf_mla_chunks_split_r16 and tf_mla_merge_part, as served.
fn splitPrepare(self: *Chunks) !void {
    const a = self.rig.gpu.gpa;
    const span = self.at + self.shape.rows;
    for (0..2) |w| {
        const n_pages = (self.nch + 1 - w) / 2 + 1;
        const host = try a.alloc(u16, n_pages * chunk * kw);
        defer a.free(host);
        @memset(host, 0);
        var j: usize = 0;
        while (2 * j + w < self.nch) : (j += 1) {
            const first = (2 * j + w) * chunk;
            const n: usize = @min(chunk, span - first); // @min with the comptime 512 is a u10: n * kw would wrap
            @memcpy(host[j * chunk * kw ..][0 .. n * kw], self.cache[first * kw ..][0 .. n * kw]);
        }
        self.halves[w] = try self.rig.input(std.mem.sliceAsBytes(host));
    }
    const n = self.shape.rows * self.heads;
    self.got = .{ try self.rig.scratch(2 * n * lw * 4), try self.rig.scratch(2 * n * 4), try self.rig.scratch(2 * n * 4) };
}

fn splitRun(self: *Chunks, split: cuda.Function, part: cuda.Function) !void {
    const rows: i64 = @intCast(self.shape.rows);
    const heads: i64 = @intCast(self.heads);
    const n: u64 = @intCast(self.shape.rows * self.heads);
    const smem = cuda.mla.chunksSmem(cuda.mla.heads_tile);
    const world: c_int = if (self.fault == .no_stride) 1 else 2;
    for (0..2) |w| {
        const nloc = (self.nch + 1 - w) / 2;
        if (nloc > 0) {
            var a: cuda.Args = .{};
            const rank: c_int = if (self.fault == .no_stride) 0 else @intCast(w);
            inline for (.{ self.in[0], self.halves[w], self.pos, self.parts[0], self.parts[1], self.parts[2], rows, heads, att_scale, world, rank }) |v| a.add(v);
            try cuda.launch.launch(split, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast((self.heads + 15) / 16), .z = @intCast(nloc) }, .block = .{ .x = 256 }, .shared = smem }, self.rig.s, &a);
        }
        const merged: usize = if (self.fault == .part_short) nloc -| 1 else nloc;
        var m: cuda.Args = .{};
        inline for (.{ self.parts[0], self.parts[1], self.parts[2], self.got[0] + w * n * lw * 4, self.got[1] + w * n * 4, self.got[2] + w * n * 4, rows, heads, @as(c_int, @intCast(merged)) }) |v| m.add(v);
        try cuda.launch.launch(part, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(self.heads) }, .block = .{ .x = 128 } }, self.rig.s, &m);
    }
    var m: cuda.Args = .{};
    inline for (.{ self.got[0], self.got[1], self.got[2], self.out, self.in[2], rows, heads, @as(c_int, 2), @as(c_int, 0) }) |v| m.add(v);
    try cuda.launch.launch(self.merge, .{ .grid = .{ .x = @intCast(self.shape.rows), .y = @intCast(self.heads) }, .block = .{ .x = 128 } }, self.rig.s, &m);
    try self.rig.s.synchronize();
}

/// The four registrations and their six controls, in this order.
pub const forms = [_]struct { split: bool, fault: Fault, sink: bool = false, wp: bool = false }{ .{ .split = false, .fault = .none }, .{ .split = true, .fault = .none }, .{ .split = false, .fault = .next_head }, .{ .split = true, .fault = .no_stride }, .{ .split = true, .fault = .part_short }, .{ .split = false, .fault = .none, .sink = true }, .{ .split = false, .fault = .no_sink, .sink = true }, .{ .split = false, .fault = .none, .wp = true }, .{ .split = false, .fault = .next_head, .wp = true }, .{ .split = false, .fault = .bf16_weights, .wp = true } };
