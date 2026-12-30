//! TF_GLM_KV4's kernels that read stored rows and keys, under the contract: the bf16 kernels' bits over their values.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_glm_kvt_ref.zig");
const tiles = @import("contract_mla_chunks.zig");
const index = @import("contract_glm_index.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const mla = cuda.mla;
const latent = glm.latent;
const lw = ref.latent;
const kw = ref.row;
const chunk = 512;

/// The images' kernels, one copy for every registration.
pub const Kernels = struct {
    kvt: *const glm.kvt.Kernels,
    glue: *const glm.glue.Kernels,
    mla: mla.Mla,
    index: glm.index.Kernels,

    fn set(k: *const Kernels) glm.glue.Set {
        return .{ .glue = k.glue, .mla = &k.mla, .kvt = k.kvt };
    }
};

/// tf_glm_kvt_chunks_r16, _r24 or _near_r16, and the three with fp32 softmax weights.
pub const Form = struct { kind: enum { r16, r24, near }, fp32_weights: bool };
pub const Fault = enum { none, word, next_head, late, bf16_weights };

/// Stored rows' attention, merged: 16 rows or more see every key before them, fewer read lists of them out of order.
pub const Attend = struct {
    rig: rig_.Rig,
    k: *const Kernels,
    form: Form,
    fault: Fault = .none,
    fp64: tiles.Chunks, // float64's side: the queries, and the bf16 rows the stored ones read back as
    lists: bool = false,
    nch: usize = 0,
    w: usize = 0, // a list's room
    q: [2]u64 = @splat(0), // the queries, and the fault's
    cache: u64 = 0,
    plain: u64 = 0,
    pos: u64 = 0,
    counts: u64 = 0,
    tokens: [2]u64 = @splat(0), // the lists, and the fault's
    parts: mla.Partials = undefined,
    out: u64 = 0,

    const vt = g.hooks(Attend);
    const why = "online softmax over 512-key chunks, then the chunk merge: no input makes its sums exact in fp32";

    fn depth(s: c.Shape) usize {
        return kw + chunk + s.k / chunk + 1;
    }

    fn served(f: Form) []const c.Shape {
        return switch (f.kind) {
            .r16 => &.{ .{ .rows = 8, .n = 16 * lw, .k = 2 * chunk }, .{ .rows = 1, .n = 22 * lw, .k = 2 * chunk }, .{ .rows = 32, .n = 16 * lw, .k = chunk }, .{ .rows = 4, .n = 21 * lw, .k = 64 } },
            .r24 => &.{ .{ .rows = 8, .n = 22 * lw, .k = 2 * chunk }, .{ .rows = 32, .n = 21 * lw, .k = chunk }, .{ .rows = 7, .n = 22 * lw, .k = 64 } },
            .near => &.{ .{ .rows = 8, .n = 22 * lw, .k = 60 }, .{ .rows = 1, .n = 21 * lw, .k = 63 }, .{ .rows = 4, .n = 22 * lw, .k = 3 } },
        };
    }

    pub fn init(rig: rig_.Rig, k: *const Kernels, form: Form, fault: Fault) Attend {
        return .{ .rig = rig, .k = k, .form = form, .fault = fault, .fp64 = .{ .rig = rig, .f = undefined, .merge = undefined, .wp = form.fp32_weights } };
    }

    pub fn kernel(self: *Attend) g.Kernel {
        const wp = self.form.fp32_weights;
        const name = switch (self.form.kind) {
            .r16 => if (wp) "cuda glm tf_glm_kvt_chunks_r16_wp over 4.5-bit rows (fp32 softmax weights), with tf_glm_merge" else "cuda glm tf_glm_kvt_chunks_r16 over 4.5-bit rows, with tf_glm_merge",
            .r24 => if (wp) "cuda glm tf_glm_kvt_chunks_r24_wp over 4.5-bit rows (fp32 softmax weights, 17 to 24 heads a block), with tf_glm_merge" else "cuda glm tf_glm_kvt_chunks_r24 over 4.5-bit rows (17 to 24 heads a block), with tf_glm_merge",
            .near => if (wp) "cuda glm tf_glm_kvt_near_r16_wp over lists of 64 bf16 rows at most (fp32 softmax weights), with tf_glm_merge" else "cuda glm tf_glm_kvt_near_r16 over lists of 64 bf16 rows at most, with tf_glm_merge",
        };
        const planted = switch (self.fault) {
            .none => name,
            .word => "control: GLM kvt chunks_r16 reads rows with a changed word",
            .next_head => "control: GLM kvt chunks_r24 reads each head's queries from the next head",
            .late => "control: GLM kvt near_r16 reads its keys a row late",
            .bf16_weights => switch (self.form.kind) {
                .r16 => "control: GLM kvt chunks_r16 rounds the weights to bf16 where chunks_r16_wp keeps fp32",
                .r24 => "control: GLM kvt chunks_r24 rounds the weights to bf16 where chunks_r24_wp keeps fp32",
                .near => "control: GLM kvt near_r16 rounds the weights to bf16 where near_r16_wp keeps fp32",
            },
        };
        return .{ .spec = .{ .name = planted, .accum = .f32, .depth = depth, .ops = 8, .out = .bf16, .served = served(self.form), .replaces = if (wp) "tf_mla_chunks_r16_wp over the same values in bf16" else "tf_mla_chunks_r16 over the same values in bf16", .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = why } }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }

    fn free(self: *Attend) void {
        const a = self.rig.gpu.gpa;
        a.free(self.fp64.q);
        a.free(self.fp64.cache);
        self.fp64.q = &.{};
        self.fp64.cache = &.{};
    }

    pub fn deinit(self: *Attend) void {
        self.fp64.deinit(); // frees both
        self.rig.deinit();
    }

    /// Queries in [-1, 1); rows of random words, codes and scales near 1 / 125; row r at position k - rows / 2 + r.
    pub fn prepare(self: *Attend, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.n == 0 or shape.n % lw != 0 or shape.rows == 0 or shape.k == 0) return false;
        const near = self.form.kind == .near;
        const x = &self.fp64;
        self.free();
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const tmp = arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        x.shape = shape;
        x.heads = shape.n / lw;
        x.at = shape.k - @min(shape.k, rows / 2);
        const span = x.at + rows;
        if (near and span > glm.kvt_ranks.reach) return false;
        x.nch = (span + chunk - 1) / chunk;
        self.nch = x.nch;
        self.lists = near or rows < 16;
        self.w = if (near) glm.kvt_ranks.reach else self.nch * chunk;

        x.q = try a.alloc(u16, rows * x.heads * kw);
        for (x.q) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        // the odd heads score by the roped columns alone, where a rounded weight stands clear
        if (self.form.fp32_weights) for (0..rows * x.heads) |i| if (i % 2 == 1) @memset(x.q[i * kw ..][0..lw], 0);
        if (fill == .nonfinite) x.q[3] = c.toBf16(std.math.nan(f32));
        if (fill == .nonfinite and x.heads > 1) x.q[kw + 540] = c.toBf16(std.math.nan(f32)); // head 1, a roped column

        x.cache = try a.alloc(u16, span * kw);
        const stored = try tmp.alloc(u8, (span + 1) * ref.row_bytes); // and a row past them, which only a control reads
        const plain = try tmp.alloc(u16, (span + 1) * kw);
        rng.bytes(stored);
        for (plain) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        const place = try tmp.alloc(i32, span); // where each key lies
        for (place, 0..) |*p, i| p.* = @intCast(i);
        if (self.lists) rng.shuffle(i32, place);
        for (place, 0..) |p, i| {
            const own = plain[@as(usize, @intCast(p)) * kw ..][0..kw];
            const last = fill == .nonfinite and i == span - 1; // seen by the last row alone
            if (near) {
                if (last) own[9] = c.toBf16(std.math.inf(f32));
            } else {
                const row = stored[@as(usize, @intCast(p)) * ref.row_bytes ..][0..ref.row_bytes];
                const scales = [2]f32{ if (last) std.math.nan(f32) else (1 + rng.float(f32)) / 250, 0x1p-7 }; // a row that holds no number: Unit's and Fit's
                row[ref.at_scale..].* = std.mem.toBytes(scales);
                try ref.readBack(row, own);
            }
            @memcpy(x.cache[i * kw ..][0..kw], own);
        }
        if (self.fault == .word) for (0..span) |i| {
            stored[i * ref.row_bytes + 11] ^= 4;
        };

        self.q[0] = try self.rig.input(std.mem.sliceAsBytes(x.q));
        if (self.fault == .next_head) {
            const moved = try tmp.alloc(u16, x.q.len);
            @memset(moved, 0);
            @memcpy(moved[0 .. moved.len - kw], x.q[kw..]);
            self.q[1] = try self.rig.input(std.mem.sliceAsBytes(moved));
        } else self.q[1] = self.q[0];
        self.plain = try self.rig.input(std.mem.sliceAsBytes(plain));
        self.cache = if (near) self.plain else try self.rig.input(stored);
        const p: i32 = @intCast(x.at);
        self.pos = try self.rig.input(std.mem.asBytes(&p));
        const counts = try tmp.alloc(i32, rows);
        for (counts, 0..) |*n, r| n.* = @intCast(x.at + r + 1);
        self.counts = try self.rig.input(std.mem.sliceAsBytes(counts));
        self.tokens = @splat(0);
        if (self.lists) {
            const list = try tmp.alloc(i32, rows * self.w);
            @memset(list, 1 << 30); // past a row's count: not to be read
            for (0..rows) |r| @memcpy(list[r * self.w ..][0 .. x.at + r + 1], place[0 .. x.at + r + 1]);
            self.tokens[0] = try self.rig.input(std.mem.sliceAsBytes(list));
            self.tokens[1] = self.tokens[0];
            if (self.fault == .late) {
                for (list) |*t| t.* +%= 1;
                self.tokens[1] = try self.rig.input(std.mem.sliceAsBytes(list));
            }
        }
        const n = self.nch * rows * x.heads;
        self.parts = .{ .po = try self.rig.scratch(n * lw * 4), .pm = try self.rig.scratch(n * 4), .pl = try self.rig.scratch(n * 4) };
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    fn on(self: *const Attend, tokens: u64, fp32_weights: bool) mla.On {
        return if (self.lists) .{ .tokens = tokens, .counts = self.counts, .w = self.w, .sparse = true, .fp32_weights = fp32_weights } else .{ .fp32_weights = fp32_weights };
    }

    fn merged(self: *Attend, out: u64) !void {
        try latent.merge(self.k.set(), self.rig.s, .{ .po = self.parts.po, .pm = self.parts.pm, .pl = self.parts.pl }, out, self.counts, self.fp64.shape.rows, self.fp64.heads, kw, self.nch, self.lists);
        try self.rig.s.synchronize();
    }

    pub fn run(self: *Attend) !void {
        const x = &self.fp64;
        const k = self.k.kvt;
        const s = self.rig.s;
        const how = self.on(self.tokens[1], self.form.fp32_weights and self.fault != .bf16_weights);
        switch (self.form.kind) {
            .near => try k.near(s, self.q[1], self.cache, how, self.parts, x.shape.rows, x.heads, tiles.att_scale),
            else => |kind| try k.chunksIn(kind == .r24, s, self.q[1], self.cache, self.pos, how, self.parts, x.shape.rows, x.heads, self.nch, tiles.att_scale),
        }
        try self.merged(self.out);
    }

    /// The bf16 kernel, as cuda_kvt_ranks.zig's callers launch it without TF_GLM_KV4, over the rows' values.
    pub fn replaced(self: *Attend) ![]const u8 {
        const x = &self.fp64;
        const out = try self.rig.scratch(self.count() * 2);
        try self.k.mla.chunksOn(self.rig.s, self.q[0], self.plain, self.pos, self.on(self.tokens[0], self.form.fp32_weights), self.parts, x.shape.rows, x.heads, self.nch, tiles.att_scale);
        try self.merged(out);
        return self.rig.bytes(out, self.count() * 2);
    }

    pub fn count(self: *Attend) usize {
        return self.fp64.shape.rows * self.fp64.heads * lw;
    }

    pub fn reference(self: *Attend, want: []f64, mag: []f64) !void {
        try self.fp64.reference(want, mag);
    }

    pub fn bounds(self: *Attend, want: []const f64, mag: []const f64, allow: []f64) !void {
        try self.fp64.bounds(want, mag, allow);
    }

    pub fn simulate(self: *Attend, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.fp64.simulate(acc, order, out);
    }
};

/// tf_glm_kvt_scores: turned queries over stored index keys, tf_glm_index_scores' bytes over the keys' values.
pub const Scores = struct {
    rig: rig_.Rig,
    k: *const Kernels,
    planted: bool = false, // a changed code in every key
    fp64: index.Scores, // float64's side
    in: [4]u64 = @splat(0), // queries, head weights, stored keys, bf16 ones
    pos: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(Scores);
    const dk = ref.key;
    const heads = 32;
    const stride = dk + heads;

    fn depth(_: c.Shape) usize {
        return dk + heads;
    }

    pub fn init(rig: rig_.Rig, k: *const Kernels, planted: bool) Scores {
        return .{ .rig = rig, .k = k, .planted = planted, .fp64 = .{ .rig = rig, .f = undefined, .pool = 1 } };
    }

    pub fn kernel(self: *Scores) g.Kernel {
        // a prompt chunk's rows, and a decode window's
        const served: []const c.Shape = &.{ .{ .rows = 8, .n = 4096, .k = dk }, .{ .rows = 1, .n = 2048, .k = dk }, .{ .rows = 64, .n = 2048, .k = dk } };
        return .{ .spec = .{ .name = if (self.planted) "control: GLM kvt scores read keys with a changed code" else "cuda glm tf_glm_kvt_scores over int8 index keys", .accum = .f32, .depth = depth, .ops = 2, .out = .f32, .served = served, .replaces = "tf_glm_index_scores over the same values in bf16" }, .ctx = self, .vt = &vt, .control = if (self.planted) .shapes else null };
    }

    pub fn deinit(self: *Scores) void {
        self.fp64.deinit();
        self.rig.deinit();
    }

    /// Queries in [-2, 2), codes scaled by 1/64 to 1/8; stress: whole numbers to 8, and scales that keep sums exact.
    pub fn prepare(self: *Scores, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k != dk or shape.n % 64 != 0 or shape.rows == 0) return false;
        const x = &self.fp64;
        const a = self.rig.gpu.gpa;
        x.deinit(); // the last shape's
        self.rig.reset();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        x.shape = shape;
        x.at = if (shape.rows < 64) 1000 else 1900;
        x.scale = if (stress) 0.125 else @floatCast(std.math.pow(f64, dk, -0.5));
        x.wscale = if (stress) 0.25 else glm.sparse.headScale(heads);
        const seen = x.at + shape.rows;
        x.q = try a.alloc(u16, shape.rows * heads * dk);
        x.w = try a.alloc(u16, shape.rows * stride);
        x.keys = try a.alloc(u16, seen * dk);
        x.qr = try a.alloc(f64, x.q.len);
        x.extra = try a.alloc(f64, x.q.len);
        @memset(x.extra, 0);
        for (x.q) |*v| v.* = c.toBf16(if (stress) @floatFromInt(rng.intRangeAtMost(i8, -8, 8)) else rng.float(f32) * 4 - 2);
        for (x.w) |*v| v.* = c.toBf16(if (stress) 1 else rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) x.q[3] = c.toBf16(std.math.nan(f32));
        for (x.qr, x.q) |*y, h| y.* = c.fromBf16(h);
        const stored = try a.alloc(u8, seen * ref.key_bytes + 16); // the last row's 16 bytes are read whole
        defer a.free(stored);
        @memset(stored, 0);
        for (0..seen) |p| {
            const own = stored[p * ref.key_bytes ..][0..ref.key_bytes];
            const scale: f32 = if (stress) 1 else if (fill == .nonfinite and p == 2) std.math.nan(f32) else std.math.pow(f32, 2, @floatFromInt(rng.intRangeAtMost(i8, -6, -3)));
            for (own[0..dk], x.keys[p * dk ..][0..dk]) |*b, *h| {
                const v = if (stress) rng.intRangeAtMost(i8, -8, 8) else rng.intRangeAtMost(i8, -127, 127);
                b.* = @bitCast(v);
                h.* = c.toBf16(@as(f32, @floatFromInt(v)) * scale);
            }
            own[dk..].* = std.mem.toBytes(scale);
            if (self.planted) own[17] ^= 4;
        }
        self.in = .{ try self.rig.input(std.mem.sliceAsBytes(x.q)), try self.rig.input(std.mem.sliceAsBytes(x.w)), try self.rig.input(stored), try self.rig.input(std.mem.sliceAsBytes(x.keys)) };
        const p: i32 = @intCast(x.at);
        self.pos = try self.rig.input(std.mem.asBytes(&p));
        self.out = try self.rig.output(self.count() * 4);
        return true;
    }

    fn loop(self: *const Scores) usize {
        const s = self.fp64.shape;
        return if (s.rows >= 64) glm.index.score_tiles else glm.index.decodeLoop(s.rows, s.n / 64);
    }

    pub fn run(self: *Scores) !void {
        const s = self.fp64.shape;
        try self.k.kvt.scoreScaled(self.rig.s, self.in[0], self.in[1], stride, self.in[2], self.out, self.pos, s.rows, s.n, s.n / 64, heads, self.loop(), self.fp64.scale, self.fp64.wscale);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Scores) ![]const u8 {
        const s = self.fp64.shape;
        const out = try self.rig.scratch(self.count() * 4);
        try self.k.index.scoresTiles(self.rig.s, self.in[0], self.in[1], stride, self.in[3], out, self.pos, s.rows, s.n, s.n / 64, self.fp64.scale, self.fp64.wscale, heads, 0, 0, self.loop(), .{ .pool = 1, .topk = 2048, .rope = 0, .inv = 0 });
        return self.rig.bytes(out, self.count() * 4);
    }

    pub fn count(self: *Scores) usize {
        return self.fp64.shape.rows * self.fp64.shape.n;
    }

    pub fn reference(self: *Scores, want: []f64, mag: []f64) !void {
        try self.fp64.reference(want, mag);
    }

    pub fn bounds(self: *Scores, want: []const f64, mag: []const f64, allow: []f64) !void {
        try self.fp64.bounds(want, mag, allow);
    }

    pub fn simulate(self: *Scores, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.fp64.simulate(acc, order, out);
    }
};
