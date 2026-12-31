//! GLM-5.4's second cycle's attention under the contract, launched as cuda_loop launches it: key lists, tiles, merge.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const glm = @import("glm_cuda");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_glm_loop_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const latent = glm.latent;
const loop = glm.loop;
const lw = latent.latent_width;
const kw = latent.roped_row;
const picks = 2048; // the release's index_topk
const window = 128; // and its loop window
const scale: f32 = 1.0 / 16.0; // Layer.scale at its 192 + 64 query columns
const no_sums = "tf_mla_chunks_r16_wp's registration holds the sums; here a row's bytes are its keys' in order";

/// The images' kernels, one copy for every registration.
pub const Kernels = struct {
    glue: glm.glue.Kernels,
    mla: cuda.mla.Mla,
    ops: cuda.Module,

    fn set(k: *const Kernels) glm.glue.Set {
        return .{ .glue = &k.glue, .mla = &k.mla };
    }
};

/// The device side of one call of the second cycle's attention.
const Call = struct {
    q: u64, // bf16 [rows][heads][kw]
    first: u64, // the first cycle's key rows
    shift: i64, // the second key set's position 0, in rows from `first`
    picked: ?[2]u64 = null, // the first cycle's token lists and their counts; null: it attended every key
    pos: u64, // i32
    out: u64, // bf16 [rows][heads][lw]

    fn launch(x: Call, k: *const Kernels, rig: *rig_.Rig, rows: usize, heads: usize) !void {
        var s: glm.dsa_block.Scratch = undefined;
        s.qa = x.q;
        s.ol = x.out;
        s.tokens = try rig.scratch(rows * (picks + window) * 4);
        s.counts = try rig.scratch(rows * 4);
        s.partials = try partials(rig, latent.chunksFor(picks + window) * rows * heads);
        const p = x.picked orelse .{ 0, 0 };
        const lists: loop.Lists = .{ .picks = p[0], .picked = p[1], .w = picks, .pos = x.pos, .shift = x.shift, .window = window, .tokens = s.tokens, .counts = s.counts };
        try lists.write(k.ops, rig.s, rows);
        try loop.attend(k.set(), rig.s, s, x.first, picks + window, rows, heads, kw, scale);
        try rig.s.synchronize();
    }
};

fn partials(rig: *rig_.Rig, n: usize) !latent.Partials {
    return .{ .po = try rig.scratch(n * lw * 4), .pm = try rig.scratch(n * 4), .pl = try rig.scratch(n * 4) };
}

fn noSums(_: c.Shape) usize {
    return 0;
}

/// A decode step and a verify window on every head, and prompt rows on a rank of three's.
const attend_shapes = [_]c.Shape{ .{ .rows = 1, .n = 64 * lw, .k = picks }, .{ .rows = 8, .n = 64 * lw, .k = picks }, .{ .rows = 64, .n = 22 * lw, .k = picks } };

/// The call's rows against the same tiles' dense form over the same keys, copied in order, a row a launch.
pub const Attend = struct {
    rig: rig_.Rig,
    k: *const Kernels,
    picked: bool, // the first cycle chose its keys; else it attended every key
    late: bool = false, // the control: the lists point one row late into the second key set
    before: ?bool = null, // the second key set lies ahead of the first; null: either, by the seed
    rows: usize = 0,
    heads: usize = 0,
    at: usize = 0,
    q: []u16 = &.{},
    lists: []i32 = &.{},
    cache: []u16 = &.{}, // both key sets' rows in one allocation
    first: usize = 0, // the cache row of the first key set's position 0
    shift: i64 = 0,
    call: Call = undefined,
    msg: [120]u8 = undefined,

    const vt = g.hooks(Attend);

    pub fn kernel(self: *Attend) g.Kernel {
        const name = if (self.late) (if (self.before.?) "control: GLM-5.4 second attention reads its own keys, laid first, a row late" else "control: GLM-5.4 second attention reads its own keys, laid last, a row late") else if (self.picked) "cuda glm the second cycle's tf_mla_chunks_r16_wp and tf_glm_merge after the first cycle's picks" else "cuda glm the second cycle's tf_mla_chunks_r16_wp and tf_glm_merge after every key";
        return .{ .spec = .{ .name = name, .accum = .none, .depth = noSums, .out = .bf16, .replaces = "the same tiles over the same keys in order", .nan = .{ .stated = no_sums }, .served = &attend_shapes }, .ctx = self, .vt = &vt, .control = if (self.late) .shapes else null };
    }

    fn free(self: *Attend) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "q", "lists", "cache" }) |f| {
            a.free(@field(self, f));
            @field(self, f) = &.{};
        }
    }

    pub fn deinit(self: *Attend) void {
        self.free();
        self.rig.deinit();
    }

    /// Rows past the picks, or below them (every key); the second key set before or after the first, five rows apart.
    pub fn prepare(self: *Attend, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k != picks or shape.n == 0 or shape.n % lw != 0 or shape.rows == 0 or shape.rows > picks) return false;
        const a = self.rig.gpu.gpa;
        self.rig.reset();
        self.free();
        self.rows = shape.rows;
        self.heads = shape.n / lw;
        self.at = if (self.picked) picks + 3 else @max(shape.rows, window + 3) - shape.rows;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const span = self.at + self.rows;
        const low = self.at - @min(self.at, window - 1);
        const own = span - low;
        const before = self.before orelse rng.boolean();
        self.first = if (before) own + 5 else 0;
        self.shift = (if (before) -@as(i64, @intCast(self.first)) else @as(i64, @intCast(span + 5))) - @as(i64, @intCast(low));
        self.q = try a.alloc(u16, self.rows * self.heads * kw);
        self.cache = try a.alloc(u16, (span + 5 + own + 1) * kw); // and a row past both sets, which only the control reads
        for (self.q) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (self.cache) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) {
            self.q[3] = c.toBf16(std.math.nan(f32)); // the first row's first head
            self.cache[self.ownRow(span - 1) * kw + 9] = c.toBf16(std.math.inf(f32)); // the last row's own key
        }
        const pos: i32 = @intCast(self.at);
        self.call = .{ .q = try self.rig.input(std.mem.sliceAsBytes(self.q)), .first = try self.rig.input(std.mem.sliceAsBytes(self.cache)) + self.first * kw * 2, .shift = self.shift + @intFromBool(self.late), .pos = try self.rig.input(std.mem.asBytes(&pos)), .out = try self.rig.output(self.count() * 2) };
        if (!self.picked) return true;
        self.lists = try a.alloc(i32, self.rows * picks);
        for (self.lists, 0..) |*p, i| p.* = @intCast(rng.uintLessThan(usize, self.at + i / picks + 1));
        const counts = try a.alloc(i32, self.rows);
        defer a.free(counts);
        @memset(counts, picks);
        self.call.picked = .{ try self.rig.input(std.mem.sliceAsBytes(self.lists)), try self.rig.input(std.mem.sliceAsBytes(counts)) };
        return true;
    }

    /// The cache row of the second key set's position `p`.
    fn ownRow(self: *const Attend, p: usize) usize {
        return @intCast(@as(i64, @intCast(self.first + p)) + self.shift);
    }

    pub fn run(self: *Attend) !void {
        try self.call.launch(self.k, &self.rig, self.rows, self.heads);
    }

    pub fn count(self: *Attend) usize {
        return self.rows * self.heads * lw;
    }

    pub fn reference(_: *Attend, want: []f64, mag: []f64) !void {
        @memset(want, 0); // held to bytes, not to a bound
        @memset(mag, 0);
    }

    /// Each row's keys, read off the host's list and laid in order, through the tiles' dense form.
    pub fn replaced(self: *Attend) ![]const u8 {
        const a = self.rig.gpu.gpa;
        const line = try a.alloc(u16, (picks + window) * kw);
        defer a.free(line);
        const p = try partials(&self.rig, latent.chunksFor(picks + window) * self.heads);
        const out = try self.rig.scratch(self.count() * 2);
        for (0..self.rows) |r| {
            const chosen: ?[]const i32 = if (self.picked) self.lists[r * picks ..][0..picks] else null;
            var n: usize = 0;
            while (n < picks + window) : (n += 1) {
                const row = ref.entry(chosen, self.at + r, window, self.shift, n) orelse break;
                @memcpy(line[n * kw ..][0..kw], self.cache[@as(usize, @intCast(@as(i64, @intCast(self.first)) + row)) * kw ..][0..kw]);
            }
            const last: i32 = @intCast(n - 1);
            const cache = try self.rig.input(std.mem.sliceAsBytes(line[0 .. n * kw]));
            const pos = try self.rig.input(std.mem.asBytes(&last));
            const nch = latent.chunksFor(n);
            try self.k.mla.chunksOn(self.rig.s, self.call.q + r * self.heads * kw * 2, cache, pos, .{ .fp32_weights = true }, .{ .po = p.po, .pm = p.pm, .pl = p.pl }, 1, self.heads, nch, scale);
            try latent.merge(self.k.set(), self.rig.s, p, out + r * self.heads * lw * 2, pos, 1, self.heads, kw, nch, false);
        }
        return self.rig.bytes(out, self.count() * 2);
    }

    /// Gate 1: the planted NaN and infinity reach the outputs the keys in order give them, and no others.
    pub fn check(self: *Attend, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |i| return try std.fmt.bufPrint(&self.msg, "byte {d} differs from the keys in order", .{i});
        var bad: usize = 0;
        for (0..self.count()) |i| bad += @intFromBool(c.classOf(c.read(.bf16, got, i)) != .finite);
        if (bad == 0 or bad == self.count()) return try std.fmt.bufPrint(&self.msg, "{d} of {d} outputs are non-finite: no proof", .{ bad, self.count() });
        return null;
    }
};

const pair_shapes = [_]c.Shape{ .{ .rows = 1, .n = ref.pair_heads * lw, .k = 2 }, .{ .rows = 8, .n = ref.pair_heads * lw, .k = 2 } };

/// A prompt's first rows against ref.pair's bits: one key in each set has weight, which the call keeps in fp32.
pub const Pair = struct {
    rig: rig_.Rig,
    k: *const Kernels,
    parts: usize = 0, // the controls: the host keeps this many bf16 parts of a weight (0: fp32)
    nan: bool = false,
    call: Call = undefined,
    rows: usize = 0,
    want: [pair_shapes[1].rows * pair_shapes[1].n]u16 = undefined,

    const vt = g.hooks(Pair);

    pub fn kernel(self: *Pair) g.Kernel {
        const name = if (self.parts == 1) "control: GLM-5.4 second attention with bf16 weights" else if (self.parts == 2) "control: GLM-5.4 second attention with two bf16 parts a weight" else "cuda glm the second cycle's tf_mla_chunks_r16_wp and tf_glm_merge, two weighted keys";
        return .{ .spec = .{ .name = name, .accum = .none, .depth = noSums, .out = .bf16, .replaces = if (self.parts == 0) "the host's fp32 weights" else "the host's bf16 parts of the weights", .served = &pair_shapes }, .ctx = self, .vt = &vt, .control = if (self.parts > 0) .shapes else null };
    }

    pub fn deinit(self: *Pair) void {
        self.rig.deinit();
    }

    /// Head h scores the first set's position 0 at 0 and the second's at -h / 16, and every later position at -4096.
    pub fn prepare(self: *Pair, shape: c.Shape, fill: g.Fill, _: u64) !bool {
        if (shape.n != pair_shapes[0].n or shape.k != 2 or shape.rows == 0 or shape.rows > pair_shapes[1].rows) return false;
        self.rig.reset();
        self.nan = fill == .nonfinite;
        self.rows = shape.rows;
        var q: [pair_shapes[1].rows * ref.pair_heads * kw]u16 = @splat(0);
        for (0..self.rows * ref.pair_heads) |i| {
            q[i * kw + lw] = c.toBf16(-@as(f32, @floatFromInt(i % ref.pair_heads)));
            q[i * kw + lw + 1] = c.toBf16(-0x1p16);
        }
        var keys: [2 * pair_shapes[1].rows * kw]u16 = @splat(0);
        for (0..2 * self.rows) |p| keys[p * kw + lw + 1] = c.toBf16(if (p % self.rows == 0) 0 else 1);
        const own = keys[self.rows * kw ..];
        own[lw] = c.toBf16(1);
        for (0..lw) |d| keys[d], own[d] = ref.pairValues(d);
        if (self.nan) q[3 * kw + lw] = c.toBf16(std.math.nan(f32)); // the first row's head 3
        const pos: i32 = 0;
        self.call = .{ .q = try self.rig.input(std.mem.sliceAsBytes(q[0 .. self.rows * ref.pair_heads * kw])), .first = try self.rig.input(std.mem.sliceAsBytes(keys[0 .. 2 * self.rows * kw])), .shift = @intCast(self.rows), .pos = try self.rig.input(std.mem.asBytes(&pos)), .out = try self.rig.output(self.count() * 2) };
        return true;
    }

    pub fn run(self: *Pair) !void {
        try self.call.launch(self.k, &self.rig, self.rows, ref.pair_heads);
    }

    pub fn count(self: *Pair) usize {
        return self.rows * ref.pair_heads * lw;
    }

    pub fn reference(self: *Pair, want: []f64, mag: []f64) !void {
        for (want, 0..) |*w, i| w.* = if (self.nan and i / lw == 3) std.math.nan(f64) else c.fromBf16(ref.pair(i / lw % ref.pair_heads, i % lw, self.parts));
        @memset(mag, 0);
    }

    pub fn replaced(self: *Pair) ![]const u8 {
        const want = self.want[0..self.count()];
        for (want, 0..) |*w, i| w.* = ref.pair(i / lw % ref.pair_heads, i % lw, self.parts);
        return std.mem.sliceAsBytes(want);
    }
};

/// The registrations and their four controls, with the mla image loaded once.
pub const Set = struct {
    k: Kernels,
    attends: [4]Attend,
    pairs: [3]Pair,

    pub fn create(a: std.mem.Allocator, rig: rig_.Rig, fns: glm.glue.Kernels, ops: cuda.Module, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const x = try a.create(Set);
        errdefer a.destroy(x);
        x.k = .{ .glue = fns, .mla = try cuda.mla.Mla.load(rig.gpu.d), .ops = ops };
        errdefer x.k.mla.unload();
        x.attends = .{ .{ .rig = rig, .k = &x.k, .picked = true }, .{ .rig = rig, .k = &x.k, .picked = false }, .{ .rig = rig, .k = &x.k, .picked = true, .late = true, .before = false }, .{ .rig = rig, .k = &x.k, .picked = true, .late = true, .before = true } };
        x.pairs = .{ .{ .rig = rig, .k = &x.k }, .{ .rig = rig, .k = &x.k, .parts = 1 }, .{ .rig = rig, .k = &x.k, .parts = 2 } };
        for (&x.attends) |*y| try kernels.append(a, y.kernel());
        for (&x.pairs) |*y| try kernels.append(a, y.kernel());
        return x;
    }

    pub fn destroy(x: *Set, a: std.mem.Allocator) void {
        for (&x.attends) |*y| y.deinit();
        for (&x.pairs) |*y| y.deinit();
        x.k.mla.unload();
        a.destroy(x);
    }
};
