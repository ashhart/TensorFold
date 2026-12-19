//! Clef-2's fast-tier `full_attn.flash` against the float64 formula (not sdpa's bits); the control ignores the mask.
const std = @import("std");
const cuda = @import("cuda");
const ct = @import("core").contract;
const c = ct.spec;
const g = ct.gates;
const gpu_check = @import("check.zig");
const common = @import("contract_clef_common.zig");
/// The library's own rank shares (tools/clef2_cuda/shares.c, linked into the runner).
extern fn clef_query_share(n: c_int, rank: c_int, world: c_int, lo: *c_int, hi: *c_int) void;
const bf = common.bf;

const heads = 16;
const dim = 256;
// A block holds 16 positions of one KV group; it walks 32 keys a step.
const block = 16;
const step = 32;
// flash.cuh's launch<8, 32, false>: Q, two K/V tiles, the skip bitmap and the selection words.
const smem = (8 * 16 + 2 * step) * 512 + 64 * 4 + (8 * step / 64 + 1) * 4;
const log2e16 = std.math.log2e / 16.0;
const u = c.unit(.bf16);
const u32_ = c.unit(.f32);

const served = blk: {
    const rows = [_]usize{ 8, 1, 15, 16, 17, 20, 31, 32, 33, 2051, 2052, 4111 };
    var items: [rows.len]c.Shape = undefined;
    for (&items, rows) |*item, n| item.* = .{ .rows = n, .n = heads * dim, .k = dim };
    break :blk items;
};

fn depth(s: c.Shape) usize {
    return s.rows + 2 * step;
}

fn gamma(d: usize) f64 {
    return c.gamma(@floatFromInt(d), u32_);
}

/// One query row's float64 outputs before the gate, its values' weighted magnitude and a weight's relative error.
const Row = struct {
    x: [dim]f64 = undefined,
    a: [dim]f64 = undefined,
    e: f64 = 0,
    seen: usize = 0,
};

pub const Case = struct {
    /// `split`: the library's two- and four-rank query shares (`clef_query_share`), the whole launch's bytes.
    pub const Which = enum { flash, split };

    rig: common.Rig,
    func: cuda.Function,
    control: bool,
    split: bool,
    name: []const u8,
    arena: std.heap.ArenaAllocator,
    n: usize = 0,
    fill: g.Fill = .random,
    q: []u16 = &.{},
    k: []u16 = &.{},
    v: []u16 = &.{},
    qg: []u16 = &.{},
    mask: []u8 = &.{},
    ptr: [6]u64 = @splat(0),
    /// `split`: the whole launch's output, to compare bytes with, and the two-rank shares' output.
    whole: u64 = 0,
    pair: u64 = 0,
    worst: f64 = 0,

    const group = "clef_cuda full_attn.flash";

    pub fn init(gpu: gpu_check.Gpu, stream: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        const func = try module.function(ct.registry.clefSymbol("full_attn.flash"));
        try func.allowDynamicShared(smem);
        const split = which == .split;
        return .{
            .rig = .{ .gpu = gpu, .s = stream },
            .arena = .init(gpu.gpa),
            .func = func,
            .control = control,
            .split = split,
            .name = if (split)
                (if (control) "control " ++ group ++ " in rank shares, ignoring the selection mask" else group ++ " in rank shares")
            else if (control) "control " ++ group ++ " ignoring the selection mask" else group,
        };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = common.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{
            .ctx = self,
            .vt = &vt,
            .input_group = group,
            .control = if (self.control) .shapes else null,
            .spec = .{
                .name = self.name,
                .served = &served,
                .depth = depth,
                .accum = .f32,
                // The inverse denominator and its product, then the gate's product after the BF16 average.
                .ops = 2,
                .mids = 1,
                .out = .bf16,
                .nan = .{ .stated = "float64's classes, except that a row whose every visible score is -Inf weighs each of its keys 0 (0, or NaN at a non-finite value) where float64 gives NaN, and a non-finite value at a key the row masks inside its block's 32-key steps makes that column NaN (0 x Inf in P x V, as in sdpa)" },
            },
        };
    }

    fn padded(self: *const Case) usize {
        return (self.n + block - 1) / block * block;
    }

    fn groups(self: *const Case) usize {
        return (self.n + 3) / 4;
    }

    fn qi(self: *const Case, kv: usize, pos: usize, h: usize, d: usize) usize {
        return ((kv * self.n + pos) * 8 + h) * dim + d;
    }

    fn ki(self: *const Case, kv: usize, j: usize, d: usize) usize {
        return (kv * self.n + j) * dim + d;
    }

    fn gi(pos: usize, head: usize, d: usize) usize {
        return (pos * heads + head) * 512 + dim + d;
    }

    fn words(self: *Case, len: usize, rng: std.Random) ![]u16 {
        const x = try self.arena.allocator().alloc(u16, len);
        for (x) |*v| v.* = c.toBf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i8, -8, 8))) * 0.25);
        return x;
    }

    /// The selection rule of sdpa and flash: causal, and from 513 complete groups only the selected ones and the tail.
    fn sees(self: *const Case, pos: usize, j: usize) bool {
        if (j > pos) return false;
        if (self.mask.len == 0) return true;
        const complete = (pos + 1) / 4;
        return complete <= 512 or j / 4 >= complete or self.mask[pos * self.groups() + j / 4] != 0;
    }

    // Non-finite values at key 0 (and ±Inf at keys 0-1 that position 0 masks), an infinite key, an all -Inf row.
    fn plant(self: *Case) void {
        const nan = c.toBf16(std.math.nan(f32));
        const inf = c.toBf16(std.math.inf(f32));
        const ninf = c.toBf16(-std.math.inf(f32));
        self.v[self.ki(0, 0, 0)] = nan;
        self.v[self.ki(0, 0, 1)] = inf;
        self.v[self.ki(0, 0, 2)] = ninf;
        self.v[self.ki(1, 0, 3)] = inf;
        self.v[self.ki(1, 1, 3)] = ninf;
        self.k[self.ki(0, 2, 5)] = inf;
        self.q[self.qi(1, 4, 2, 9)] = nan;
        self.k[self.ki(1, 0, 11)] = c.toBf16(1);
        self.q[self.qi(1, 0, 5, 11)] = ninf;
        self.q[self.qi(1, 6, 1, 11)] = inf;
        self.qg[gi(3, 4, 7)] = nan;
        self.qg[gi(3, 4, 8)] = inf;
        self.qg[gi(5, 12, 0)] = ninf;
    }

    // Every score 0, so each visible key weighs 1: the values' sum reaches 2^19 and cancels to 1 at the last position.
    fn stress(self: *Case) void {
        @memset(self.q, 0);
        @memset(self.k, 0);
        @memset(self.qg, c.toBf16(16));
        const lead = [_]f32{ 0x1p19, -0x1p19 };
        for (0..2) |kv| for (0..self.n) |j| {
            const x: f32 = if (j % 16 == 0) lead[j / 16 % 2] else if (j < 16) 1 else if (j < 31) -1 else 0;
            @memset(self.v[self.ki(kv, j, 0)..][0..dim], c.toBf16(x));
        };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n != heads * dim or shape.k != dim) return false;
        self.rig.reset();
        _ = self.arena.reset(.free_all);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n: usize = if (fill == .stress) 32 else shape.rows;
        self.n = n;
        self.fill = fill;
        self.q = try self.words(2 * n * 8 * dim, rng);
        self.k = try self.words(2 * n * dim, rng);
        self.v = try self.words(2 * n * dim, rng);
        self.qg = try self.words(n * heads * 2 * dim, rng);
        self.mask = &.{};
        if (fill == .nonfinite) self.plant();
        if (fill == .stress) self.stress();
        const p = &self.ptr;
        p[0] = try self.rig.input(std.mem.sliceAsBytes(self.q));
        p[1] = try self.rig.input(std.mem.sliceAsBytes(self.k));
        p[2] = try self.rig.input(std.mem.sliceAsBytes(self.v));
        p[3] = try self.rig.input(std.mem.sliceAsBytes(self.qg));
        p[4] = 0;
        // As the engine selects: a mask from 2,052 tokens, hiding groups 0-7 and 16-23 so late blocks skip key tiles.
        if (n >= 2052) {
            const width = self.groups();
            self.mask = try self.arena.allocator().alloc(u8, n * width);
            for (self.mask, 0..) |*m, i| {
                const grp = i % width;
                m.* = @intFromBool(!(grp < 8 or (grp >= 16 and grp < 24)) and i % 3 != 0);
            }
            p[4] = try self.rig.input(self.mask);
        }
        // Positions up to the last block's end, so the rows past n must stay poisoned.
        p[5] = try self.rig.output(self.padded() * heads * dim * 2);
        self.whole = if (self.split) try self.rig.scratch(self.padded() * heads * dim * 2) else 0;
        self.pair = if (self.split) try self.rig.scratch(self.padded() * heads * dim * 2) else 0;
        return true;
    }

    /// Query tiles [first, end) of KV groups g0 .. g0 + gn - 1 into `out`.
    fn launchTiles(self: *Case, out: u64, first: usize, end: usize, g0: usize, gn: usize) !void {
        if (first == end) return;
        const p = self.ptr;
        var args: cuda.Args = .{};
        inline for (.{ p[0], p[1], p[2], p[3], if (self.control) @as(u64, 0) else p[4], out, @as(i32, @intCast(self.n)), @as(i32, @intCast(end)), @as(i32, @intCast(g0)), @as(i32, @intCast(gn)) }) |x| args.add(x);
        try cuda.launch.launch(self.func, .{ .grid = .{ .x = @intCast((end - first) * gn) }, .block = .{ .x = 256 }, .shared = smem }, self.rig.s, &args);
    }

    pub fn run(self: *Case) !void {
        const tiles = (self.n + block - 1) / block;
        if (self.split) {
            // Each rank's share as the library cuts it (empty shares launch nothing): four ranks into the output.
            const n: c_int = @intCast(self.n);
            for ([_]c_int{ 4, 2 }) |world| for (0..@intCast(world)) |r| {
                var lo: c_int = -1;
                var hi: c_int = -1;
                clef_query_share(n, @intCast(r), world, &lo, &hi);
                if (lo < 0 or lo > hi or hi > n or @mod(lo, block) != 0) return error.ClefQueryShareOutsideRecord;
                const first: usize = @intCast(@divFloor(lo, block));
                const end: usize = @intCast(@divFloor(hi + block - 1, block));
                try self.launchTiles(if (world == 4) self.ptr[5] else self.pair, first, end, r % 2, 1);
            };
            try self.launchTiles(self.whole, 0, tiles, 0, 2);
        } else try self.launchTiles(self.ptr[5], 0, tiles, 0, 2);
        try self.rig.s.synchronize();
    }

    /// The rows up to n; the rest of the last block's rows are checked untouched by `check`.
    pub fn count(self: *Case) usize {
        return self.n * heads * dim;
    }

    fn sg(self: *const Case, pos: usize, head: usize, d: usize) f64 {
        return bf(1.0 / (1.0 + @exp(-@as(f64, c.fromBf16(self.qg[gi(pos, head, d)])))));
    }

    /// softmax(q.k / 16) over the visible keys times the values, in float64 (an all -Inf row weighs its keys 0).
    fn row(self: *const Case, kv: usize, pos: usize, h: usize, r: *Row, scratch: []f64) void {
        const n = self.n;
        const query = self.q[self.qi(kv, pos, h, 0)..][0..dim];
        const scores = scratch[0 .. pos + 1];
        const sizes = scratch[pos + 1 ..][0 .. pos + 1];
        var top = -std.math.inf(f64);
        r.seen = 0;
        for (0..pos + 1) |j| {
            if (!self.sees(pos, j)) continue;
            r.seen += 1;
            const key = self.k[(kv * n + j) * dim ..][0..dim];
            var s: f64 = 0;
            var size: f64 = 0;
            for (query, key) |qd, kd| {
                const t = @as(f64, c.fromBf16(qd)) * c.fromBf16(kd);
                s += t;
                size += @abs(t);
            }
            scores[j] = s;
            sizes[j] = size;
            if (s > top) top = s;
        }
        const mu = if (top == -std.math.inf(f64)) 0 else top;
        var o: [dim]f64 = @splat(0);
        var a: [dim]f64 = @splat(0);
        var l: f64 = 0;
        var e: f64 = 0;
        for (0..pos + 1) |j| {
            if (!self.sees(pos, j)) continue;
            const w = @exp((scores[j] - mu) / 16.0);
            l += w;
            // A score's FP32 dot (any order of its 256 products), its scaling into the exp2 domain and the subtraction.
            const shift = log2e16 * (gamma(dim) * sizes[j] + @abs(scores[j]) * 0x1p-23 + @abs(scores[j] - mu) * 0x1p-24);
            if (std.math.isFinite(shift)) e = @max(e, std.math.ln2 * shift);
            const value = self.v[(kv * n + j) * dim ..][0..dim];
            for (&o, &a, value) |*x, *y, vd| {
                const vb: f64 = c.fromBf16(vd);
                x.* += w * vb;
                y.* += w * @abs(vb);
            }
        }
        for (&r.x, &r.a, o, a) |*x, *y, ox, ay| {
            x.* = if (l > 0) ox / l else ox * 0;
            y.* = if (l > 0) ay / l else 0;
        }
        // Stated rule: a masked key in the block's 32-key steps enters P x V with p = 0 (a non-finite value: NaN).
        const last = @min(pos / block * block + block, n);
        for (0..@min((last + step - 1) / step * step, n)) |j| {
            if (self.sees(pos, j)) continue;
            for (&r.x, self.v[(kv * n + j) * dim ..][0..dim]) |*x, vd| {
                if (!std.math.isFinite(c.fromBf16(vd))) x.* = std.math.nan(f64);
            }
        }
        // exp2f's two ulps, and one rescale of the running sums for every 32-key step.
        r.e = e + 0x1p-21 * @as(f64, @floatFromInt(2 + (pos + step) / step));
    }

    /// The allowed |got - x sg|: weights' BF16 and FP32 errors, the FP32 sums, then the BF16 average and gated output.
    fn allowance(r: *const Row, d: usize, gate: f64) f64 {
        const x = @abs(r.x[d]);
        const pv = gamma(r.seen + 2 * step);
        const den = gamma(r.seen + 16);
        const work = (r.a[d] * (u + r.e + pv) + x * (r.e + den + 0x1p-23)) / (1 - 2 * (r.e + den));
        const stored = work + u * (x + work);
        return gate * (stored + u * (x + stored)) + 0x1p-133;
    }

    const Miss = struct { at: usize = std.math.maxInt(usize), got: f64 = 0, want: f64 = 0 };

    /// Every row of positions lo, lo + stride, ... against the formula: classes at gate 1, the bound at gate 3.
    const Job = struct {
        case: *const Case,
        bytes: []const u8,
        lo: usize,
        stride: usize,
        classes: bool,
        scratch: []f64,
        worst: f64 = 0,
        miss: Miss = .{},

        pub fn run(job: *Job) void {
            const self = job.case;
            var r: Row = .{};
            var pos = job.lo;
            while (pos < self.n) : (pos += job.stride) for (0..2) |kv| for (0..8) |h| {
                self.row(kv, pos, h, &r, job.scratch);
                const head = kv * 8 + h;
                for (0..dim) |d| {
                    const i = (pos * heads + head) * dim + d;
                    const gate = self.sg(pos, head, d);
                    const want = r.x[d] * gate;
                    const got = c.read(.bf16, job.bytes, i);
                    const ok = if (job.classes) c.classOf(got) == c.classOf(bf(want)) else blk: {
                        const q = @abs(got - want) / allowance(&r, d, gate);
                        job.worst = @max(job.worst, q);
                        break :blk q <= 1;
                    };
                    if (!ok and i < job.miss.at) job.miss = .{ .at = i, .got = got, .want = want };
                }
            };
        }
    };

    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        if (self.split) {
            const len = self.padded() * heads * dim * 2;
            const whole = try self.rig.gpu.gpa.dupe(u8, try self.rig.bytes(self.whole, self.n * heads * dim * 2));
            defer self.rig.gpu.gpa.free(whole);
            const parts = try self.rig.bytes(self.ptr[5], len);
            if (!std.mem.eql(u8, whole, parts[0..whole.len])) return "the rank shares' bytes differ from the whole launch's";
            const pair = try self.rig.bytes(self.pair, whole.len);
            if (!std.mem.eql(u8, whole, pair)) return "the two-rank shares' bytes differ from the whole launch's";
        }
        const bytes = try self.rig.outputBytes();
        for (bytes[self.n * heads * dim * 2 ..]) |b| if (b != 0xff) return "a row past n was written";
        const a = self.rig.gpu.gpa;
        const threads = ct.reference_threads.count(ct.reference_threads.maximum, self.n);
        var jobs: [ct.reference_threads.maximum]Job = undefined;
        const scratch = try a.alloc(f64, threads * 2 * self.n);
        defer a.free(scratch);
        for (jobs[0..threads], 0..) |*job, i| job.* = .{
            .case = self,
            .bytes = bytes,
            .lo = i,
            .stride = threads,
            .classes = at == .nonfinite,
            .scratch = scratch[i * 2 * self.n ..][0 .. 2 * self.n],
        };
        ct.reference_threads.run(Job, jobs[0..threads], .normal);
        var miss: Miss = .{};
        for (jobs[0..threads]) |job| {
            if (job.miss.at < miss.at) miss = job.miss;
            self.worst = @max(self.worst, job.worst);
        }
        if (miss.at != std.math.maxInt(usize)) {
            if (!self.control) std.debug.print("{s} n={d} output {d}: got {e}, the formula gives {e}\n", .{ self.name, self.n, miss.at, miss.got, miss.want });
            return if (at == .nonfinite) "an output's class differs from the formula's" else "an output leaves its float64 bound";
        }
        if (at == .shapes and self.n == served[served.len - 1].rows and !self.control)
            std.debug.print("INFO {s}: worst output at {d:.3} of its bound over {d} shapes\n", .{ self.name, self.worst, served.len });
        return null;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        @memset(want, std.math.nan(f64));
        @memset(mag, 0);
        const scratch = try self.rig.gpu.gpa.alloc(f64, 2 * self.n);
        defer self.rig.gpu.gpa.free(scratch);
        var r: Row = .{};
        for (0..self.n) |pos| for (0..heads) |head| {
            self.row(head / 8, pos, head % 8, &r, scratch);
            for (0..dim) |d| {
                const i = (pos * heads + head) * dim + d;
                const gate = self.sg(pos, head, d);
                want[i] = r.x[d] * gate;
                mag[i] = r.a[d] * gate;
            }
        };
    }

    /// Gate 4: the values' and the denominator's sums in `acc`, every weight 1.
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        @memset(out, std.math.nan(f64));
        var terms: [step]f64 = undefined;
        const ones: [step]f64 = @splat(1);
        for (0..self.n) |pos| for (0..heads) |head| for (0..dim) |d| {
            for (terms[0 .. pos + 1], 0..) |*t, j| t.* = c.fromBf16(self.v[self.ki(head / 8, j, d)]);
            const o = common.narrow(ct.rows.sumIn(acc, order, terms[0 .. pos + 1]), acc);
            const l = common.narrow(ct.rows.sumIn(acc, order, ones[0 .. pos + 1]), acc);
            const i = (pos * heads + head) * dim + d;
            out[i] = bf(bf(@as(f32, @floatCast(o * @as(f32, @floatCast(1 / l))))) * self.sg(pos, head, d));
        };
    }
};
