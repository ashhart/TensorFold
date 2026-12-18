//! Clef-2's fast-tier `delta.fused_chunks` at 1, 2, 4 CTAs a head vs the float64 recurrence; controls run chunks alone.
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
const width = 8192;
/// Layout<P>::smem_bytes: six BF16 tiles and the row scalars; at P > 1, five tiles, 128 / P BF16 state rows, scalars.
fn smem(parts: usize) u32 {
    return @intCast(if (parts == 1) 98304 + 6 * chunk * 4 else 81920 + dim / parts * dim * 2 + 6 * chunk * 4);
}
/// delta_fused_ops.cuh's share_bytes: a key head's two chunk slots (queries, keys, both heads' values, row scalars).
const share_bytes = 2 * (2 * chunk * dim * 2 + chunk * 2 * dim * 2 + 6 * chunk * 4);
const symbols = [3][]const u8{ "delta.fused_chunks", "delta.fused_chunks_p2", "delta.fused_chunks_p4" };
const u = c.unit(.bf16);
/// BF16 steps of the row's scale an output may move before the norm (about a dozen roundings; served shapes use ~6).
const budget = 16;

const served = blk: {
    const rows = [_]usize{ 130, 1, 63, 64, 65, 128, 1000 };
    var items: [rows.len]c.Shape = undefined;
    for (&items, rows) |*item, n| item.* = .{ .rows = n, .n = heads * dim, .k = dim };
    break :blk items;
};

fn depth(_: c.Shape) usize {
    return dim;
}

fn silu(x: f64) f64 {
    return x / (1 + @exp(-x));
}

fn sigmoid(x: f64) f64 {
    return 1 / (1 + @exp(-x));
}

pub const Case = struct {
    /// `p2`, `p4`: 2 or 4 CTAs a head; `split`: rank shares (4 of 8 heads at 4 CTAs, 2 of 16 at 2) = the 1-CTA bytes.
    pub const Which = enum { fused_chunks, p2, p4, split };

    rig: h.Rig,
    arena: std.heap.ArenaAllocator,
    control: bool,
    which: Which,
    split: bool,
    /// The kernels at 1, 2 and 4 CTAs a head.
    fs: [3]cuda.Function,
    n: usize = 0,
    fill: g.Fill = .random,
    packed_: []f32 = &.{},
    conv: []f32 = &.{},
    beta: []f32 = &.{},
    decay: []f32 = &.{},
    bias: []f32 = &.{},
    rate: []f32 = &.{},
    weight: []f32 = &.{},
    z: []f32 = &.{},
    src: [8]u64 = @splat(0),
    out: u64 = 0,
    /// `split`: the whole one-CTA launch's output and the two-CTA halves', to compare bytes with.
    whole: u64 = 0,
    halves: u64 = 0,
    /// The clusters' chunk slots: share_bytes for each key head.
    share: u64 = 0,
    allow: []f64 = &.{},
    worst: f64 = 0,

    const name = "clef_cuda delta.fused_chunks";

    pub fn init(gpu: check_gpu.Gpu, stream: cuda.Stream, module: cuda.Module, which: Which, control: bool) !Case {
        var fs: [3]cuda.Function = undefined;
        inline for (&fs, symbols, 0..) |*f, symbol, i| {
            f.* = try module.function(contract.registry.clefSymbol(symbol));
            try f.allowDynamicShared(smem(@as(usize, 1) << i));
            // Clusters of 3P CTAs: 12 at P = 4, past the portable 8.
            if (i == 2) try f.setAttribute(.non_portable_cluster_size_allowed, 1);
        }
        return .{ .rig = .{ .gpu = gpu, .s = stream }, .arena = .init(gpu.gpa), .control = control, .which = which, .split = which == .split, .fs = fs };
    }

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = h.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{
            .ctx = self,
            .vt = &vt,
            .input_group = name,
            .control = if (self.control) .shapes else null,
            .spec = .{
                .name = switch (self.which) {
                    inline else => |which| comptime blk: {
                        const base = switch (which) {
                            .fused_chunks => name,
                            .p2 => name ++ " at two CTAs a head",
                            .p4 => name ++ " at four CTAs a head",
                            .split => name ++ " in rank shares",
                        };
                        break :blk [2][]const u8{ base, "control " ++ base ++ (if (which == .fused_chunks) "" else ",") ++ " one launch a chunk" };
                    },
                }[@intFromBool(self.control)],
                .accum = .f32,
                .depth = depth,
                .out = .bf16,
                .served = &served,
                .in_place = true,
                .nan = .{ .stated = "a non-finite key, value, beta or decay makes every output of its value head NaN from the start of its 64-token chunk (0 x NaN in the chunk's masked products); every other output has float64's class" },
                .sums = .{ .bf16 = 0, .why = "the gated RMS norm rescales each row, so BF16 sums of its squares move an output by under one BF16 step; FP16's overflow is the proof" },
            },
        };
    }

    fn padded(self: *const Case) usize {
        return (self.n + chunk - 1) / chunk * chunk;
    }

    fn values(self: *Case, len: usize, rng: std.Random, lo: i8, hi: i8, step: f32) ![]f32 {
        const x = try self.arena.allocator().alloc(f32, len);
        for (x) |*v| v.* = @as(f32, @floatFromInt(rng.intRangeAtMost(i8, lo, hi))) * step;
        return x;
    }

    fn upload(self: *Case, x: []const f32) !u64 {
        const bits = try self.arena.allocator().alloc(u16, x.len);
        for (bits, x) |*b, v| b.* = c.toBf16(v);
        return self.rig.input(std.mem.sliceAsBytes(bits));
    }

    // Non-finite value, key and query columns, infinite betas and decays that stay finite, a NaN and ±Inf gate row.
    fn plant(self: *Case) void {
        const nan = std.math.nan(f32);
        const inf = std.math.inf(f32);
        self.packed_[70 * width + 4096 + 5 * dim + 7] = nan;
        self.packed_[130 * width + 2048 + 3 * dim + 2] = inf;
        self.packed_[20 * width + 9 * dim + 4] = -inf;
        self.beta[30 * heads + 2] = inf;
        self.beta[31 * heads + 2] = -inf;
        self.beta[40 * heads + 3] = inf;
        self.beta[40 * heads + 4] = -inf;
        self.decay[50 * heads + 8] = -inf;
        self.z[(10 * heads + 1) * dim + 3] = nan;
        self.z[(10 * heads + 1) * dim + 4] = inf;
        self.z[(10 * heads + 1) * dim + 5] = -inf;
        self.z[(11 * heads + 2) * dim] = -inf;
    }

    // One token, one-hot query and key: output = value row 2^14, 8, ... (FP16 squares overflow); saturated gates.
    fn stress(self: *Case) void {
        @memset(self.packed_, 0);
        for (0..16) |kh| {
            self.packed_[kh * dim] = 16;
            self.packed_[2048 + kh * dim] = 16;
        }
        for (0..heads * dim) |i| self.packed_[4096 + i] = if (i % dim == 0) 0x1p14 else 8;
        for (self.conv, 0..) |*w, i| w.* = if (i % 4 == 3) 1 else 0;
        @memset(self.beta, 64);
        @memset(self.decay, -100);
        @memset(self.bias, 0);
        @memset(self.rate, 0);
        @memset(self.weight, 1);
        @memset(self.z, 64);
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n != heads * dim or shape.k != dim) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n: usize = switch (fill) {
            .random => shape.rows,
            // Three chunks, the last partial: the planted chunks and the ones before them.
            .nonfinite => 150,
            .stress => 1,
        };
        self.n = n;
        self.fill = fill;
        // Dyadic inputs keep the convolution's FP32 sums exact; taps up to 3/4 keep its SiLU off BF16 midpoints.
        self.packed_ = try self.values(n * width, rng, -8, 8, 0.125);
        self.conv = try self.values(width * 4, rng, -6, 6, 0.125);
        self.beta = try self.values(n * heads, rng, -8, 8, 0.25);
        self.decay = try self.values(n * heads, rng, -4, 4, 0.25);
        // Decays of about e^-0.2 to e^-5 a chunk, so the state still matters a chunk later.
        self.bias = try self.arena.allocator().alloc(f32, heads);
        self.rate = try self.arena.allocator().alloc(f32, heads);
        for (self.bias, self.rate, 0..) |*b, *r, i| {
            b.* = -5 + @as(f32, @floatFromInt(i % 4)) * 0.5;
            r.* = (@as(f32, @floatFromInt(i % 3)) - 1) * 0.5;
        }
        self.weight = try self.values(dim, rng, 1, 8, 0.25);
        for (self.weight) |*w| if (rng.boolean()) {
            w.* = -w.*;
        };
        self.z = try self.values(n * heads * dim, rng, -8, 8, 0.25);
        if (fill == .nonfinite) self.plant();
        if (fill == .stress) self.stress();
        // Argument order: packed, conv weights, b, a, bias, log rate, norm weight, then z.
        for ([_][]const f32{ self.packed_, self.conv, self.beta, self.decay, self.bias, self.rate, self.weight, self.z }, 0..) |x, i|
            self.src[i] = try self.upload(x);
        self.out = try self.rig.output(self.padded() * heads * dim * 2);
        self.whole = if (self.split) try self.rig.scratch(self.padded() * heads * dim * 2) else 0;
        self.share = try self.rig.scratch(heads / 2 * share_bytes);
        self.halves = if (self.split) try self.rig.scratch(self.padded() * heads * dim * 2) else 0;
        return true;
    }

    /// Heads h0.. (n_heads) of z at `out`: 2^`log_parts` CTAs a head, as many helpers a key head; control: per chunk.
    fn launchHeads(self: *Case, out: u64, h0: usize, n_heads: usize, log_parts: u5) !void {
        const x = self.src;
        var start: usize = 0;
        while (start < self.n) {
            const len = if (self.control) @min(chunk, self.n - start) else self.n;
            var args: cuda.Args = .{};
            inline for (.{ x[0] + start * width * 2, x[1], x[2] + start * heads * 2, x[3] + start * heads * 2, x[4], x[5], x[6], out + start * heads * dim * 2, self.share, @as(i32, @intCast(len)), @as(i32, @intCast(h0)) }) |v| args.add(v);
            const config: cuda.launch.Config = .{ .grid = .{ .x = @intCast(n_heads / 2 * 3 << log_parts) }, .block = .{ .x = 256 }, .shared = smem(@as(usize, 1) << log_parts) };
            try cuda.launch.launch(self.fs[log_parts], config, self.rig.s, &args);
            start += len;
        }
    }

    pub fn run(self: *Case) !void {
        const x = self.src;
        const r = &self.rig;
        const bytes = self.n * heads * dim * 2;
        // z is gated in place: restore it from its guarded input first.
        try h.copy(r, self.out, x[7], bytes);
        switch (self.which) {
            .fused_chunks => try self.launchHeads(self.out, 0, heads, 0),
            .p2 => try self.launchHeads(self.out, 0, heads, 1),
            .p4 => try self.launchHeads(self.out, 0, heads, 2),
            .split => {
                var share: usize = 4;
                while (share > 0) : (share -= 1) try self.launchHeads(self.out, (share - 1) * 8, 8, 2);
                try h.copy(r, self.halves, x[7], bytes);
                share = 2;
                while (share > 0) : (share -= 1) try self.launchHeads(self.halves, (share - 1) * 16, 16, 1);
                try h.copy(r, self.whole, x[7], bytes);
                try self.launchHeads(self.whole, 0, heads, 0);
            },
        }
        try r.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.n * heads * dim;
    }

    fn conv1(self: *const Case, t: usize, col: usize) f64 {
        var sum: f64 = 0;
        for (0..4) |tap| {
            if (t + tap >= 3) sum += @as(f64, self.packed_[(t + tap - 3) * width + col]) * self.conv[col * 4 + tap];
        }
        return bf(silu(bf(sum)));
    }

    fn unit(x: *[dim]f64, scale: f64) void {
        var sum: f64 = 0;
        for (x) |v| sum += v * v;
        const inv = scale / @sqrt(sum + 1e-6);
        for (x) |*v| v.* *= inv;
    }

    /// Head `hd`'s float64 recurrence and gated norm with allowances; returns the first non-finite chunk start (or n).
    fn head(self: *const Case, hd: usize, state: []f64, want: []f64, allow: []f64) usize {
        const n = self.n;
        const kh = hd / 2;
        @memset(state, 0);
        var broken = n;
        for (0..n) |t| {
            var q: [dim]f64 = undefined;
            var k: [dim]f64 = undefined;
            var v: [dim]f64 = undefined;
            for (0..dim) |j| {
                q[j] = self.conv1(t, kh * dim + j);
                k[j] = self.conv1(t, 2048 + kh * dim + j);
                v[j] = self.conv1(t, 4096 + hd * dim + j);
            }
            unit(&q, 1 / @sqrt(@as(f64, dim)));
            unit(&k, 1);
            const beta = bf(sigmoid(self.beta[t * heads + hd]));
            const x = @as(f64, self.decay[t * heads + hd]) + self.bias[hd];
            const decay = -@exp(@as(f64, self.rate[hd])) * (if (x > 20) x else std.math.log1p(@exp(x)));
            var finite = std.math.isFinite(beta) and std.math.isFinite(decay);
            for (k, v) |a, b| finite = finite and std.math.isFinite(a) and std.math.isFinite(b);
            if (!finite and broken == n) broken = t / chunk * chunk;
            const alpha = @exp(decay);
            var read: [dim]f64 = @splat(0);
            for (0..dim) |i| for (0..dim) |j| {
                state[i * dim + j] *= alpha;
                read[j] += state[i * dim + j] * k[i];
            };
            var y: [dim]f64 = @splat(0);
            for (0..dim) |i| for (0..dim) |j| {
                state[i * dim + j] += k[i] * beta * (v[j] - read[j]);
                y[j] += state[i * dim + j] * q[i];
            };
            var sum: f64 = 0;
            for (y) |e| sum += e * e;
            const inv = 1 / @sqrt(sum / dim + 1e-6);
            for (0..dim) |j| {
                const i = t * dim + j;
                const norm = y[j] * inv;
                const w: f64 = self.weight[j];
                const gate = sigmoid(self.z[(t * heads + hd) * dim + j]);
                want[i] = w * norm * gate;
                // The budget, then bf(y inv), the weight, bf, the fast sigmoid's few ulps, and the BF16 store.
                const off = budget * u * (1 + @abs(norm));
                const e1 = off + u * (@abs(norm) + off);
                const e2 = @abs(w) * e1 + u * (@abs(w * norm) + @abs(w) * e1);
                const e3 = gate * e2 * (1 + 0x1p-20) + @abs(w * norm) * gate * 0x1p-20;
                allow[i] = e3 + u * (@abs(want[i]) + e3) + 0x1p-133;
            }
        }
        return broken;
    }

    const Job = struct {
        case: *const Case,
        bytes: []const u8,
        lo: usize,
        stride: usize,
        classes: bool,
        state: []f64,
        want: []f64,
        allow: []f64,
        worst: f64 = 0,
        miss: Miss = .{},

        pub fn run(job: *Job) void {
            const self = job.case;
            var hd = job.lo;
            while (hd < heads) : (hd += job.stride) {
                const broken = self.head(hd, job.state, job.want, job.allow);
                for (0..self.n) |t| for (0..dim) |j| {
                    const i = (t * heads + hd) * dim + j;
                    const got = c.read(.bf16, job.bytes, i);
                    const want = job.want[t * dim + j];
                    const ok = if (job.classes)
                        (if (t >= broken) std.math.isNan(got) else c.classOf(got) == c.classOf(bf(want)))
                    else blk: {
                        const q = @abs(got - want) / job.allow[t * dim + j];
                        job.worst = @max(job.worst, q);
                        break :blk q <= 1;
                    };
                    if (!ok and i < job.miss.at) job.miss = .{ .at = i, .got = got, .want = want };
                };
            }
        }
    };

    const Miss = struct { at: usize = std.math.maxInt(usize), got: f64 = 0, want: f64 = 0 };

    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        if (self.split) {
            const whole = try self.rig.gpu.gpa.dupe(u8, try self.rig.bytes(self.whole, self.count() * 2));
            defer self.rig.gpu.gpa.free(whole);
            const halves = try self.rig.gpu.gpa.dupe(u8, try self.rig.bytes(self.halves, self.count() * 2));
            defer self.rig.gpu.gpa.free(halves);
            const quarters = try self.rig.bytes(self.out, self.count() * 2);
            if (!std.mem.eql(u8, whole, quarters)) return "four shares at four CTAs a head differ from the whole one-CTA launch's bytes";
            if (!std.mem.eql(u8, whole, halves)) return "two shares at two CTAs a head differ from the whole one-CTA launch's bytes";
        }
        const bytes = try self.rig.outputBytes();
        for (bytes[self.count() * 2 ..]) |b| if (b != 0xff) return "a row past n was written";
        const a = self.rig.gpu.gpa;
        const threads = contract.reference_threads.count(contract.reference_threads.maximum, heads);
        const per = dim * dim + 2 * self.n * dim;
        const scratch = try a.alloc(f64, threads * per);
        defer a.free(scratch);
        var jobs: [contract.reference_threads.maximum]Job = undefined;
        for (jobs[0..threads], 0..) |*job, i| {
            const mine = scratch[i * per ..][0..per];
            job.* = .{
                .case = self,
                .bytes = bytes,
                .lo = i,
                .stride = threads,
                .classes = at == .nonfinite,
                .state = mine[0 .. dim * dim],
                .want = mine[dim * dim ..][0 .. self.n * dim],
                .allow = mine[dim * dim + self.n * dim ..][0 .. self.n * dim],
            };
        }
        contract.reference_threads.run(Job, jobs[0..threads], .normal);
        var miss: Miss = .{};
        for (jobs[0..threads]) |job| {
            if (job.miss.at < miss.at) miss = job.miss;
            self.worst = @max(self.worst, job.worst);
        }
        if (miss.at != std.math.maxInt(usize)) {
            if (!self.control) std.debug.print("{s} n={d} output {d} (token {d}, head {d}): got {e}, the recurrence gives {e}\n", .{ name, self.n, miss.at, miss.at / (heads * dim), miss.at / dim % heads, miss.got, miss.want });
            return if (at == .nonfinite) "an output's class differs from the stated rule" else "an output leaves its float64 budget";
        }
        if (at == .shapes and self.n == served[served.len - 1].rows and !self.control)
            std.debug.print("INFO {s}: worst output at {d:.3} of its budget over {d} shapes\n", .{ name, self.worst, served.len });
        return null;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        const a = self.arena.allocator();
        self.allow = try a.alloc(f64, want.len);
        const state = try a.alloc(f64, dim * dim + 2 * self.n * dim);
        const mine = state[dim * dim ..];
        for (0..heads) |hd| {
            _ = self.head(hd, state[0 .. dim * dim], mine[0 .. self.n * dim], mine[self.n * dim ..]);
            // Gate 4's token is exact up to the norm's rsqrt and the one BF16 rounding of y / rms.
            if (self.fill == .stress) for (mine[0 .. self.n * dim], mine[self.n * dim ..][0 .. self.n * dim]) |w, *l| {
                l.* = u * (1 + 0x1p-10) * @abs(w) + 0x1p-133;
            };
            for (0..self.n) |t| for (0..dim) |j| {
                want[(t * heads + hd) * dim + j] = mine[t * dim + j];
                self.allow[(t * heads + hd) * dim + j] = mine[self.n * dim + t * dim + j];
            };
        }
        for (mag, want) |*m, w| m.* = @abs(w);
    }

    pub fn bounds(self: *Case, _: []const f64, _: []const f64, allow: []f64) !void {
        @memcpy(allow, self.allow);
    }

    /// Gate 4's one token: y = bf(0.0884) times the value row, its squares summed in `acc`.
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const q = bf(1 / @sqrt(@as(f64, dim)));
        var y: [dim]f64 = undefined;
        var squares: [dim]f64 = undefined;
        for (0..heads) |hd| {
            for (&y, &squares, 0..) |*e, *s, j| {
                e.* = bf(q * self.packed_[4096 + hd * dim + j]);
                s.* = h.narrow(e.* * e.*, acc);
            }
            const sum = h.narrow(contract.rows.sumIn(acc, order, &squares), acc);
            const inv: f32 = @floatCast(1 / @sqrt(sum / dim + 1e-6));
            for (y, 0..) |e, j| out[hd * dim + j] = bf(bf(self.weight[j] * bf(e * inv)) * 1.0);
        }
    }
};
