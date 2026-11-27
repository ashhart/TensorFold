//! MiniMax-H3 video VAE's fp32 Metal kernels under the contract: each against its formula in float64.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const h3k = @import("h3_kernels");
const rig_ = @import("rig.zig");
const bolt = @import("metal_bolt.zig");

const c = contract.spec;
const g = contract.gates;

pub const Which = enum { matmul, swiglu, rmsnorm, layernorm, postquant, unpatch, vextract, attention, enc_conv };

/// The decode ViT's dimensions at their extremes: dim 2,048, ffn 8,192, 24 latent channels.
pub const dim = 2048;
pub const ffn = 8192;
pub const chans = 24;
/// One voxel's decoded pixels: 3 colours x 4 frames x 16 x 16.
pub const head_block = 3 * 4 * 16 * 16;
/// Rows of a real piece at its cap and at its smallest edge tile.
pub const most_rows = 108 * 60 + 65;
pub const few_rows = 108 * 2 + 5;

fn kChain(s: c.Shape) usize {
    return s.k + 1;
}

/// A thread's strided terms, then the threadgroup's 8-level tree.
fn tgChain(s: c.Shape) usize {
    return (s.k + 255) / 256 + 8;
}

/// The mean pass, the variance pass, then rsqrt: each pass a strided sum and its tree.
fn lnChain(s: c.Shape) usize {
    // f32's mean error lives in every subtracted term: double the chain's room.
    return 8 * (tgChain(s) + 2 + tgChain(s)) + 24;
}

fn none(_: c.Shape) usize {
    return 0;
}

/// The encoder conv sums s.k terms plus its bias in one sequential fp32 chain per output.
fn convChain(s: c.Shape) usize {
    return s.k + 1;
}

fn qChain(_: c.Shape) usize {
    return 24 + 1;
}

/// The attention's sequential fp32 chains at one thread per head. Each of the dot's 64 terms rounds
/// its product and its add; every chain of 64 counts 128. The rotation rounds each element's
/// products and its combine, 192 a head. The query side once, then every key: squares, rotation, dot.
fn aChain(s: c.Shape) usize {
    const per_key = 2 * 64 + 192 + 2 * 64;
    const per_row = per_key + 2 + 2;
    return 2 * 64 + 192 + s.rows * per_row + 16;
}

/// The attention's pointwise roundings at its served shape (8 keys): each rsqrt costs a few ulps
/// and the kernel exponentiates every key twice, once for the running sum and once for the values.
const aOps: f64 = 2 + 4 * 8;

pub fn spec(w: Which) c.Spec {
    return switch (w) {
        .matmul => .{ .name = "h3 vae matmul h3_vae_matmul", .accum = .f32, .depth = kChain, .out = .f32, .served = &.{ .{ .rows = most_rows, .n = dim, .k = dim }, .{ .rows = few_rows, .n = 3 * dim, .k = dim }, .{ .rows = most_rows, .n = ffn, .k = dim } } },
        .swiglu => .{ .name = "h3 vae SwiGLU h3_vae_swiglu", .accum = .none, .depth = none, .ops = 16, .mids = 4, .out = .f32, .served = &.{.{ .rows = most_rows, .n = ffn, .k = 1 }} },
        .rmsnorm => .{ .name = "h3 vae rms norm h3_vae_rmsnorm", .accum = .f32, .depth = tgChain, .ops = 3, .out = .f32, .served = &.{ .{ .rows = most_rows, .n = dim, .k = dim }, .{ .rows = few_rows, .n = dim, .k = dim } } },
        .layernorm => .{ .name = "h3 vae layer norm h3_vae_layernorm", .accum = .f32, .depth = lnChain, .ops = 3, .out = .f32, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the mean and the variance pass through fp32 subtracts: fp32 sums stay near the value, fp16 does not" }, .served = &.{ .{ .rows = most_rows, .n = dim, .k = dim }, .{ .rows = few_rows, .n = dim, .k = dim } } },
        .postquant => .{ .name = "h3 vae post quant h3_vae_postquant", .accum = .f32, .depth = qChain, .out = .f32, .served = &.{ .{ .rows = most_rows, .n = chans, .k = chans }, .{ .rows = few_rows, .n = chans, .k = chans } } },
        .unpatch => .{ .name = "h3 vae un patch h3_vae_unpatch", .accum = .none, .depth = none, .ops = 2, .out = .f32, .served = &.{ .{ .rows = 2, .n = 2, .k = 2 }, .{ .rows = 1, .n = 1, .k = 1 } } },
        .vextract => .{ .name = "h3 vae v extract h3_vae_vextract", .accum = .none, .depth = none, .ops = 0, .out = .f32, .served = &.{ .{ .rows = most_rows, .n = dim, .k = 1 }, .{ .rows = few_rows, .n = dim, .k = 1 } } },
        .attention => .{ .name = "h3 vae attention h3_vae_attention_il", .accum = .f32, .depth = aChain, .ops = aOps, .out = .f32, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the softmax runs through fp32 exponentials and a running sum: fp32 stays near the value, fp16 does not" }, .served = &.{ .{ .rows = 8, .n = dim, .k = 64 } }, .known = .{ .gate = .sums, .finding = "weights under exp(-88) flush to zero in the kernel's expf, so outputs whose float64 value sits a few ulps above that underflow read as exactly zero: the term-magnitude bound cannot express the underflow's absolute floor" } },
        .enc_conv => .{ .name = "h3 vae encoder conv h3_vae_enc_conv", .accum = .f32, .depth = convChain, .ops = 2, .out = .f32, .served = &.{ .{ .rows = chans, .n = 1, .k = chans * 27 } } },
    };
}

/// The kernel `w` launches: its function name in h3_kernels' sources (vae.metal).
fn function(w: Which) []const u8 {
    return switch (w) {
        .matmul => "h3_vae_matmul",
        .swiglu => "h3_vae_swiglu",
        .rmsnorm => "h3_vae_rmsnorm",
        .layernorm => "h3_vae_layernorm",
        .postquant => "h3_vae_postquant",
        .unpatch => "h3_vae_unpatch",
        .vextract => "h3_vae_vextract",
        .attention => "h3_vae_attention_il",
        .enc_conv => "h3_vae_enc_conv",
    };
}

/// A planted control: the source edit that breaks one gate, proven red.
fn control(w: Which) ?bolt.Mut {
    return switch (w) {
        .matmul => .{ .name = "control: h3 vae matmul h3_vae_matmul, its last K step dropped", .find = "for (uint k = 0; k < K; k++) sum += x[k] * w[k];", .with = "for (uint k = 0; k + 1 < K; k++) sum += x[k] * w[k];", .gate = .shapes },
        .swiglu => .{ .name = "control: h3 vae SwiGLU h3_vae_swiglu, its gate and value swapped", .find = "const float gate = FUSED[r * 2 * F + f];", .with = "const float gate = FUSED[r * 2 * F + F + f];", .gate = .shapes },
        .rmsnorm => .{ .name = "control: h3 vae rms norm h3_vae_rmsnorm, its tree sums in half", .find = "if (tid < stride) red[tid] += red[tid + stride];", .with = "if (tid < stride) red[tid] += half(red[tid + stride]);", .gate = .sums },
        .layernorm => .{ .name = "control: h3 vae layer norm h3_vae_layernorm, its mean dropped", .find = "const float mean = red[0] / float(D);", .with = "const float mean = 0.0f * red[0] / float(D);", .gate = .shapes },
        .postquant => .{ .name = "control: h3 vae post quant h3_vae_postquant, its bias dropped", .find = "OUT[v * C + o] = sum + B[o];", .with = "OUT[v * C + o] = sum;", .gate = .shapes },
        .unpatch => .{ .name = "control: h3 vae un patch h3_vae_unpatch, its mean dropped", .find = "const float value = o * STD[c] + MEAN[c];", .with = "const float value = o * STD[c] + 0.0f * MEAN[c];", .gate = .shapes },
        .vextract => .{ .name = "control: h3 vae v extract h3_vae_vextract, its gate read instead of value", .find = "OUT[(h * rows + r) * hd + i] = QKV[r * 3 * dim + h * 3 * hd + 2 * hd + i];", .with = "OUT[(h * rows + r) * hd + i] = QKV[r * 3 * dim + h * 3 * hd + 0 * hd + i];", .gate = .shapes },
        .attention => .{ .name = "control: h3 vae attention h3_vae_attention_il, its query sums in half", .find = "for (uint i = 0; i < hd; i++) q_sq += q_raw[i] * q_raw[i];", .with = "for (uint i = 0; i < hd; i++) q_sq += half(q_raw[i] * q_raw[i]);", .gate = .sums },
        .enc_conv => .{ .name = "control: h3 vae encoder conv h3_vae_enc_conv, its bias dropped", .find = "float sum = B[co];", .with = "float sum = 0.0f * B[co];", .gate = .shapes },
    };
}
/// The inputs a VAE kernel reads: its shape and its tables.
pub const In = struct {
    rows: usize,
    n: usize,
    k: usize,
    a: []const f64 = &.{},
    b: []const f64 = &.{},
    d: []const f64 = &.{},
    e: []const f64 = &.{},
    qkv: []const f64 = &.{},
    rope_c: []const f64 = &.{},
    rope_s: []const f64 = &.{},
    proj: []const f64 = &.{},
    mean_v: []const f64 = &.{},
    std_v: []const f64 = &.{},
    conv_in: []const f64 = &.{},
    conv_w: []const f64 = &.{},
    conv_b: []const f64 = &.{},
};

pub const Vae = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    which: Which,
    pipe: mtl.Pipeline,
    mut: ?bolt.Mut = null,
    shape: c.Shape = undefined,
    arena: std.heap.ArenaAllocator,
    in: In = .{ .rows = 0, .n = 0, .k = 0 },
    bufs: [8]rig_.Ref = undefined,
    nbufs: usize = 0,
    outs: usize = 0,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, which: Which, mut: ?bolt.Mut) !Vae {
        const rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
        const src = if (mut) |m| try bolt.mutated(a, h3k.source, m) else h3k.source;
        defer if (mut != null) a.free(src);
        return .{ .a = a, .rig = rig, .which = which, .pipe = try rig_.pipeline(device, src, function(which)), .mut = mut, .arena = std.heap.ArenaAllocator.init(a) };
    }

    pub fn deinit(self: *Vae) void {
        self.rig.deinit();
        self.pipe.deinit();
        self.arena.deinit();
    }

    pub fn kernel(self: *Vae) g.Kernel {
        return .{ .spec = bolt.under(spec(self.which), self.mut), .ctx = self, .vt = &vt, .control = if (self.mut) |m| m.gate else null };
    }

    const vt = g.hooks(Vae);

    /// `n` fp32 values, uniform in [lo, hi), stress makes them small integers, plants put non-finites at 3 spots.
    pub fn values(self: *Vae, n: usize, lo: f64, hi: f64, fill: g.Fill, rng: std.Random, plant: bool) ![]f64 {
        const v = try self.arena.allocator().alloc(f64, n);
        for (v, 0..) |*x, i| {
            const r = lo + (hi - lo) * rng.float(f64);
            x.* = switch (fill) {
                .stress => @floatFromInt(@as(i64, @intFromFloat(@round(r * 8)))),
                else => r,
            };
            if (i % 61 == 7 and fill != .stress) x.* *= 6;
            x.* = @as(f32, @floatCast(x.*));
        }
        if (fill == .nonfinite and plant) {
            const at = [_]usize{ n / 3, n / 2, n - 1 };
            const put = [_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) };
            for (at, put) |p, x| v[p] = x;
        }
        return v;
    }

    /// Upload `v` as fp32, as an input.
    pub fn upload(self: *Vae, v: []const f64) !void {
        const al = self.arena.allocator();
        const f = try al.alloc(f32, v.len);
        for (f, v) |*o, x| o.* = @floatCast(x);
        self.bufs[self.nbufs] = try self.rig.input(std.mem.sliceAsBytes(f));
        self.nbufs += 1;
    }

    pub fn ints(self: *Vae, v: []const i32) !void {
        self.bufs[self.nbufs] = try self.rig.input(std.mem.sliceAsBytes(v));
        self.nbufs += 1;
    }

    pub fn output(self: *Vae, bytes: usize) !void {
        self.bufs[self.nbufs] = try self.rig.output(bytes);
        self.nbufs += 1;
    }

    /// Zero-filled f64 values, uploaded as fp32: an exact additive bias.
    fn zeros(self: *Vae, n: usize) ![]f64 {
        const v = try self.arena.allocator().alloc(f64, n);
        @memset(v, 0);
        return v;
    }

    pub fn prepare(self: *Vae, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.nbufs = 0;
        self.outs = 0;
        self.shape = shape;
        self.in = .{ .rows = shape.rows, .n = shape.n, .k = shape.k };
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const s = shape;
        switch (self.which) {
            .matmul => {
                if (s.rows == 0 or s.n == 0 or s.k == 0) return false;
                const lo: f64 = if (fill == .stress) -4 else -1;
                const x = try self.values(s.rows * s.k, lo, -lo, fill, rng, true);
                const w = try self.values(s.n * s.k, lo, -lo, fill, rng, false);
                const b = if (fill == .stress) try self.zeros(s.n) else try self.values(s.n, -0.5, 0.5, .random, rng, false);
                self.in.a = x;
                self.in.b = w;
                self.in.d = b;
                try self.upload(x);
                try self.upload(w);
                try self.upload(b);
                try self.output(s.rows * s.n * 4);
                self.outs = s.rows * s.n;
            },
            .swiglu => {
                if (s.rows == 0 or s.n == 0) return false;
                const fused = try self.values(s.rows * 2 * s.n, -3, 3, fill, rng, true);
                self.in.a = fused;
                try self.upload(fused);
                try self.output(s.rows * s.n * 4);
                self.outs = s.rows * s.n;
            },
            .rmsnorm => {
                if (s.rows == 0 or s.k != s.n) return false;
                // gate 4: same-sign small values, so the sum of squares stays exact in fp32
                const x = try self.values(s.rows * s.n, 0, 2, fill, rng, true);
                const w = try self.values(s.n, 0.5, 1.5, .random, rng, false);
                self.in.a = x;
                self.in.d = w;
                try self.upload(x);
                try self.upload(w);
                try self.output(s.rows * s.n * 4);
                self.outs = s.rows * s.n;
            },
            .layernorm => {
                if (s.rows == 0 or s.k != s.n) return false;
                const x = try self.values(s.rows * s.n, 0, 2, fill, rng, true);
                const w = try self.values(s.n, 0.5, 1.5, fill, rng, false);
                const b = try self.values(s.n, -0.5, 0.5, fill, rng, false);
                self.in.a = x;
                self.in.d = w;
                self.in.e = b;
                try self.upload(x);
                try self.upload(w);
                try self.upload(b);
                try self.output(s.rows * s.n * 4);
                self.outs = s.rows * s.n;
            },
            .postquant => {
                if (s.rows == 0 or s.k != chans or s.n != chans) return false;
                const lo: f64 = if (fill == .stress) -4 else -1;
                const x = try self.values(s.rows * s.k, lo, -lo, fill, rng, true);
                const w = try self.values(s.n * s.k, lo, -lo, fill, rng, false);
                const b = if (fill == .stress) try self.zeros(s.n) else try self.values(s.n, -0.5, 0.5, .random, rng, false);
                self.in.a = x;
                self.in.b = w;
                self.in.d = b;
                try self.upload(x);
                try self.upload(w);
                try self.upload(b);
                try self.output(s.rows * s.n * 4);
                self.outs = s.rows * s.n;
            },
            .unpatch => {
                // shape: rows = the clip's latent frames, n = latent rows, k = latent cols
                const frames = s.rows * 4;
                const out_h = s.n * 16;
                const out_w = s.k * 16;
                if (s.rows == 0 or s.n == 0 or s.k == 0) return false;
                const lo: f64 = if (fill == .stress) -4 else -1;
                const voxels = s.rows * s.n * s.k;
                const proj = try self.values(voxels * head_block, lo, -lo, fill, rng, true);
                const mean_v = try self.values(3, 0, 1, fill, rng, false);
                const std_v = try self.values(3, 0.5, 1.5, fill, rng, false);
                self.in.proj = proj;
                self.in.mean_v = mean_v;
                self.in.std_v = std_v;
                try self.upload(proj);
                try self.upload(mean_v);
                try self.upload(std_v);
                try self.output(frames * out_h * out_w * 3 * 4);
                self.outs = frames * out_h * out_w * 3;
            },
            .vextract => {
                if (s.rows == 0 or s.n != dim) return false;
                const qkv = try self.values(s.rows * 3 * dim, -3, 3, fill, rng, true);
                self.in.qkv = qkv;
                try self.upload(qkv);
                try self.output(s.rows * dim * 4);
                self.outs = s.rows * dim;
            },
            .attention => {
                if (s.rows == 0 or s.n != dim or s.k != 64) return false;
                const qkv = try self.values(s.rows * 3 * dim, -3, 3, fill, rng, true);
                // one buffer: the cosines of every row, then the sines
                const rope_c = try self.values(s.rows * 48, -1, 1, fill, rng, false);
                const rope_s = try self.values(s.rows * 48, -1, 1, fill, rng, false);
                const rope = try self.arena.allocator().alloc(f64, s.rows * 96);
                @memcpy(rope[0 .. s.rows * 48], rope_c);
                @memcpy(rope[s.rows * 48 ..], rope_s);
                self.in.qkv = qkv;
                self.in.rope_c = rope_c;
                self.in.rope_s = rope_s;
                try self.upload(qkv);
                try self.upload(rope);
                try self.output(s.rows * dim * 4);
                self.outs = s.rows * dim;
            },
            .enc_conv => {
                if (s.rows == 0 or s.k != chans * 27) return false;
                // stress goes same-sign: 648 mixed-sign int products cancel and never leave fp16's exact range
                const lo: f64 = if (fill == .stress) 0 else -1;
                const hi: f64 = if (fill == .stress) 4 else 1;
                const in_v = try self.values(chans * 2 * 4 * 4, lo, hi, fill, rng, true);
                const w_v = try self.values(s.rows * chans * 27, lo, hi, fill, rng, false);
                const b_v = if (fill == .stress) try self.zeros(s.rows) else try self.values(s.rows, -0.5, 0.5, .random, rng, false);
                self.in.conv_in = in_v;
                self.in.conv_w = w_v;
                self.in.conv_b = b_v;
                try self.upload(in_v);
                try self.upload(w_v);
                try self.upload(b_v);
                try self.output(s.rows * 2 * 4 * 4 * 4);
                self.outs = s.rows * 2 * 4 * 4;
            },
        }
        return true;
    }

    pub fn run(self: *Vae) !void {
        const s = self.shape;
        const p = self.rig.begin();
        const e = p.e;
        e.setPipeline(self.pipe);
        switch (self.which) {
            .matmul => {
                for (0..4) |i| self.bind(e, i, i);
                e.setValue([4]u32{ @intCast(s.rows), @intCast(s.k), @intCast(s.n), 0 }, 4);
                e.dispatchThreads(mtl.Size.of(@intCast(s.n), @intCast(s.rows), 1), mtl.Size.of(64, 1, 1));
            },
            .swiglu => {
                self.bind(e, 0, 0);
                self.bind(e, 1, 1);
                e.setValue([1]u32{@intCast(s.n)}, 2);
                e.dispatchThreads(mtl.Size.of(@intCast(s.n), @intCast(s.rows), 1), mtl.Size.of(64, 1, 1));
            },
            .rmsnorm => {
                self.bind(e, 0, 0);
                self.bind(e, 1, 1);
                self.bind(e, 2, 2);
                e.setValue([1]u32{@intCast(s.n)}, 3);
                e.dispatchGroups(mtl.Size.of(@intCast(s.rows), 1, 1), mtl.Size.of(256, 1, 1));
            },
            .layernorm => {
                for (0..4) |i| self.bind(e, i, i);
                e.setValue([1]u32{@intCast(s.n)}, 4);
                e.dispatchGroups(mtl.Size.of(@intCast(s.rows), 1, 1), mtl.Size.of(256, 1, 1));
            },
            .postquant => {
                for (0..4) |i| self.bind(e, i, i);
                e.setValue([2]u32{ @intCast(s.rows), @intCast(s.n) }, 4);
                e.dispatchThreads(mtl.Size.of(@intCast(s.n * s.rows), 1, 1), mtl.Size.of(256, 1, 1));
            },
            .unpatch => {
                for (0..4) |i| self.bind(e, i, i);
                const out_w = s.k * 16;
                const out_h = s.n * 16;
                const frames = s.rows * 4;
                e.setValue([5]u32{ @intCast(s.rows), @intCast(s.n), @intCast(s.k), @intCast(out_w * 3), head_block }, 4);
                e.dispatchThreads(mtl.Size.of(@intCast(out_w * 3 * out_h * frames), 1, 1), mtl.Size.of(256, 1, 1));
            },
            .vextract => {
                self.bind(e, 0, 0);
                self.bind(e, 1, 1);
                e.setValue([1]u32{@intCast(s.rows)}, 2);
                e.dispatchThreads(mtl.Size.of(@intCast(s.n), @intCast(s.rows), 1), mtl.Size.of(64, 1, 1));
            },
            .attention => {
                self.bind(e, 0, 0);
                self.bind(e, 2, 1);
                self.bind(e, 1, 2);
                e.setValue([2]u32{ @intCast(s.rows), 0 }, 3);
                e.dispatchThreads(mtl.Size.of(@intCast(s.rows * 32), 1, 1), mtl.Size.of(1, 1, 1));
            },
            .enc_conv => {
                for (0..4) |i| self.bind(e, i, i);
                e.setValue([12]u32{ @intCast(chans), 2, 4, 4, @intCast(s.rows), 1, 1, 1, 1, 1, 1, 1 }, 4);
                e.dispatchThreads(mtl.Size.of(@intCast(s.rows), 4, 8), mtl.Size.of(1, 1, 1));
            },
        }
        try self.rig.finish(p);
    }

    pub fn bind(self: *Vae, e: mtl.ComputeEncoder, i: usize, at: usize) void {
        e.setBuffer(self.bufs[i].buf, self.bufs[i].off, @intCast(at));
    }

    pub fn count(self: *Vae) usize {
        return self.outs;
    }

    /// One row's rotary applied to a normalized head: the kernel's RoPE half-split form in float64.
    fn rotated(self: *Vae, base: usize, rstd: f64, row: usize, v_at: usize, out: []f64) void {
        _ = v_at;
        const hd = 64;
        const half = 24;
        for (0..hd) |i| {
            if (i < 48) {
                const fi = i % half;
                const cos_v = self.in.rope_c[row * 48 + fi];
                const sin_v = self.in.rope_s[row * 48 + fi];
                if (i < half) {
                    out[i] = self.in.qkv[base + i] * rstd * cos_v - self.in.qkv[base + i + half] * rstd * sin_v;
                } else {
                    out[i] = self.in.qkv[base + i] * rstd * cos_v + self.in.qkv[base + i - half] * rstd * sin_v;
                }
            } else {
                out[i] = self.in.qkv[base + i] * rstd;
            }
        }
    }

    /// The kernel's formula in float64: gate 1, 2 and 3's yardstick.
    pub fn reference(self: *Vae, want: []f64, mag: []f64) !void {
        const s = self.shape;
        switch (self.which) {
            .matmul => {
                for (0..s.rows) |r| for (0..s.n) |n| {
                    var sum: f64 = 0;
                    var m: f64 = 0;
                    for (0..s.k) |k| {
                        const t = self.in.a[r * s.k + k] * self.in.b[n * s.k + k];
                        sum += t;
                        m += @abs(t);
                    }
                    want[r * s.n + n] = sum + self.in.d[n];
                    mag[r * s.n + n] = m + @abs(self.in.d[n]);
                };
            },
            .swiglu => {
                for (0..s.rows) |r| for (0..s.n) |f| {
                    const gate = self.in.a[r * 2 * s.n + f];
                    const val = self.in.a[r * 2 * s.n + s.n + f];
                    want[r * s.n + f] = val * gate / (1 + @exp(-gate));
                    mag[r * s.n + f] = @abs(val * gate) + 0.5 * @abs(val);
                };
            },
            .rmsnorm => {
                var sq: f64 = 0;
                _ = &sq;
                for (0..s.rows) |r| {
                    var m: f64 = 0;
                    for (0..s.n) |i| {
                        const t = self.in.a[r * s.n + i];
                        sq = t * t;
                        m += sq;
                    }
                    const inv = 1 / @sqrt(m / @as(f64, @floatFromInt(s.n)) + 1e-5);
                    for (0..s.n) |i| {
                        const x = self.in.a[r * s.n + i];
                        want[r * s.n + i] = x * inv * self.in.d[i];
                        mag[r * s.n + i] = @abs(x * inv * self.in.d[i]);
                    }
                }
            },
            .layernorm => {
                for (0..s.rows) |r| {
                    var mean: f64 = 0;
                    for (0..s.n) |i| mean += self.in.a[r * s.n + i];
                    mean /= @as(f64, @floatFromInt(s.n));
                    var m2: f64 = 0;
                    for (0..s.n) |i| {
                        const t = self.in.a[r * s.n + i] - mean;
                        m2 += t * t;
                    }
                    const rstd = 1 / @sqrt(m2 / @as(f64, @floatFromInt(s.n)) + 1e-5);
                    for (0..s.n) |i| {
                        const x = self.in.a[r * s.n + i];
                        want[r * s.n + i] = (x - mean) * rstd * self.in.d[i] + self.in.e[i];
                        mag[r * s.n + i] = (@abs(x) + @abs(mean)) * rstd * @abs(self.in.d[i]) + @abs(self.in.e[i]);
                    }
                }
            },
            .postquant => {
                for (0..s.rows) |v| for (0..s.n) |o| {
                    var sum: f64 = 0;
                    var m: f64 = 0;
                    for (0..s.k) |i| {
                        const t = self.in.a[v * s.k + i] * self.in.b[o * s.k + i];
                        sum += t;
                        m += @abs(t);
                    }
                    want[v * s.n + o] = sum + self.in.d[o];
                    mag[v * s.n + o] = m + @abs(self.in.d[o]);
                };
            },
            .unpatch => {
                const out_h = s.n * 16;
                const out_w = s.k * 16;
                const frames = s.rows * 4;
                for (0..frames) |f| {
                    const t = f / 4;
                    const dt = f % 4;
                    for (0..out_h) |row| {
                        const hh = row / 16;
                        const dh = row % 16;
                        for (0..out_w) |col| {
                            const ww = col / 16;
                            const dw = col % 16;
                            const v = (t * s.n + hh) * s.k + ww;
                            for (0..3) |ch| {
                                const o = self.in.proj[v * head_block + ch * 1024 + dt * 256 + dh * 16 + dw];
                                const value = (o * self.in.std_v[ch] + self.in.mean_v[ch]) * 255.0;
                                const at = (f * out_h + row) * out_w * 3 + col * 3 + ch;
                                want[at] = value;
                                mag[at] = (@abs(o) * self.in.std_v[ch] + @abs(self.in.mean_v[ch])) * 255.0;
                            }
                        }
                    }
                }
            },
            .vextract => {
                const hd = 64;
                const heads = 32;
                for (0..s.rows) |r| {
                    for (0..heads) |h| {
                        for (0..hd) |i| {
                            const value = self.in.qkv[r * 3 * dim + h * 3 * hd + 2 * hd + i];
                            const at = (h * s.rows + r) * hd + i;
                            want[at] = value;
                            mag[at] = @abs(value);
                        }
                    }
                }
            },
            .attention => {
                const hd = 64;
                const heads = 32;
                const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
                for (0..s.rows) |r| {
                    for (0..heads) |head| {
                        const base = r * 3 * dim + head * 3 * hd;
                        var q_sq: f64 = 0;
                        for (0..hd) |i| q_sq += self.in.qkv[base + i] * self.in.qkv[base + i];
                        const q_rstd = 1 / @sqrt(q_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                        var q_rot: [64]f64 = undefined;
                        self.rotated(base, q_rstd, r, 0, &q_rot);
                        var gmax: f64 = -std.math.inf(f64);
                        var dots: [512]f64 = undefined;
                        var dots_err: f64 = 0;
                        for (0..s.rows) |k| {
                            const kbase = k * 3 * dim + head * 3 * hd + hd;
                            var k_sq: f64 = 0;
                            for (0..hd) |i| k_sq += self.in.qkv[kbase + i] * self.in.qkv[kbase + i];
                            const k_rstd = 1 / @sqrt(k_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                            var k_rot: [64]f64 = undefined;
                            self.rotated(kbase, k_rstd, k, 0, &k_rot);
                            var dot: f64 = 0;
                            for (0..hd) |i| {
                                dot += q_rot[i] * k_rot[i];
                                dots_err += @abs(q_rot[i] * k_rot[i]);
                            }
                            dots[k] = dot * scale;
                            if (dots[k] > gmax) gmax = dots[k];
                        }
                        var denom: f64 = 0;
                        var denom_mag: f64 = 0;
                        for (0..s.rows) |k| {
                            denom += @exp(dots[k] - gmax);
                            denom_mag += @abs(dots[k] - gmax) + 1;
                        }
                        // one dot's error scale: the rounding noise that shifts every exponent
                        const dots_mag = dots_err * scale;
                        for (0..hd) |i| {
                            var acc: f64 = 0;
                            var m: f64 = 0;
                            for (0..s.rows) |k| {
                                const wgt = @exp(dots[k] - gmax);
                                const term = wgt * self.in.qkv[k * 3 * dim + head * 3 * hd + 2 * hd + i];
                                acc += term;
                                m += @abs(term);
                            }
                            const value = if (denom > 0) acc / denom else 0;
                            const at = r * dim + head * hd + i;
                            want[at] = value;
                            // the value sum's terms, the running sum's error, and the exponents'
                            // own error (a dot's rounding shifts every weight multiplicatively)
                            mag[at] = m / @abs(denom)
                                + @abs(value) * (denom_mag / @abs(denom))
                                + dots_mag * m / @abs(denom);
                        }
                    }
                }
            },
            .enc_conv => {
                // the reference convolves the padded stream: causal temporal, then one ring of spatial padding
                const t = 2;
                const h = 4;
                const w = 4;
                const tp = t + 2;
                const hp = h + 2;
                const wp = w + 2;
                var padded: [chans * 4 * 6 * 6]f64 = undefined;
                @memset(&padded, 0);
                for (0..chans) |ci| {
                    for (0..t) |tt| {
                        for (0..h) |hh| {
                            for (0..w) |ww| {
                                padded[((ci * tp) + (tt + 2)) * hp * wp + (hh + 1) * wp + (ww + 1)] = self.in.conv_in[((ci * t) + tt) * h * w + hh * w + ww];
                            }
                        }
                    }
                }
                const out_t = (tp - 3) + 1;
                const out_h2 = (hp - 3) + 1;
                const out_w2 = (wp - 3) + 1;
                for (0..s.rows) |co| {
                    for (0..out_t) |ot| {
                        for (0..out_h2) |oh| {
                            for (0..out_w2) |ow| {
                                var sum: f64 = self.in.conv_b[co];
                                var m: f64 = @abs(self.in.conv_b[co]);
                                for (0..chans) |ci| {
                                    for (0..3) |ktt| {
                                        const tt = ot + ktt;
                                        if (tt < 2) continue;
                                        const stt = tt - 2;
                                        if (stt >= t) continue;
                                        for (0..3) |khh| {
                                            for (0..3) |kww| {
                                                const ii = ((ci * tp) + tt) * hp * wp + (oh + khh) * wp + (ow + kww);
                                                const wi = ((co * chans + ci) * 3 + ktt) * 9 + khh * 3 + kww;
                                                const term = padded[ii] * self.in.conv_w[wi];
                                                sum += term;
                                                m += @abs(term);
                                            }
                                        }
                                    }
                                }
                                const at = ((co * out_t) + ot) * out_h2 * out_w2 + oh * out_w2 + ow;
                                want[at] = sum;
                                mag[at] = m;
                            }
                        }
                    }
                }
            },
        }
    }
    /// Gate 4's simulation: the same sums in the accumulator and order the kernel uses.
    pub fn simulate(self: *Vae, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = self.shape;
        switch (self.which) {
            .matmul, .postquant => {
                for (0..s.rows * s.n) |i| out[i] = 0;
                for (0..s.rows) |r| for (0..s.n) |n| {
                    const t = self.arena.allocator().alloc(f64, s.k) catch return error.OutOfMemory;
                    defer self.arena.allocator().free(t);
                    for (t, 0..) |*v, k| v.* = self.in.a[r * s.k + k] * self.in.b[n * s.k + k];
                    out[r * s.n + n] = @import("contract").rows.sumIn(acc, order, t) + self.in.d[n];
                };
            },
            .rmsnorm => {
                for (0..s.rows * s.n) |i| out[i] = 0;
                for (0..s.rows) |r| {
                    const full = self.arena.allocator().alloc(f64, s.n) catch return error.OutOfMemory;
                    defer self.arena.allocator().free(full);
                    for (full, 0..) |*v, i| v.* = self.in.a[r * s.n + i] * self.in.a[r * s.n + i];
                    const ss = @import("contract").rows.sumIn(acc, order, full);
                    const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(s.n)) + 1e-5);
                    for (0..s.n) |i| {
                        const x = self.in.a[r * s.n + i];
                        const w = self.in.d[i];
                        out[r * s.n + i] = x * inv * w;
                    }
                }
            },
            .layernorm => {
                for (0..s.rows * s.n) |i| out[i] = 0;
                for (0..s.rows) |r| {
                    const row = self.in.a[r * s.n .. r * s.n + s.n];
                    const mean = @import("contract").rows.sumIn(acc, order, row) / @as(f64, @floatFromInt(s.n));
                    const cent = self.arena.allocator().alloc(f64, s.n) catch return error.OutOfMemory;
                    defer self.arena.allocator().free(cent);
                    for (cent, 0..) |*v, i| v.* = (row[i] - mean) * (row[i] - mean);
                    const m2sum = @import("contract").rows.sumIn(acc, order, cent);
                    const inv = 1 / @sqrt(m2sum / @as(f64, @floatFromInt(s.n)) + 1e-5);
                    for (0..s.n) |i| {
                        const x = self.in.a[r * s.n + i];
                        out[r * s.n + i] = (x - mean) * inv * self.in.d[i] + self.in.e[i];
                    }
                }
            },
            .swiglu => {
                for (0..s.rows * s.n) |i| out[i] = self.in.a[i];
            },
            .unpatch, .vextract => {
                // the sums gate skips these: .none accumulation means it never calls this
                @memset(out, 0);
            },
            .enc_conv => {
                // the kernel's one sequential fp32 chain per output: bias, then s.k products
                const t = 2;
                const h = 4;
                const w = 4;
                const tp = t + 2;
                const hp = h + 2;
                const wp = w + 2;
                // one rounding of v in the asked accumulator, through rows' single-term sum
                const rr = struct {
                    fn r(a: c.Accum, v: f64) f64 {
                        if (a == .f32) return @as(f32, @floatCast(v));
                        var one = [1]f64{v};
                        return contract.rows.sumIn(a, .sequential, &one);
                    }
                }.r;
                var padded: [chans * 4 * 6 * 6]f64 = undefined;
                @memset(&padded, 0);
                for (0..chans) |ci| {
                    for (0..t) |tt| {
                        for (0..h) |hh| {
                            for (0..w) |ww| {
                                padded[((ci * tp) + (tt + 2)) * hp * wp + (hh + 1) * wp + (ww + 1)] = self.in.conv_in[((ci * t) + tt) * h * w + hh * w + ww];
                            }
                        }
                    }
                }
                const out_t = (tp - 3) + 1;
                const out_h2 = (hp - 3) + 1;
                const out_w2 = (wp - 3) + 1;
                for (0..s.rows) |co| {
                    for (0..out_t) |ot| {
                        for (0..out_h2) |oh| {
                            for (0..out_w2) |ow| {
                                var sum: f64 = self.in.conv_b[co];
                                for (0..chans) |ci| {
                                    for (0..3) |ktt| {
                                        const tt = ot + ktt;
                                        if (tt < 2) continue;
                                        const stt = tt - 2;
                                        if (stt >= t) continue;
                                        for (0..3) |khh| {
                                            for (0..3) |kww| {
                                                const ii = ((ci * tp) + tt) * hp * wp + (oh + khh) * wp + (ow + kww);
                                                const wi = ((co * chans + ci) * 3 + ktt) * 9 + khh * 3 + kww;
                                                sum = rr(acc, sum + padded[ii] * self.in.conv_w[wi]);
                                            }
                                        }
                                    }
                                }
                                const at = ((co * out_t) + ot) * out_h2 * out_w2 + oh * out_w2 + ow;
                                out[at] = sum;
                            }
                        }
                    }
                }
            },
            .attention => {
                const hd = 64;
                const heads = 32;
                // one rounding of v in the asked accumulator, through rows' single-term sum
                const f32r = struct {
                    fn r(a: c.Accum, v: f64) f64 {
                        if (a == .f32) return @as(f32, @floatCast(v));
                        var one = [1]f64{v};
                        return contract.rows.sumIn(a, .sequential, &one);
                    }
                }.r;
                const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
                const rows_n = s.rows;
                for (0..rows_n) |r| {
                    for (0..heads) |head| {
                        const base = r * 3 * dim + head * 3 * hd;
                        var q_sq: f64 = 0;
                        for (0..hd) |i| q_sq = f32r(acc, q_sq + self.in.qkv[base + i] * self.in.qkv[base + i]);
                        const q_rstd = 1 / @sqrt(q_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                        var q_rot: [64]f64 = undefined;
                        self.rotated(base, q_rstd, r, 0, &q_rot);
                        var gmax: f64 = -std.math.inf(f64);
                        var dots: [512]f64 = undefined;
                        for (0..rows_n) |k| {
                            const kbase = k * 3 * dim + head * 3 * hd + hd;
                            var k_sq: f64 = 0;
                            for (0..hd) |i| k_sq = f32r(acc, k_sq + self.in.qkv[kbase + i] * self.in.qkv[kbase + i]);
                            const k_rstd = 1 / @sqrt(k_sq / @as(f64, @floatFromInt(hd)) + 1e-5);
                            var k_rot: [64]f64 = undefined;
                            self.rotated(kbase, k_rstd, k, 0, &k_rot);
                            var dot: f64 = 0;
                            for (0..hd) |i| dot = f32r(acc, dot + q_rot[i] * k_rot[i]);
                            dots[k] = f32r(acc, dot * scale);
                            if (dots[k] > gmax) gmax = dots[k];
                        }
                        var denom: f64 = 0;
                        for (0..rows_n) |k| denom = f32r(acc, denom + @exp(dots[k] - gmax));
                        for (0..hd) |i| {
                            var wsum: f64 = 0;
                            for (0..rows_n) |k| {
                                const wgt = @exp(dots[k] - gmax);
                                wsum = f32r(acc, wsum + wgt * self.in.qkv[k * 3 * dim + head * 3 * hd + 2 * hd + i]);
                            }
                            out[r * dim + head * hd + i] = if (denom > 0) wsum / denom else 0;
                        }
                    }
                }
            },
        }
    }
};

/// Every H3 video VAE kernel: metal_main.zig's registration.
pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    list: std.ArrayList(*Vae) = .empty,

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for (std.enums.values(Which)) |w| {
            if (only) |o| if (std.mem.indexOf(u8, spec(w).name, o) == null) continue;
            try s.add(w, null);
            if (control(w)) |m| try s.add(w, m);
        }
    }

    fn add(s: *Suite, w: Which, mut: ?bolt.Mut) !void {
        const x = try s.a.create(Vae);
        errdefer s.a.destroy(x);
        x.* = try Vae.init(s.a, s.device, s.queue, w, mut);
        errdefer x.deinit();
        try @import("contract").register(s.a, &s.list, &s.kernels, x, x.kernel());
    }

    pub fn deinit(s: *Suite) void {
        for (s.list.items) |x| {
            x.deinit();
            s.a.destroy(x);
        }
        s.list.deinit(s.a);
    }
};
