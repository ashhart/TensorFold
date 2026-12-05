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

/// One thread a head: the dot's chain counts 128, the rotation 192; the query side runs once, then every key.
fn aChain(s: c.Shape) usize {
    const per_key = 2 * 64 + 192 + 2 * 64;
    const per_row = per_key + 2 + 2;
    return 2 * 64 + 192 + s.rows * per_row + 16;
}

/// The attention's pointwise roundings at 8 keys: a few ulps a rsqrt; every key exponentiated twice.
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
        .attention => .{ .name = "h3 vae attention h3_vae_attention_il", .accum = .f32, .depth = aChain, .ops = aOps, .out = .f32, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "the softmax runs through fp32 exponentials and a running sum: fp32 stays near the value, fp16 does not" }, .served = &.{.{ .rows = 8, .n = dim, .k = 64 }}, .known = .{ .gate = .sums, .finding = "outputs whose float64 value is tens of ulps from zero read as exactly zero in the kernel across seeds: an absolute floor the term-magnitude bound cannot express (Metal's exp flushes weights under exp(-88) to zero)" } },
        .enc_conv => .{ .name = "h3 vae encoder conv h3_vae_enc_conv", .accum = .f32, .depth = convChain, .ops = 2, .out = .f32, .served = &.{.{ .rows = chans, .n = 1, .k = chans * 27 }} },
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

    /// The kernel's formula in float64: gate 1, 2 and 3's yardstick.
    pub fn reference(self: *Vae, want: []f64, mag: []f64) !void {
        return @import("metal_h3_vae_ref.zig").reference(self, want, mag);
    }

    /// Gate 4's simulation: the same sums in the accumulator and order the kernel uses.
    pub fn simulate(self: *Vae, acc: c.Accum, order: g.Order, out: []f64) !void {
        return @import("metal_h3_vae_ref.zig").simulate(self, acc, order, out);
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
