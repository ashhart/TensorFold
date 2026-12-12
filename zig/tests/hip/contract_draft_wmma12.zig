//! Numerical, replacement and negative-control contracts for DFlash2 fused drafter and gfx12 WMMA operators.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const draft = hip.launches.draft;
const affine_l = hip.launches.affine;
const aw12 = hip.launches.affine_wmma12;

const hd = draft.head;
const heads = 16;
const kv_heads = 2;
const kv_width = kv_heads * hd;
const conv_group = 16;
const block = 8;
const ring_rows = 64;
const layers = 2;
const eps: f32 = 1e-6;
const theta: f32 = 10000000.0;

pub const Kind = enum {
    gather_pass,
    ring_put_pass,
    absorb_kv,
    absorb_kv_pass,
    qk_rope,
    dyn_conv_rms,
    attn_wmma12,
    attn_wmma12_rope,
    affine_wmma12,
    affine_wmma12_pair,
    affine_wmma12_dynconv,
    affine_wmma12_rms_dynconv,
    affine_wmma12_n1_rms_dynconv,
};

pub const Reg = struct { kind: Kind, control: bool = false };

/// Portable DFlash2 fused drafter replacements (all RDNA/CDNA GPUs) and their planted gate-3 controls.
pub const registrations = [_]Reg{
    .{ .kind = .gather_pass },    .{ .kind = .gather_pass, .control = true },
    .{ .kind = .ring_put_pass },  .{ .kind = .ring_put_pass, .control = true },
    .{ .kind = .absorb_kv },      .{ .kind = .absorb_kv, .control = true },
    .{ .kind = .absorb_kv_pass }, .{ .kind = .absorb_kv_pass, .control = true },
    .{ .kind = .qk_rope },        .{ .kind = .qk_rope, .control = true },
    .{ .kind = .dyn_conv_rms },   .{ .kind = .dyn_conv_rms, .control = true },
};

/// Opt-in gfx12 WMMA DFlash2 drafter replacements and planted gate-3 controls (TF_HIP_DRAFT_WMMA=1).
pub const gfx12_registrations = [_]Reg{
    .{ .kind = .attn_wmma12 },                  .{ .kind = .attn_wmma12, .control = true },
    .{ .kind = .attn_wmma12_rope },             .{ .kind = .attn_wmma12_rope, .control = true },
    .{ .kind = .affine_wmma12 },                .{ .kind = .affine_wmma12, .control = true },
    .{ .kind = .affine_wmma12_pair },           .{ .kind = .affine_wmma12_pair, .control = true },
    .{ .kind = .affine_wmma12_dynconv },        .{ .kind = .affine_wmma12_dynconv, .control = true },
    .{ .kind = .affine_wmma12_rms_dynconv },    .{ .kind = .affine_wmma12_rms_dynconv, .control = true },
    .{ .kind = .affine_wmma12_n1_rms_dynconv }, .{ .kind = .affine_wmma12_n1_rms_dynconv, .control = true },
};

fn none(_: c.Shape) usize {
    return 0;
}

fn affineDepth(s: c.Shape) usize {
    return @min(s.k, 128) + 2 * (s.k / 32) + 8;
}

fn attnDepth(_: c.Shape) usize {
    return hd + 2 * (draft.chunk / 4 + 5 + 4 + draft.chunks) + 4;
}

const exact_rule = "every output matches the replaced baseline bytes; NaN wherever the baseline gives NaN";
const wmma_attn_why = "opt-in TF_HIP_DRAFT_WMMA=1: FP16 WMMA Q/K/P tiles; tolerance-bounded vs scalar fp32 attention";
const pass_shapes = [_]c.Shape{ .{ .rows = 8, .n = 1, .k = 256 }, .{ .rows = 16, .n = 1, .k = 512 } };
const kv_shapes = [_]c.Shape{ .{ .rows = 8, .n = kv_heads, .k = hd }, .{ .rows = 16, .n = kv_heads, .k = hd } };
const qk_shapes = [_]c.Shape{ .{ .rows = 8, .n = heads, .k = hd }, .{ .rows = 16, .n = heads, .k = hd } };
const conv_shapes = [_]c.Shape{ .{ .rows = 8, .n = 1, .k = 512 }, .{ .rows = 16, .n = 1, .k = 1024 } };
const attn_shapes = [_]c.Shape{ .{ .rows = 8, .n = heads, .k = 64 }, .{ .rows = 16, .n = heads, .k = 64 } };
const tile_shapes = [_]c.Shape{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 24, .n = 512, .k = 1024 } };
const pair_shapes = [_]c.Shape{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 24, .n = 256, .k = 1024 } };
const dyn_shapes = [_]c.Shape{ .{ .rows = 8, .n = 256, .k = 1024 }, .{ .rows = 16, .n = 256, .k = 1024 } };

fn label(r: Reg) []const u8 {
    if (r.control) return switch (r.kind) {
        .gather_pass => "control: tf_draft_gather_pass shifts stream 1 start row",
        .ring_put_pass => "control: tf_draft_ring_put_pass shifts stream 1 write slot",
        .absorb_kv => "control: tf_draft_absorb_kv shifts ring write slot",
        .absorb_kv_pass => "control: tf_draft_absorb_kv_pass shifts ring layer stride",
        .qk_rope => "control: tf_draft_qk_rope shifts position table by one row",
        .dyn_conv_rms => "control: tf_draft_dyn_conv_rms drops the residual",
        .attn_wmma12 => "control: tf_draft_attn_wmma12 reads the ring's other layer",
        .attn_wmma12_rope => "control: tf_draft_attn_wmma12_rope_bf16 reads the ring's other layer",
        .affine_wmma12 => "control: tf_affine_wmma12 reads input x shifted by one row",
        .affine_wmma12_pair => "control: tf_affine_wmma12_pair swaps gate and up projections",
        .affine_wmma12_dynconv => "control: tf_affine_wmma12_m1_dynconv uses branch-1 base for branch-0",
        .affine_wmma12_rms_dynconv => "control: tf_affine_wmma12_m1_rms_dynconv drops the residual",
        .affine_wmma12_n1_rms_dynconv => "control: tf_affine_wmma12_m1_n1_rms_dynconv drops the residual",
    };
    return switch (r.kind) {
        .gather_pass => "hip tf_draft_gather_pass (replaces batched tf_draft_gather)",
        .ring_put_pass => "hip tf_draft_ring_put_pass (replaces batched tf_draft_ring_put)",
        .absorb_kv => "hip tf_draft_absorb_kv (replaces tf_qk_rope + tf_draft_ring_put)",
        .absorb_kv_pass => "hip tf_draft_absorb_kv_pass (replaces per-layer tf_draft_absorb_kv)",
        .qk_rope => "hip tf_draft_qk_rope (replaces split Q and K tf_qk_rope)",
        .dyn_conv_rms => "hip tf_draft_dyn_conv_rms (replaces tf_draft_dyn_conv + mask_rows + rms)",
        .attn_wmma12 => "hip tf_draft_attn_wmma12 (opt-in TF_HIP_DRAFT_WMMA=1)",
        .attn_wmma12_rope => "hip tf_draft_attn_wmma12_rope_bf16 (replaces qk_rope + attn_wmma12_bf16)",
        .affine_wmma12 => "hip tf_affine_wmma12 (opt-in gfx12 4-bit MLX tile + packed_w12)",
        .affine_wmma12_pair => "hip tf_affine_wmma12_pair (replaces group affine_wmma12 + tf_silu_mul)",
        .affine_wmma12_dynconv => "hip tf_affine_wmma12_m1_dynconv (replaces conv proj + tf_draft_dyn_conv)",
        .affine_wmma12_rms_dynconv => "hip tf_affine_wmma12_m1_rms_dynconv (cooperative fused conv+rms+dynconv)",
        .affine_wmma12_n1_rms_dynconv => "hip tf_affine_wmma12_m1_n1_rms_dynconv (cooperative fused n1+rms+dynconv)",
    };
}

pub fn spec(r: Reg) c.Spec {
    return switch (r.kind) {
        .gather_pass => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_gather", .nan = .{ .stated = exact_rule }, .served = &pass_shapes },
        .ring_put_pass => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_ring_put", .nan = .{ .stated = exact_rule }, .served = &pass_shapes },
        .absorb_kv => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_ring_put", .nan = .{ .stated = exact_rule }, .served = &kv_shapes },
        .absorb_kv_pass => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_absorb_kv", .nan = .{ .stated = exact_rule }, .served = &kv_shapes },
        .qk_rope => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_qk_rope", .nan = .{ .stated = exact_rule }, .served = &qk_shapes },
        .dyn_conv_rms => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_dyn_conv", .nan = .{ .stated = exact_rule }, .served = &conv_shapes },
        .attn_wmma12 => .{ .name = label(r), .accum = .f32, .depth = attnDepth, .ops = 4, .out = .raw, .replaces = "tf_draft_attn_partial", .nan = .{ .stated = wmma_attn_why }, .served = &attn_shapes, .sums = .{ .f16 = 0, .bf16 = 0, .why = wmma_attn_why, .exact = false } },
        .attn_wmma12_rope => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_attn_wmma12_bf16", .nan = .{ .stated = exact_rule }, .served = &attn_shapes },
        .affine_wmma12 => .{ .name = label(r), .accum = .f32, .depth = affineDepth, .out = .f32, .replaces = "affine_dot2_stream", .served = &tile_shapes, .tiles = .{ .{ .size = 16, .min = 1 }, .{ .size = 16, .step = 16, .min = 16 }, .{ .size = 1024, .step = 64, .min = 512 } } },
        .affine_wmma12_pair => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_silu_mul", .nan = .{ .stated = exact_rule }, .served = &pair_shapes },
        .affine_wmma12_dynconv => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_dyn_conv", .nan = .{ .stated = exact_rule }, .served = &dyn_shapes },
        .affine_wmma12_rms_dynconv => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_draft_dyn_conv_rms", .nan = .{ .stated = exact_rule }, .served = &dyn_shapes },
        .affine_wmma12_n1_rms_dynconv => .{ .name = label(r), .accum = .none, .depth = none, .out = .raw, .replaces = "tf_affine_wmma12_m1_rms_dynconv_g64", .nan = .{ .stated = exact_rule }, .served = &dyn_shapes },
    };
}

/// Disclosed tolerance between FP16 WMMA drafter attention and fp32 scalar partial+merge attention.
pub const wmma_attn_max_abs: f32 = 0.02;

pub const Case = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    reg: Reg,
    k: kit.Kind,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    f: ?contract.affine.Affine = null,
    arg: affine_l.Arg = undefined,
    arg2: affine_l.Arg = undefined,
    sides: affine_l.StreamSides = .{},
    in: [8]u64 = @splat(0),
    ref_out: u64 = 0,
    got_out: u64 = 0,
    out_bytes: usize = 0,
    scratch: u64 = 0,
    segs: [2]draft.Segment = undefined,
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, reg: Reg) Case {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .reg = reg, .k = kit.act(), .arena = .init(a) };
    }

    pub fn deinit(self: *Case) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Case) g.Kernel {
        const vt = if (self.reg.kind == .affine_wmma12) &vt_affine else &vt_replace;
        return .{ .spec = spec(self.reg), .ctx = self, .vt = vt, .control = if (self.reg.control) .shapes else null };
    }

    const vt_affine = blk: {
        var v = g.hooks(Case);
        v.check = null;
        break :blk v;
    };
    const vt_replace = blk: {
        var v = g.hooks(Case);
        v.simulate = null;
        break :blk v;
    };

    fn poisonScratch(self: *Case, len: usize) !u64 {
        const ptr = try self.rig.scratch(len);
        const buf = try self.arena.allocator().alloc(u8, len);
        @memset(buf, 0xff);
        try self.rig.put(ptr, buf);
        return ptr;
    }

    fn uploadKind(self: *Case, rng: std.Random, n: usize, lo: f64, hi: f64, fill: g.Fill) !u64 {
        const a = self.arena.allocator();
        const v, const b = try kit.values(a, rng, self.k, n, lo, hi);
        _ = v;
        if (fill == .nonfinite and n > 0) kit.put(self.k, b, n / 2, std.math.nan(f64));
        return self.rig.input(b);
    }

    fn uploadF32(self: *Case, rng: std.Random, n: usize, lo: f64, hi: f64) !u64 {
        const a = self.arena.allocator();
        const vals = try kit.floats(a, rng, n, lo, hi);
        return self.rig.input(try kit.f32Bytes(a, vals));
    }

    fn uploadMlx4(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !affine_l.Arg {
        const a = self.arena.allocator();
        const f = try contract.affine.Affine.init(a, shape, 4, 64);
        try f.fill(fill, seed);
        const words = try a.alloc(u32, shape.n * shape.k * 4 / 32);
        f.words(words);
        return .{ .x = 0, .words = try self.rig.input(std.mem.sliceAsBytes(words)), .scale = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.scales)), .kind = 1 }, .bias = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.biases)), .kind = 1 }, .out = 0, .m = @intCast(shape.rows), .n = @intCast(shape.n), .k = @intCast(shape.k), .bits = 4, .group = 64, .fp16 = 0 };
    }

    fn uploadPos(self: *Case, n: usize, base: usize) !u64 {
        const pos = try self.arena.allocator().alloc(i32, n);
        for (pos, 0..) |*p, i| p.* = @intCast(base + i);
        return self.rig.input(std.mem.sliceAsBytes(pos));
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.f = null;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const a = self.arena.allocator();
        switch (self.reg.kind) {
            .gather_pass => {
                if (shape.rows < 2 or shape.k % 2 != 0) return false;
                self.in[0] = try self.uploadKind(rng, ring_rows * shape.k, -2, 2, fill);
                self.in[1] = try self.uploadKind(rng, ring_rows * shape.k, -2, 2, fill);
                self.out_bytes = shape.rows * shape.k * 2;
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .ring_put_pass => {
                if (shape.rows < 2 or shape.rows > ring_rows) return false;
                self.in[0] = try self.uploadF32(rng, shape.rows * shape.k, -2, 2);
                self.in[1] = try self.uploadKind(rng, shape.rows * shape.k, -2, 2, fill);
                const one = ring_rows * shape.k * 2;
                self.out_bytes = 4 * one;
                self.ref_out = try self.poisonScratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .absorb_kv => {
                if (shape.rows > ring_rows) return false;
                const w = kv_width;
                self.in[0] = try self.uploadKind(rng, shape.rows * w, -2, 2, fill);
                self.in[1] = try self.uploadKind(rng, shape.rows * w, -2, 2, fill);
                self.in[2] = try self.uploadF32(rng, hd, 0.5, 1.5);
                self.in[3] = try self.uploadPos(shape.rows, 58);
                self.scratch = try self.rig.scratch(shape.rows * w * 4);
                self.out_bytes = 2 * ring_rows * w * 2;
                self.ref_out = try self.poisonScratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .absorb_kv_pass => {
                if (shape.rows < 2 or shape.rows > ring_rows) return false;
                const w = kv_width;
                const vkv, const bkv = try kit.values(a, rng, self.k, shape.rows * layers * 2 * w, -2, 2);
                _ = vkv;
                if (fill == .nonfinite) kit.put(self.k, bkv, bkv.len / 4, std.math.nan(f64));
                self.in[0] = try self.rig.input(bkv);
                self.in[1] = try self.uploadF32(rng, layers * hd, 0.5, 1.5);
                self.in[2] = try self.uploadPos(shape.rows, 58);
                const layer_bytes = 2 * ring_rows * w * 2;
                const split_k = try a.alloc(u8, layers * shape.rows * w * 2);
                const split_v = try a.alloc(u8, layers * shape.rows * w * 2);
                for (0..layers) |z| for (0..shape.rows) |r| {
                    const src = ((r * layers + z) * 2 * w) * 2;
                    const dst = (z * shape.rows + r) * w * 2;
                    @memcpy(split_k[dst..][0 .. w * 2], bkv[src..][0 .. w * 2]);
                    @memcpy(split_v[dst..][0 .. w * 2], bkv[src + w * 2 ..][0 .. w * 2]);
                };
                self.in[3] = try self.rig.input(split_k);
                self.in[4] = try self.rig.input(split_v);
                self.out_bytes = 2 * layers * layer_bytes;
                self.ref_out = try self.poisonScratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .qk_rope => {
                const qw = heads * hd;
                self.in[0] = try self.uploadKind(rng, shape.rows * qw, -2, 2, fill);
                self.in[1] = try self.uploadKind(rng, shape.rows * kv_width, -2, 2, fill);
                self.in[2] = try self.uploadF32(rng, hd, 0.5, 1.5);
                self.in[3] = try self.uploadF32(rng, hd, 0.5, 1.5);
                self.in[4] = try self.uploadPos(shape.rows + 1, 17);
                self.out_bytes = shape.rows * (qw + kv_width) * 4;
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .dyn_conv_rms => {
                if (shape.rows % block != 0 or shape.k % conv_group != 0 or shape.k > draft.dyn_conv_rms_max_d) return false;
                self.in[0] = try self.uploadKind(rng, shape.rows * shape.k, -2, 2, fill);
                self.in[1] = try self.uploadKind(rng, shape.rows * 4 * (shape.k / conv_group), -1, 1, .random);
                self.in[2] = try self.uploadF32(rng, 4 * shape.k, -0.5, 0.5);
                self.in[3] = try self.uploadKind(rng, shape.rows * shape.k, -2, 2, .random);
                self.in[4] = try self.uploadF32(rng, shape.k, 0.5, 1.5);
                self.scratch = try self.rig.scratch(shape.rows * shape.k * 2);
                self.out_bytes = shape.rows * shape.k * 2;
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .attn_wmma12, .attn_wmma12_rope => {
                if (shape.rows % block != 0 or shape.rows / block > 2) return false;
                const streams = shape.rows / block;
                const qw = heads * hd;
                self.in[0] = try self.uploadKind(rng, shape.rows * qw, -1, 1, .random);
                self.in[1] = try self.uploadKind(rng, shape.rows * kv_width, -1, 1, .random);
                self.in[2] = try self.uploadKind(rng, shape.rows * kv_width, -1, 1, .random);
                self.in[3] = try self.uploadF32(rng, hd, 0.5, 1.5);
                self.in[4] = try self.uploadF32(rng, hd, 0.5, 1.5);
                self.in[5] = try self.uploadPos(shape.rows, 20);
                const ring_len = layers * 2 * ring_rows * kv_width;
                for (0..streams) |i| self.segs[i] = .{ .ring = try self.uploadKind(rng, ring_len, -1, 1, .random), .begin = 0, .position = 24 + @as(i64, @intCast(i * 7)) };
                self.in[6] = try self.rig.input(std.mem.sliceAsBytes(self.segs[0..streams]));
                self.scratch = try self.rig.scratch(draft.Partials.bytes(shape.rows, heads) + shape.rows * (qw + kv_width) * 4);
                self.out_bytes = shape.rows * qw * 2;
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
            .affine_wmma12 => {
                if (shape.rows > aw12.most_rows or shape.k % 64 != 0 or shape.k < 512) return false;
                const f = try contract.affine.Affine.init(a, shape, 4, 64);
                try f.fill(fill, seed);
                self.f = f;
                const words = try a.alloc(u32, shape.n * shape.k * 4 / 32);
                f.words(words);
                const x_pad = try a.alloc(u16, (shape.rows + 1) * shape.k);
                @memcpy(x_pad[0 .. shape.rows * shape.k], f.x);
                @memcpy(x_pad[shape.rows * shape.k ..][0..shape.k], f.x[0..shape.k]);
                const x_dev = try self.rig.input(std.mem.sliceAsBytes(x_pad));
                self.out_bytes = f.outputs() * 4;
                self.got_out = try self.rig.output(self.out_bytes);
                self.arg = .{ .x = if (self.reg.control) x_dev + shape.k * 2 else x_dev, .words = try self.rig.input(std.mem.sliceAsBytes(words)), .scale = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.scales)), .kind = 1 }, .bias = .{ .p = try self.rig.input(std.mem.sliceAsBytes(f.biases)), .kind = 1 }, .out = self.got_out, .m = @intCast(shape.rows), .n = @intCast(shape.n), .k = @intCast(shape.k), .bits = 4, .group = 64, .fp16 = 0 };
            },
            .affine_wmma12_pair => {
                if (shape.rows > aw12.pair_rows or shape.k % 64 != 0 or shape.k < 512) return false;
                const x_dev = try self.uploadKind(rng, shape.rows * shape.k, -1, 1, fill);
                const g_arg = try self.uploadMlx4(shape, .random, seed ^ 1);
                const u_arg = try self.uploadMlx4(shape, .random, seed ^ 2);
                self.out_bytes = shape.rows * shape.n * 2;
                self.scratch = try self.rig.scratch(2 * self.out_bytes);
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
                self.arg = g_arg;
                self.arg.x = x_dev;
                self.arg2 = u_arg;
                self.arg2.x = x_dev;
                self.sides = .{ .count = 2, .out_half = 1, .words = .{ g_arg.words, u_arg.words, 0, 0 }, .scale = .{ g_arg.scale.p, u_arg.scale.p, 0, 0 }, .bias = .{ g_arg.bias.p, u_arg.bias.p, 0, 0 }, .out = .{ self.got_out, self.got_out, 0, 0 }, .n = .{ g_arg.n, u_arg.n, 0, 0 } };
            },
            .affine_wmma12_dynconv, .affine_wmma12_rms_dynconv, .affine_wmma12_n1_rms_dynconv => {
                if (shape.rows > 16 or shape.rows % block != 0 or shape.k % 64 != 0 or shape.k < 512 or shape.k > draft.dyn_conv_rms_max_d) return false;
                const dyn_n = 4 * (shape.k / conv_group);
                self.in[0] = try self.uploadKind(rng, shape.rows * shape.k, -1, 1, .random);
                self.in[1] = try self.uploadKind(rng, shape.rows * dyn_n, -0.5, 0.5, .random);
                self.in[2] = try self.uploadF32(rng, 4 * shape.k, -0.4, 0.4);
                self.in[3] = try self.uploadKind(rng, shape.rows * shape.k, -1, 1, .random);
                self.in[4] = try self.uploadF32(rng, shape.k, 0.5, 1.5);
                self.in[5] = try self.uploadF32(rng, 4 * shape.k, -0.4, 0.4);
                self.arg = try self.uploadMlx4(.{ .rows = shape.rows, .n = dyn_n, .k = shape.k }, .random, seed ^ 3);
                self.arg2 = try self.uploadMlx4(.{ .rows = shape.rows, .n = shape.k, .k = shape.k }, .random, seed ^ 4);
                self.out_bytes = shape.rows * shape.k * 2;
                self.scratch = try self.rig.scratch(6 * self.out_bytes + 4 * shape.rows * dyn_n * 2);
                self.ref_out = try self.rig.scratch(self.out_bytes);
                self.got_out = try self.rig.output(self.out_bytes);
            },
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.shape;
        const st = self.rig.s.handle;
        const kind = @backingInt(self.k);
        switch (self.reg.kind) {
            .gather_pass => {
                const n0 = s.rows / 2;
                const n1 = s.rows - n0;
                const w2 = s.k / 2;
                try draft.gather(self.l, self.in[0], ring_rows, 61, null, n0, w2, self.ref_out, st);
                try draft.gather(self.l, self.in[1], ring_rows, 7, null, n1, w2, self.ref_out + n0 * s.k * 2, st);
                var p: draft.Pass = .{};
                p.add(self.in[0], 0, 61, ring_rows, n0);
                p.add(self.in[1], 0, if (self.reg.control) 8 else 7, ring_rows, n1);
                try draft.gatherPass(self.l, p, w2, self.got_out, st);
            },
            .ring_put_pass => {
                const n0 = s.rows / 2;
                const n1 = s.rows - n0;
                const one = ring_rows * s.k * 2;
                try draft.ringPut(self.l, self.in[0], self.in[1], kind, self.ref_out, self.ref_out + one, n0, s.k, 61, ring_rows, st);
                try draft.ringPut(self.l, self.in[0] + n0 * s.k * 4, self.in[1] + n0 * s.k * 2, kind, self.ref_out + 2 * one, self.ref_out + 3 * one, n1, s.k, 7, ring_rows, st);
                var p: draft.Pass = .{};
                p.add(self.got_out, self.got_out + one, 61, ring_rows, n0);
                p.add(self.got_out + 2 * one, self.got_out + 3 * one, if (self.reg.control) 8 else 7, ring_rows, n1);
                try draft.ringPutPass(self.l, self.in[0], self.in[1], kind, p, s.k, ring_rows, st);
            },
            .absorb_kv => {
                const one = ring_rows * kv_width * 2;
                try self.l.tf_qk_rope(@ptrFromInt(self.in[0]), kind, kv_width, hd, @ptrFromInt(self.in[2]), eps, @intCast(s.rows), kv_heads, hd, hd, theta, @ptrFromInt(self.in[3]), @ptrFromInt(self.scratch), null, 0, st);
                try draft.ringPut(self.l, self.scratch, self.in[1], kind, self.ref_out, self.ref_out + one, s.rows, kv_width, 58, ring_rows, st);
                const pos0: u64 = if (self.reg.control) 59 else 58;
                try draft.absorbKv(self.l, self.in[0], self.in[1], self.in[2], self.in[3], kind, self.got_out, self.got_out + one, s.rows, kv_heads, pos0, ring_rows, theta, eps, st);
            },
            .absorb_kv_pass => {
                const n0 = s.rows / 2;
                const n1 = s.rows - n0;
                const lb = 2 * ring_rows * kv_width * 2;
                const half = lb / 2;
                const stream_b = layers * lb;
                const row_b = kv_width * 2;
                for (0..layers) |z| {
                    const k_base = self.in[3] + z * s.rows * row_b;
                    const v_base = self.in[4] + z * s.rows * row_b;
                    const norm = self.in[1] + z * hd * 4;
                    try draft.absorbKv(self.l, k_base, v_base, norm, self.in[2], kind, self.ref_out + z * lb, self.ref_out + z * lb + half, n0, kv_heads, 58, ring_rows, theta, eps, st);
                    try draft.absorbKv(self.l, k_base + n0 * row_b, v_base + n0 * row_b, norm, self.in[2] + n0 * 4, kind, self.ref_out + stream_b + z * lb, self.ref_out + stream_b + z * lb + half, n1, kv_heads, 7, ring_rows, theta, eps, st);
                }
                var p_got: draft.Pass = .{};
                p_got.add(self.got_out, self.got_out + half, 58, ring_rows, n0);
                p_got.add(self.got_out + stream_b, self.got_out + stream_b + half, 7, ring_rows, n1);
                const stride: usize = if (self.reg.control) lb / 2 else lb;
                try draft.absorbKvPass(self.l, self.in[0], self.in[1], self.in[2], kind, p_got, layers, stride, kv_heads, ring_rows, theta, eps, st);
            },
            .qk_rope => {
                const qw = heads * hd;
                const q_bytes = s.rows * qw * 4;
                try self.l.tf_qk_rope(@ptrFromInt(self.in[0]), kind, qw, hd, @ptrFromInt(self.in[2]), eps, @intCast(s.rows), heads, hd, hd, theta, @ptrFromInt(self.in[4]), @ptrFromInt(self.ref_out), null, 0, st);
                try self.l.tf_qk_rope(@ptrFromInt(self.in[1]), kind, kv_width, hd, @ptrFromInt(self.in[3]), eps, @intCast(s.rows), kv_heads, hd, hd, theta, @ptrFromInt(self.in[4]), @ptrFromInt(self.ref_out + q_bytes), null, 0, st);
                const pos = if (self.reg.control) self.in[4] + 4 else self.in[4];
                try draft.qkRope(self.l, self.in[0], self.in[1], self.in[2], self.in[3], pos, kind, self.got_out, self.got_out + q_bytes, s.rows, heads, kv_heads, theta, eps, st);
            },
            .dyn_conv_rms => {
                try draft.dynConv(self.l, self.in[0], self.in[1], self.in[2], self.in[3], self.scratch, kind, s.rows, s.k, conv_group, 1, block, st);
                try self.l.tf_rms(@ptrFromInt(self.scratch), @ptrFromInt(self.in[4]), @ptrFromInt(self.ref_out), kind, @intCast(s.rows), @intCast(s.k), eps, st);
                const res = if (self.reg.control) 0 else self.in[3];
                try draft.dynConvRms(self.l, self.in[0], self.in[1], self.in[2], res, self.in[4], 0, self.got_out, kind, s.rows, s.k, conv_group, 1, block, false, eps, st);
            },
            .attn_wmma12, .attn_wmma12_rope => {
                const qw = heads * hd;
                const p_bytes = draft.Partials.bytes(s.rows, heads);
                const parts = draft.Partials.at(self.scratch, s.rows, heads);
                const q32 = self.scratch + p_bytes;
                const k32 = q32 + s.rows * qw * 4;
                try draft.qkRope(self.l, self.in[0], self.in[1], self.in[3], self.in[4], self.in[5], kind, q32, k32, s.rows, heads, kv_heads, theta, eps, st);
                const at_ref: draft.Attention = .{ .rows = s.rows, .block_rows = block, .heads = heads, .kv_heads = kv_heads, .ring_rows = ring_rows, .window = ring_rows, .layer = layers - 1 };
                var at_got = at_ref;
                if (self.reg.control) at_got.layer = 0;
                if (self.reg.kind == .attn_wmma12) {
                    try draft.attentionWith(.scalar, self.l, q32, k32, self.in[2], 0, self.in[6], kind, at_ref, parts, self.ref_out, st);
                    try draft.attentionWith(.wmma12, self.l, q32, k32, self.in[2], 0, self.in[6], kind, at_got, parts, self.got_out, st);
                } else {
                    try draft.attentionWith(.wmma12, self.l, q32, k32, self.in[2], 0, self.in[6], kind, at_ref, parts, self.ref_out, st);
                    if (!try draft.attentionRope(self.l, self.in[0], self.in[1], self.in[2], .{ self.in[3], self.in[4] }, self.in[5], theta, eps, 0, self.in[6], at_got, parts, self.got_out, st)) return error.Invalid;
                }
            },
            .affine_wmma12 => {
                const fs = &(self.l.affine.wmma12 orelse return error.Invalid);
                try fs.go(self.l.r, self.arg, .{}, st);
            },
            .affine_wmma12_pair => {
                const fs = &(self.l.affine.wmma12 orelse return error.Invalid);
                var ga = self.arg;
                ga.out16 = self.scratch;
                var ua = self.arg2;
                ua.out16 = self.scratch + self.out_bytes;
                try fs.go(self.l.r, ga, .{}, st);
                try fs.go(self.l.r, ua, .{}, st);
                try self.l.tf_silu_mul(@ptrFromInt(ga.out16), @ptrFromInt(ua.out16), @ptrFromInt(self.ref_out), 2, @intCast(s.rows * s.n), st);
                var sides = self.sides;
                if (self.reg.control) {
                    std.mem.swap(u64, &sides.words[0], &sides.words[1]);
                    std.mem.swap(u64, &sides.scale[0], &sides.scale[1]);
                    std.mem.swap(u64, &sides.bias[0], &sides.bias[1]);
                }
                try fs.goPair(self.l.r, self.arg, sides, st);
            },
            .affine_wmma12_dynconv => {
                const fs = &(self.l.affine.wmma12 orelse return error.Invalid);
                const dyn_n = 4 * (s.k / conv_group);
                const dyn_b = s.rows * dyn_n * 2;
                var ca = self.arg;
                ca.x = self.in[0];
                ca.out16 = self.scratch;
                try fs.go(self.l.r, ca, .{}, st);
                try draft.dynConv(self.l, self.in[0], ca.out16, self.in[5], 0, self.ref_out, 2, s.rows, s.k, conv_group, 0, block, st);
                ca.out16 = self.scratch + dyn_b;
                const base = if (self.reg.control) self.in[5] + 2 * s.k * 4 else self.in[5];
                try fs.goDynConv(self.l.r, ca, base, self.got_out, conv_group, block, st);
            },
            .affine_wmma12_rms_dynconv => {
                const fs = &(self.l.affine.wmma12 orelse return error.Invalid);
                const dyn_n = 4 * (s.k / conv_group);
                const dyn_b = s.rows * dyn_n * 2;
                const x_ref = self.scratch;
                const x_got = x_ref + self.out_bytes;
                const dyn_ref = x_got + self.out_bytes;
                const dyn_got = dyn_ref + dyn_b;
                try draft.dynConvRms(self.l, self.in[0], self.in[1], self.in[2], self.in[3], self.in[4], 0, x_ref, 2, s.rows, s.k, conv_group, 1, block, false, eps, st);
                var ca = self.arg;
                ca.x = x_ref;
                ca.out16 = dyn_ref;
                try fs.goDynConv(self.l.r, ca, self.in[5], self.ref_out, conv_group, block, st);
                ca.x = x_got;
                ca.out16 = dyn_got;
                const prev: aw12.RmsDynConvPrev = .{ .x = self.in[0], .dyn = self.in[1], .base = self.in[2], .res = if (self.reg.control) 0 else self.in[3], .norm_w = self.in[4], .h_out = 0, .flags = self.l.draft.flags, .eps = eps };
                try fs.goRmsDynConv(self.l.r, ca, prev, self.in[5], self.got_out, conv_group, block, st);
            },
            .affine_wmma12_n1_rms_dynconv => {
                const fs = &(self.l.affine.wmma12 orelse return error.Invalid);
                const dyn_n = 4 * (s.k / conv_group);
                const dyn_b = s.rows * dyn_n * 2;
                const p_ref = self.scratch;
                const p_got = p_ref + self.out_bytes;
                const x_ref = p_got + self.out_bytes;
                const x_got = x_ref + self.out_bytes;
                const dyn_ref = x_got + self.out_bytes;
                const dyn_got = dyn_ref + dyn_b;
                var pa = self.arg2;
                pa.x = self.in[0];
                pa.out16 = p_ref;
                try fs.go(self.l.r, pa, .{}, st);
                try draft.dynConvRms(self.l, p_ref, self.in[1], self.in[2], self.in[3], self.in[4], 0, x_ref, 2, s.rows, s.k, conv_group, 1, block, false, eps, st);
                var ca = self.arg;
                ca.x = x_ref;
                ca.out16 = dyn_ref;
                try fs.goDynConv(self.l.r, ca, self.in[5], self.ref_out, conv_group, block, st);
                pa.out16 = p_got;
                ca.x = x_got;
                ca.out16 = dyn_got;
                const prev: aw12.RmsDynConvPrev = .{ .x = p_got, .dyn = self.in[1], .base = self.in[2], .res = if (self.reg.control) 0 else self.in[3], .norm_w = self.in[4], .h_out = 0, .flags = self.l.draft.flags, .eps = eps };
                try fs.goN1RmsDynConv(self.l.r, pa, ca, prev, self.in[5], self.got_out, conv_group, block, st);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return if (self.reg.kind == .affine_wmma12) self.f.?.outputs() else self.out_bytes / 2;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.reg.kind == .affine_wmma12) return self.f.?.reference(want, mag);
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        if (self.reg.kind == .affine_wmma12) return self.f.?.simulate(acc, order, out);
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const ref = try self.arena.allocator().dupe(u8, try self.rig.bytes(self.ref_out, self.out_bytes));
        const got = try self.rig.bytes(self.got_out, self.out_bytes);
        if (self.reg.kind == .attn_wmma12) {
            var worst: f32 = 0;
            for (0..self.out_bytes / 2) |i| {
                const a: f32 = @floatCast(kit.get(self.k, ref, i));
                const b: f32 = @floatCast(kit.get(self.k, got, i));
                if (std.math.isNan(a) and std.math.isNan(b)) continue;
                if (std.math.isNan(a) != std.math.isNan(b)) return try std.fmt.bufPrint(&self.msg, "non-finite mismatch at {d}", .{i});
                worst = @max(worst, @abs(a - b));
            }
            if (worst > wmma_attn_max_abs) return try std.fmt.bufPrint(&self.msg, "max abs diff {e} exceeds {e}", .{ worst, wmma_attn_max_abs });
            return null;
        }
        if (std.mem.eql(u8, ref, got)) return null;
        for (ref, got, 0..) |a, b, i| if (a != b) return try std.fmt.bufPrint(&self.msg, "byte {d} differs: got 0x{x:0>2}, baseline 0x{x:0>2}", .{ i, b, a });
        return null;
    }
};

test "draft wmma12 contract registrations pair every operator with a replacement target and negative control" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 12), registrations.len);
    try t.expectEqual(@as(usize, 14), gfx12_registrations.len);
    for (registrations ++ gfx12_registrations) |r| {
        const s = spec(r);
        try t.expect(s.replaces != null);
        try t.expect(s.served.len > 0);
        if (r.control) {
            try t.expect(std.mem.startsWith(u8, s.name, "control: "));
        } else {
            try t.expect(std.mem.startsWith(u8, s.name, "hip "));
        }
    }
    const attn_s = spec(.{ .kind = .attn_wmma12 });
    try t.expect(!attn_s.sums.exact);
    try t.expect(std.mem.indexOf(u8, attn_s.sums.why, "TF_HIP_DRAFT_WMMA=1") != null);
}
