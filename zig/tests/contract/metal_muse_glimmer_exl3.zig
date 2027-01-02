//! Five-gate Metal contract suite for Muse Glimmer 1.5 80-core EXL3 fused kernels and unaligned embeddings.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const ref = @import("metal_muse_glimmer_exl3_ref.zig");
const mg_tree = @import("metal_muse_glimmer_tree.zig");
const mg_tree_attn = @import("metal_muse_glimmer_tree_attn.zig");
const mg_tree_sample = @import("metal_muse_glimmer_tree_sample.zig");
const mg_attn = @import("metal_muse_glimmer_attn.zig");
const mg_df_batch = @import("metal_muse_glimmer_dflash2_batch.zig");
const mg_attn_gqa16 = @import("metal_muse_glimmer_attn_gqa16.zig");
const mg_tree_gqa_block = @import("metal_muse_glimmer_tree_gqa_block.zig");
const mg_tree_attn_nax = @import("metal_muse_glimmer_tree_attn_nax.zig");

const c = contract.spec;
const g = contract.gates;
const RowMeta = ref.RowMeta;

const base = "muse_glimmer exl3 ";
const sums_why = "fp32 sum-of-squares and 128-pt Sylvester Hadamard reject fp16 overflow under stress magnitudes";
const copy_why = "byte-wise unaligned bf16 gather copies exact words with no reductions";

const Kind = enum { swiglu_rot, qkvg_rope, post_rstd, norm_rot, embed_rms, df_embed };
const Control = enum { none, drop_silu, drop_qk_scale, fp16_ss, drop_add_one, bad_byte_shift, swap_mask };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    add_one: bool = true,
    n_out: u32 = 1,
    theta: f32 = 500000.0,
    rope_mode: u32 = 0,
    odd_off: usize = 0,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = base ++ "rot_out_swiglu_rot_in", .kind = .swiglu_rot },
    .{ .name = base ++ "qkvg_rot_out_rope_kv rope", .kind = .qkvg_rope, .theta = 500000.0, .rope_mode = 0 },
    .{ .name = base ++ "qkvg_rot_out_rope_kv rope_exp2", .kind = .qkvg_rope, .theta = 500000.0, .rope_mode = 1 },
    .{ .name = base ++ "qkvg_rot_out_rope_kv nope", .kind = .qkvg_rope, .theta = 0.0, .rope_mode = 0 },
    .{ .name = base ++ "post_norm_rstd", .kind = .post_rstd },
    .{ .name = base ++ "norm_rot_in_blk gemma n4", .kind = .norm_rot, .add_one = true, .n_out = 4 },
    .{ .name = base ++ "norm_rot_in_blk plain n1", .kind = .norm_rot, .add_one = false, .n_out = 1 },
    .{ .name = base ++ "embed_rms_norm odd+3", .kind = .embed_rms, .odd_off = 3 },
    .{ .name = base ++ "df_block_embed odd+5", .kind = .df_embed, .odd_off = 5 },
    .{ .name = base ++ "control: swiglu drop silu", .kind = .swiglu_rot, .ctl = .drop_silu },
    .{ .name = base ++ "control: qkvg drop qk_scale", .kind = .qkvg_rope, .theta = 500000.0, .ctl = .drop_qk_scale },
    .{ .name = base ++ "control: post_rstd fp16 sum", .kind = .post_rstd, .ctl = .fp16_ss },
    .{ .name = base ++ "control: norm_rot drop add_one", .kind = .norm_rot, .add_one = true, .n_out = 1, .ctl = .drop_add_one },
    .{ .name = base ++ "control: embed bad byte shift", .kind = .embed_rms, .odd_off = 3, .ctl = .bad_byte_shift },
    .{ .name = base ++ "control: df_embed swap mask", .kind = .df_embed, .odd_off = 5, .ctl = .swap_mask },
};

const SwigluArgs = extern struct { I: u32, rows: u32, gate_sv_signs: u32, up_sv_signs: u32, down_su_signs: u32 };
const QkvgRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, kv_stride_slot: u32, ring_mask: u32, sv_signs_mask: u32, rope_mode: u32, eps: f32, qk_scale: f32, theta: f32 };
const PostRstdArgs = extern struct { D: u32, rows: u32, has_post: u32, has_next: u32, post_eps: f32, next_eps: f32 };
const NormRotArgs = extern struct { D: u32, rows: u32, add_one: u32, n_out: u32, su_signs_mask: u32 };
const NormArgs = extern struct { D: u32, rows: u32, x_stride: u32, y_stride: u32, eps: f32 };
const DfEmbedArgs = extern struct { hidden: u32, block: u32, anchor_tok: u32, mask_tok: u32 };

fn depthOf(sh: c.Shape) usize {
    return @max(sh.k, 128);
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const base_src: []const u8 = switch (v.kind) {
        .swiglu_rot, .qkvg_rope, .post_rstd, .norm_rot => sources.muse_glimmer_exl3_fuse,
        .embed_rms => sources.muse_glimmer_ops,
        .df_embed => sources.muse_glimmer_dflash2,
    };
    const fn_name: []const u8 = switch (v.kind) {
        .swiglu_rot => "mg_exl3_rot_out_swiglu_rot_in",
        .qkvg_rope => "mg_exl3_qkvg_rot_out_rope_kv",
        .post_rstd => "mg_exl3_post_norm_rstd",
        .norm_rot => "mg_exl3_norm_rot_in_blk",
        .embed_rms => "mg_embed_rms_norm",
        .df_embed => "mg_df_block_embed",
    };
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, base_src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_silu => "mg_silu(g_bf)",
        .drop_qk_scale => "(rstd * a.qk_scale)",
        .fp16_ss => "float ss = 0.0f;",
        .drop_add_one => "a.add_one ? (1.0f + wv) : wv",
        .bad_byte_shift => "(uint(p[3]) << 24)",
        .swap_mask => "(r == 0u) ? a.anchor_tok : a.mask_tok",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_silu => "g_bf",
        .drop_qk_scale => "rstd",
        .fp16_ss => "half ss = 0.0h;",
        .drop_add_one => "wv",
        .bad_byte_shift => "(uint(p[3]) << 16)",
        .swap_mask => "(r != 0u) ? a.anchor_tok : a.mask_tok",
        .none => unreachable,
    };
    if (std.mem.indexOf(u8, base_src, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, base_src, needle, repl);
    defer a.free(mutated);
    const lib = try mtl.Library.fromSource(device, mutated, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fn_name, false);
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipe: mtl.Pipeline,
    served_buf: [2]c.Shape = undefined,
    shape: c.Shape = undefined,
    eps: f32 = 1e-6,
    post_eps: f32 = 1e-5,
    qk_scale: f32 = 3.87,
    vocab: u32 = 16,
    anchor_tok: u32 = 3,
    mask_tok: u32 = 11,
    n_heads: u32 = 2,
    n_kv: u32 = 1,
    h_f32_a: []f32 = &.{},
    h_f32_b: []f32 = &.{},
    h_f32_c: []f32 = &.{},
    h_f32_d: []f32 = &.{},
    h_bf_a: []u16 = &.{},
    h_bf_b: []u16 = &.{},
    h_bf_c: []u16 = &.{},
    h_f16_sv: [4][]f16 = .{ &.{}, &.{}, &.{}, &.{} },
    h_f16_su: [4][]f16 = .{ &.{}, &.{}, &.{}, &.{} },
    h_ids: []u32 = &.{},
    h_mrows: []RowMeta = &.{},
    r_in0: rig_.Ref = undefined,
    r_in1: rig_.Ref = undefined,
    r_in2: rig_.Ref = undefined,
    r_in3: rig_.Ref = undefined,
    r_w0: rig_.Ref = undefined,
    r_sv: [4]rig_.Ref = undefined,
    r_su: [4]rig_.Ref = undefined,
    r_ids: rig_.Ref = undefined,
    r_mrows: rig_.Ref = undefined,
    r_res_work: rig_.Ref = undefined,
    r_out: [4]rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = try compilePipe(a, device, v),
        };
        p.served_buf = .{
            .{ .rows = 1, .n = 256, .k = 256 },
            .{ .rows = 4, .n = 512, .k = 512 },
        };
        return p;
    }

    fn deinit(p: *Probe) void {
        p.drop();
        p.pipe.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        p.a.free(p.h_f32_a);
        p.a.free(p.h_f32_b);
        p.a.free(p.h_f32_c);
        p.a.free(p.h_f32_d);
        p.a.free(p.h_bf_a);
        p.a.free(p.h_bf_b);
        p.a.free(p.h_bf_c);
        for (&p.h_f16_sv) |*s| {
            p.a.free(s.*);
            s.* = &.{};
        }
        for (&p.h_f16_su) |*s| {
            p.a.free(s.*);
            s.* = &.{};
        }
        p.a.free(p.h_ids);
        p.a.free(p.h_mrows);
        p.h_f32_a = &.{};
        p.h_f32_b = &.{};
        p.h_f32_c = &.{};
        p.h_f32_d = &.{};
        p.h_bf_a = &.{};
        p.h_bf_b = &.{};
        p.h_bf_c = &.{};
        p.h_ids = &.{};
        p.h_mrows = &.{};
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or shape.k % 128 != 0 or shape.k > 8192) return false;
        p.drop();
        p.shape = shape;
        const rows = shape.rows;
        const D = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        switch (p.v.kind) {
            .swiglu_rot => {
                p.h_f32_a = try p.a.alloc(f32, rows * D);
                p.h_f32_b = try p.a.alloc(f32, rows * D);
                p.h_f16_sv[0] = try p.a.alloc(f16, D);
                p.h_f16_sv[1] = try p.a.alloc(f16, D);
                p.h_f16_su[0] = try p.a.alloc(f16, D);
                if (fill == .stress) {
                    @memset(p.h_f32_a, 512.0);
                    @memset(p.h_f32_b, 1.0);
                    @memset(p.h_f16_sv[0], @as(f16, 0.015625));
                    @memset(p.h_f16_sv[1], @as(f16, 0.015625));
                    @memset(p.h_f16_su[0], @as(f16, 0.03125));
                } else {
                    for (p.h_f32_a) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                    for (p.h_f32_b) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                    for (p.h_f16_sv[0]) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.2);
                    for (p.h_f16_sv[1]) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.2);
                    for (p.h_f16_su[0]) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.2);
                    if (fill == .nonfinite) {
                        p.h_f32_a[0] = std.math.nan(f32);
                        p.h_f32_b[D - 1] = std.math.inf(f32);
                    }
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_a));
                p.r_in1 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_b));
                p.r_sv[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_sv[0]));
                p.r_sv[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_sv[1]));
                p.r_su[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_su[0]));
                p.r_out[0] = try p.rig.output(rows * D * 2);
            },
            .qkvg_rope => {
                p.n_heads = @intCast(D / 128);
                p.n_kv = 1;
                const q_dim: usize = @as(usize, p.n_heads) * 128;
                const kv_dim: usize = @as(usize, p.n_kv) * 128;
                p.h_f32_a = try p.a.alloc(f32, rows * q_dim);
                p.h_f32_b = try p.a.alloc(f32, rows * kv_dim);
                p.h_f32_c = try p.a.alloc(f32, rows * kv_dim);
                p.h_f32_d = try p.a.alloc(f32, rows * q_dim);
                p.h_f16_sv[0] = try p.a.alloc(f16, q_dim);
                p.h_f16_sv[1] = try p.a.alloc(f16, kv_dim);
                p.h_f16_sv[2] = try p.a.alloc(f16, kv_dim);
                p.h_f16_sv[3] = try p.a.alloc(f16, q_dim);
                p.h_mrows = try p.a.alloc(RowMeta, rows);
                for (p.h_mrows, 0..) |*mr, r| mr.* = .{ .slot = 0, .pos = @intCast(r) };
                if (fill == .stress) {
                    @memset(p.h_f32_a, 512.0);
                    @memset(p.h_f32_b, 512.0);
                    @memset(p.h_f32_c, 64.0);
                    @memset(p.h_f32_d, 64.0);
                    for (0..4) |i| @memset(p.h_f16_sv[i], @as(f16, 0.015625));
                } else {
                    for (p.h_f32_a) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                    for (p.h_f32_b) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                    for (p.h_f32_c) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                    for (p.h_f32_d) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
                    for (0..4) |i| for (p.h_f16_sv[i]) |*x| {
                        x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.2);
                    };
                    if (fill == .nonfinite) {
                        p.h_f32_a[0] = std.math.nan(f32);
                        p.h_f32_b[0] = std.math.inf(f32);
                        p.h_f32_c[1] = -std.math.inf(f32);
                        p.h_f32_d[q_dim - 1] = std.math.nan(f32);
                    }
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_a));
                p.r_in1 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_b));
                p.r_in2 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_c));
                p.r_in3 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_d));
                for (0..4) |i| p.r_sv[i] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_sv[i]));
                p.r_mrows = try p.rig.input(std.mem.sliceAsBytes(p.h_mrows));
                p.r_out[0] = try p.rig.output(rows * q_dim * 2);
                p.r_out[1] = try p.rig.output(rows * q_dim * 2);
                p.r_out[2] = try p.rig.output(rows * kv_dim * 2);
                p.r_out[3] = try p.rig.output(rows * kv_dim * 2);
            },
            .post_rstd => {
                p.h_bf_a = try p.a.alloc(u16, rows * D);
                p.h_bf_b = try p.a.alloc(u16, rows * D);
                p.h_bf_c = try p.a.alloc(u16, D);
                if (fill == .stress) {
                    @memset(p.h_bf_a, c.toBf16(1.0));
                    @memset(p.h_bf_b, c.toBf16(64.0));
                    @memset(p.h_bf_c, c.toBf16(0.25));
                } else {
                    for (p.h_bf_a) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.2);
                    for (p.h_bf_b) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
                    for (p.h_bf_c) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
                    if (fill == .nonfinite) {
                        p.h_bf_b[0] = 0x7fc1;
                        p.h_bf_a[D - 1] = 0x7f80;
                    }
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_a));
                p.r_in1 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_b));
                p.r_w0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_c));
                p.r_res_work = try p.rig.scratch(rows * D * 2);
                p.r_out[0] = try p.rig.output(rows * 4);
            },
            .norm_rot => {
                p.h_bf_a = try p.a.alloc(u16, rows * D);
                p.h_bf_b = try p.a.alloc(u16, D);
                p.h_f32_a = try p.a.alloc(f32, rows);
                if (fill == .stress) {
                    @memset(p.h_bf_a, c.toBf16(256.0));
                    @memset(p.h_bf_b, c.toBf16(if (p.v.add_one) 0.25 else 1.25));
                    @memset(p.h_f32_a, 1.0);
                } else {
                    for (p.h_bf_a) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
                    for (p.h_bf_b) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.6);
                    for (p.h_f32_a) |*x| x.* = 0.4 + rng.float(f32) * 0.8;
                    if (fill == .nonfinite) {
                        p.h_bf_a[0] = 0x7fc1;
                        p.h_bf_a[D - 1] = 0x7f80;
                    }
                }
                p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_a));
                p.r_w0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_b));
                p.r_in1 = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_a));
                for (0..p.v.n_out) |i| {
                    p.h_f16_su[i] = try p.a.alloc(f16, D);
                    for (p.h_f16_su[i]) |*x| x.* = if (fill == .stress) @as(f16, 2.0) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.2);
                    p.r_su[i] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_su[i]));
                    p.r_out[i] = try p.rig.output(rows * D * 2);
                }
            },
            .embed_rms, .df_embed => {
                const table_elems = @as(usize, p.vocab) * D;
                p.h_bf_a = try p.a.alloc(u16, table_elems);
                if (fill == .stress) {
                    @memset(p.h_bf_a, c.toBf16(64.0));
                } else {
                    for (p.h_bf_a) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 2.0);
                    if (fill == .nonfinite) {
                        p.h_bf_a[@as(usize, p.anchor_tok) * D] = 0x7fc1;
                        p.h_bf_a[@as(usize, p.mask_tok) * D + 1] = 0x7f80;
                    }
                }
                const padded = try p.a.alloc(u8, table_elems * 2 + p.v.odd_off + 8);
                defer p.a.free(padded);
                @memset(padded, 0x5A);
                @memcpy(padded[p.v.odd_off..][0 .. table_elems * 2], std.mem.sliceAsBytes(p.h_bf_a));
                p.r_in0 = try p.rig.input(padded);
                if (p.v.kind == .embed_rms) {
                    p.h_ids = try p.a.alloc(u32, rows);
                    for (p.h_ids, 0..) |*id, i| id.* = if (i == 0) p.anchor_tok else if (i == 1) p.mask_tok else @intCast((i * 5 + 1) % p.vocab);
                    p.r_ids = try p.rig.input(std.mem.sliceAsBytes(p.h_ids));
                }
                p.r_out[0] = try p.rig.output(rows * D * 2);
            },
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const D: u32 = @intCast(p.shape.k);
        if (p.v.kind == .post_rstd) {
            @memcpy(p.rig.bytes(p.r_res_work, p.shape.rows * p.shape.k * 2), std.mem.sliceAsBytes(p.h_bf_a));
        }
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        switch (p.v.kind) {
            .swiglu_rot => {
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_in1.buf, p.r_in1.off, 1);
                e.setBuffer(p.r_sv[0].buf, p.r_sv[0].off, 2);
                e.setBuffer(p.r_sv[1].buf, p.r_sv[1].off, 3);
                e.setBuffer(p.r_su[0].buf, p.r_su[0].off, 4);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 5);
                e.setValue(SwigluArgs{ .I = D, .rows = rows, .gate_sv_signs = 0, .up_sv_signs = 0, .down_su_signs = 0 }, 6);
                e.dispatchGroups(mtl.Size.of(D / 128, rows, 1), mtl.Size.of(32, 1, 1));
            },
            .qkvg_rope => {
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_in1.buf, p.r_in1.off, 1);
                e.setBuffer(p.r_in2.buf, p.r_in2.off, 2);
                e.setBuffer(p.r_in3.buf, p.r_in3.off, 3);
                for (0..4) |i| e.setBuffer(p.r_sv[i].buf, p.r_sv[i].off, 4 + i);
                for (0..4) |i| e.setBuffer(p.r_out[i].buf, p.r_out[i].off, 8 + i);
                e.setBuffer(p.r_mrows.buf, p.r_mrows.off, 12);
                e.setValue(QkvgRopeArgs{
                    .rows = rows,
                    .n_heads = p.n_heads,
                    .n_kv = p.n_kv,
                    .kv_stride_slot = rows,
                    .ring_mask = 0,
                    .sv_signs_mask = 0,
                    .rope_mode = p.v.rope_mode,
                    .eps = p.eps,
                    .qk_scale = p.qk_scale,
                    .theta = p.v.theta,
                }, 13);
                e.dispatchGroups(mtl.Size.of(2 * p.n_heads + p.n_kv, rows, 1), mtl.Size.of(32, 1, 1));
            },
            .post_rstd => {
                e.setBuffer(p.r_res_work.buf, p.r_res_work.off, 0);
                e.setBuffer(p.r_in1.buf, p.r_in1.off, 1);
                e.setBuffer(p.r_w0.buf, p.r_w0.off, 2);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 3);
                e.setValue(PostRstdArgs{ .D = D, .rows = rows, .has_post = 1, .has_next = 1, .post_eps = p.post_eps, .next_eps = p.eps }, 4);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .norm_rot => {
                e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
                e.setBuffer(p.r_w0.buf, p.r_w0.off, 1);
                e.setBuffer(p.r_in1.buf, p.r_in1.off, 2);
                for (0..4) |i| {
                    const su = if (i < p.v.n_out) p.r_su[i] else p.r_su[0];
                    const rv = if (i < p.v.n_out) p.r_out[i] else p.r_out[0];
                    e.setBuffer(su.buf, su.off, 3 + i);
                    e.setBuffer(rv.buf, rv.off, 7 + i);
                }
                e.setValue(NormRotArgs{ .D = D, .rows = rows, .add_one = @intFromBool(p.v.add_one), .n_out = p.v.n_out, .su_signs_mask = 0 }, 11);
                e.dispatchGroups(mtl.Size.of(D / 128, rows, p.v.n_out), mtl.Size.of(32, 1, 1));
            },
            .embed_rms => {
                e.setBuffer(p.r_ids.buf, p.r_ids.off, 0);
                e.setBuffer(p.r_in0.buf, p.r_in0.off + p.v.odd_off, 1);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 2);
                e.setValue(NormArgs{ .D = D, .rows = rows, .x_stride = D, .y_stride = D, .eps = p.eps }, 3);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .df_embed => {
                e.setBuffer(p.r_in0.buf, p.r_in0.off + p.v.odd_off, 0);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 1);
                e.setValue(DfEmbedArgs{ .hidden = D, .block = rows, .anchor_tok = p.anchor_tok, .mask_tok = p.mask_tok }, 2);
                e.dispatchGroups(mtl.Size.of((D / 4 + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return switch (p.v.kind) {
            .norm_rot => @as(usize, p.v.n_out) * p.shape.rows * p.shape.k,
            .post_rstd => p.shape.rows,
            .qkvg_rope => p.shape.rows * (2 * @as(usize, p.n_heads) * 128 + 2 * @as(usize, p.n_kv) * 128),
            else => p.shape.rows * p.shape.k,
        };
    }

    fn eval(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const sv_c = [4][]const f16{ p.h_f16_sv[0], p.h_f16_sv[1], p.h_f16_sv[2], p.h_f16_sv[3] };
        const su_c = [4][]const f16{ p.h_f16_su[0], p.h_f16_su[1], p.h_f16_su[2], p.h_f16_su[3] };
        switch (p.v.kind) {
            .swiglu_rot => ref.evalSwiglu(p.shape.rows, p.shape.k, p.h_f32_a, p.h_f32_b, p.h_f16_sv[0], p.h_f16_sv[1], p.h_f16_su[0], acc, order, want, mag),
            .qkvg_rope => ref.evalQkvgRope(p.shape.rows, p.n_heads, p.n_kv, p.h_f32_a, p.h_f32_b, p.h_f32_c, p.h_f32_d, sv_c, p.h_mrows, p.eps, p.qk_scale, p.v.theta, acc, order, want, mag),
            .post_rstd => try ref.evalPostRstd(p.a, p.shape.rows, p.shape.k, p.h_bf_a, p.h_bf_b, p.h_bf_c, p.post_eps, p.eps, acc, order, want, mag),
            .norm_rot => try ref.evalNormRot(p.a, p.shape.rows, p.shape.k, p.h_bf_a, p.h_bf_b, p.h_f32_a, su_c, p.v.n_out, p.v.add_one, acc, order, want, mag),
            .embed_rms => try ref.evalEmbedRms(p.a, p.shape.rows, p.shape.k, p.h_bf_a, p.h_ids, p.eps, acc, order, want, mag),
            .df_embed => ref.evalDfEmbed(p.shape.rows, p.shape.k, p.h_bf_a, p.anchor_tok, p.mask_tok, want, mag),
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.eval(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const is_copy = (p.v.kind == .df_embed);
        const out_dt: @FieldType(c.Spec, "out") = switch (p.v.kind) {
            .swiglu_rot, .norm_rot => .f16,
            .post_rstd => .f32,
            .qkvg_rope, .embed_rms, .df_embed => .bf16,
        };
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = if (is_copy) .none else .f32,
                .depth = depthOf,
                .ops = if (is_copy) 0 else 8,
                .out = out_dt,
                .nan = .propagate,
                .served = &p.served_buf,
                .sums = if (is_copy)
                    .{ .f16 = 0, .bf16 = 0, .exact = true, .why = copy_why }
                else
                    .{ .f16 = 4, .bf16 = 0, .exact = false, .why = sums_why },
            },
            .ctx = p,
            .vt = if (is_copy) &vt_copy else &vt_full,
            .control = switch (p.v.ctl) {
                .none => null,
                .fp16_ss => .sums,
                .drop_silu, .drop_qk_scale, .drop_add_one, .bad_byte_shift, .swap_mask => .shapes,
            },
        };
    }

    const vt_full = g.hooks(Probe);
    const vt_copy = blk: {
        var v = vt_full;
        v.simulate = null;
        break :blk v;
    };
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,
    tree: ?*mg_tree.Suite = null,
    tree_attn: ?*mg_tree_attn.Suite = null,
    tree_sample: ?*mg_tree_sample.Suite = null,
    attn: ?*mg_attn.Suite = null,
    df_batch: ?*mg_df_batch.Suite = null,
    attn_gqa16: ?*mg_attn_gqa16.Suite = null,
    tree_gqa_block: ?*mg_tree_gqa_block.Suite = null,
    tree_attn_nax: ?*mg_tree_attn_nax.Suite = null,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (variants) |v| {
            if (only) |needle| if (std.mem.indexOf(u8, v.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, v);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        s.tree = try mg_tree.Suite.create(a, device, queue, kernels, only);
        s.tree_attn = try mg_tree_attn.Suite.create(a, device, queue, kernels, only);
        s.tree_sample = try mg_tree_sample.Suite.create(a, device, queue, kernels, only);
        s.attn = try mg_attn.Suite.create(a, device, queue, kernels, only);
        s.df_batch = try mg_df_batch.Suite.create(a, device, queue, kernels, only);
        s.attn_gqa16 = try mg_attn_gqa16.Suite.create(a, device, queue, kernels, only);
        s.tree_gqa_block = try mg_tree_gqa_block.Suite.create(a, device, queue, kernels, only);
        s.tree_attn_nax = try mg_tree_attn_nax.Suite.create(a, device, queue, kernels, only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.tree_attn_nax) |tn| tn.destroy();
        if (s.tree_gqa_block) |tgb| tgb.destroy();
        if (s.attn_gqa16) |ag| ag.destroy();
        if (s.df_batch) |db| db.destroy();
        if (s.attn) |at| at.destroy();
        if (s.tree_sample) |ts| ts.destroy();
        if (s.tree_attn) |ta| ta.destroy();
        if (s.tree) |t| t.destroy();
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
