//! Five-gate Metal contract suite for Muse Glimmer 1.5 Tree-DFlash2 kernels (6 kernels + 6 planted red controls).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const tref = @import("metal_muse_glimmer_tree_ref.zig");
const tree_rope = @import("metal_muse_glimmer_tree_rope.zig");

const c = contract.spec;
const g = contract.gates;
const TreeRowMeta = tref.TreeRowMeta;

const base = "muse_glimmer exl3 tree ";
const copy_why = "exact bf16 copy along strictly increasing winning tree path, no arithmetic reductions";
const sums_why = "fp32 reductions and softmax in tree kernels match fp64 reference";
const edge_rule = "NaN unary scores yield 0 probability after softmax; invalid vocab ids receive 0 probability";

const Kind = enum { qk_rope, exl3_qkvg, attn_split, df_qk_rope, compact_kv, df_edges };
const Control = enum { none, bad_rope_pos, bad_exl3_rope, drop_anc_mask, bad_df_rope, drop_ring_mask, drop_pred_cb };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = base ++ "mg_tree_qk_norm_rope_kv", .kind = .qk_rope },
    .{ .name = base ++ "mg_tree_exl3_qkvg_rot_out_rope_kv", .kind = .exl3_qkvg },
    .{ .name = base ++ "mg_tree_attn_split", .kind = .attn_split },
    .{ .name = base ++ "mg_tree_df_qk_norm_rope_kv", .kind = .df_qk_rope },
    .{ .name = base ++ "mg_tree_compact_kv", .kind = .compact_kv },
    .{ .name = base ++ "mg_df_tree_edges", .kind = .df_edges },
    .{ .name = base ++ "control: qk_rope wrong rope_pos", .kind = .qk_rope, .ctl = .bad_rope_pos },
    .{ .name = base ++ "control: exl3_qkvg wrong rope_pos", .kind = .exl3_qkvg, .ctl = .bad_exl3_rope },
    .{ .name = base ++ "control: attn_split drop anc_mask", .kind = .attn_split, .ctl = .drop_anc_mask },
    .{ .name = base ++ "control: df_qk_rope wrong rope_pos", .kind = .df_qk_rope, .ctl = .bad_df_rope },
    .{ .name = base ++ "control: compact_kv drop ring_mask", .kind = .compact_kv, .ctl = .drop_ring_mask },
    .{ .name = base ++ "control: df_edges drop pred_cb", .kind = .df_edges, .ctl = .drop_pred_cb },
};

const QkRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, kv_stride_slot: u32, ring_mask: u32, eps: f32, qk_scale: f32, theta: f32 };
const Exl3QkvgRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, kv_stride_slot: u32, ring_mask: u32, sv_signs_mask: u32, rope_mode: u32 = 0, eps: f32, qk_scale: f32, theta: f32 };
const TreeAttnArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, kv_stride_slot: u32, ring_mask: u32, window: u32, splits: u32, sm_scale: f32, base_pos: u32 };
const TreeDfQkRopeArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, ring_size: u32, ring_mask: u32, slot: u32, pos0: u32, mode: u32, eps: f32, theta: f32 };
const TreeCompactArgs = extern struct { slot: u32, kv_stride_slot: u32, ring_mask: u32, n_kv: u32, head_dim: u32, base_pos: u32, path_len: u32, path: [16]u32 };
const DfTreeEdgesArgs = extern struct { slots: u32, rank: u32, top: u32, vocab: u32, anchor_tok: u32 };

fn depthOf(sh: c.Shape) usize {
    return @max(sh.k, 128);
}

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn fillBf16(rng: std.Random, fill: g.Fill, dst: []u16, scale: f32) void {
    if (fill == .stress) {
        for (dst, 0..) |*x, i| x.* = c.toBf16(if ((i & 1) == 0) scale * 8.0 else -scale * 4.0);
        return;
    }
    for (dst) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF32(rng: std.Random, fill: g.Fill, dst: []f32, scale: f32) void {
    if (fill == .stress) {
        for (dst, 0..) |*x, i| x.* = if ((i & 1) == 0) scale * 8.0 else -scale * 4.0;
        return;
    }
    for (dst) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * scale;
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const src = sources.muse_glimmer_tree;
    const fn_name: []const u8 = switch (v.kind) {
        .qk_rope => "mg_tree_qk_norm_rope_kv",
        .exl3_qkvg => "mg_tree_exl3_qkvg_rot_out_rope_kv",
        .attn_split => "mg_tree_attn_split",
        .df_qk_rope => "mg_tree_df_qk_norm_rope_kv",
        .compact_kv => "mg_tree_compact_kv",
        .df_edges => "mg_df_tree_edges",
    };
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .bad_rope_pos => "const float ang = float(meta.rope_pos) * inv_freq;",
        .bad_exl3_rope => "const float ang_a = float(meta.rope_pos) * inv_a;",
        .drop_anc_mask => "if (((meta.anc_mask >> j) & 1u) != 0u) anc_rows[n_anc++] = uchar(j);",
        .bad_df_rope => "const uint cpos = meta.cache_pos & a.ring_mask;",
        .drop_ring_mask => "const uint dst_c = (a.ring_mask != 0u) ? (dst_pos & a.ring_mask) : dst_pos;",
        .drop_pred_cb => "float(pred_cb[ulong(prev) * 256u + tid])",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .bad_rope_pos => "const float ang = float(meta.cache_pos) * inv_freq;",
        .bad_exl3_rope => "const float ang_a = float(meta.cache_pos) * inv_a;",
        .drop_anc_mask => "anc_rows[n_anc++] = uchar(j);",
        .bad_df_rope => "const uint cpos = meta.rope_pos & a.ring_mask;",
        .drop_ring_mask => "const uint dst_c = dst_pos & (a.ring_mask >> 1);",
        .drop_pred_cb => "1.0f",
        .none => unreachable,
    };
    if (std.mem.indexOf(u8, src, needle) == null) return error.ControlNotPlanted;
    const mutated = try std.mem.replaceOwned(u8, a, src, needle, repl);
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
    base_pos: u32 = 12,
    ring_size: u32 = 16,
    n_heads: u32 = 4,
    n_kv: u32 = 1,
    eps: f32 = 1e-6,
    qk_scale: f32 = 3.87,
    theta: f32 = 500000.0,
    vocab: u32 = 16,
    anchor_tok: u32 = 3,
    tm: [6]TreeRowMeta = .{
        .{ .slot = 0, .rope_pos = 12, .cache_pos = 12, .anc_mask = 0b000001 },
        .{ .slot = 0, .rope_pos = 13, .cache_pos = 13, .anc_mask = 0b000011 },
        .{ .slot = 0, .rope_pos = 13, .cache_pos = 14, .anc_mask = 0b000101 },
        .{ .slot = 0, .rope_pos = 14, .cache_pos = 15, .anc_mask = 0b001101 },
        .{ .slot = 0, .rope_pos = 14, .cache_pos = 16, .anc_mask = 0b010101 },
        .{ .slot = 0, .rope_pos = 15, .cache_pos = 17, .anc_mask = 0b110101 },
    },

    h_u16_a: []u16 = &.{},
    h_u16_b: []u16 = &.{},
    h_u16_c: []u16 = &.{},
    h_u16_d: []u16 = &.{},
    h_f16_a: []f16 = &.{},
    h_f16_b: []f16 = &.{},
    h_f32_a: []f32 = &.{},
    h_f32_b: []f32 = &.{},
    h_f32_c: []f32 = &.{},
    h_f32_d: []f32 = &.{},
    h_u32: []u32 = &.{},

    r_in: [8]rig_.Ref = undefined,
    r_out: [4]rig_.Ref = undefined,
    r_sc: [4]rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipe = try compilePipe(a, device, v),
        };
        p.served_buf = .{
            .{ .rows = 4, .n = 128, .k = 128 },
            .{ .rows = 6, .n = 128, .k = 128 },
        };
        return p;
    }

    fn drop(p: *Probe) void {
        inline for (.{ "h_u16_a", "h_u16_b", "h_u16_c", "h_u16_d" }) |f| {
            p.a.free(@field(p, f));
            @field(p, f) = &.{};
        }
        inline for (.{ "h_f16_a", "h_f16_b" }) |f| {
            p.a.free(@field(p, f));
            @field(p, f) = &.{};
        }
        inline for (.{ "h_f32_a", "h_f32_b", "h_f32_c", "h_f32_d" }) |f| {
            p.a.free(@field(p, f));
            @field(p, f) = &.{};
        }
        p.a.free(p.h_u32);
        p.h_u32 = &.{};
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.drop();
        p.pipe.deinit();
        p.rig.deinit();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 6) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;
        const HD: usize = 128;

        switch (p.v.kind) {
            .qk_rope => {
                const q_n = rows * p.n_heads * HD;
                const kv_n = rows * p.n_kv * HD;
                const c_n = p.ring_size * p.n_kv * HD;
                p.h_u16_a = try p.a.alloc(u16, q_n);
                p.h_u16_b = try p.a.alloc(u16, kv_n);
                p.h_u16_c = try p.a.alloc(u16, kv_n);
                fillBf16(rng, fill, p.h_u16_a, 0.5);
                fillBf16(rng, fill, p.h_u16_b, 0.5);
                fillBf16(rng, fill, p.h_u16_c, 0.5);
                if (fill == .nonfinite) p.h_u16_a[0] = 0x7fc1;
                p.r_out[0] = try p.rig.output(q_n * 2);
                p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_b));
                p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_c));
                p.r_out[1] = try p.rig.output(c_n * 2);
                p.r_sc[0] = try p.rig.scratch(c_n * 2);
                p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.tm[0..rows]));
            },
            .exl3_qkvg => {
                const q_n = rows * p.n_heads * HD;
                const kv_n = rows * p.n_kv * HD;
                const c_n = p.ring_size * p.n_kv * HD;
                p.h_f32_a = try p.a.alloc(f32, q_n);
                p.h_f32_b = try p.a.alloc(f32, kv_n);
                p.h_f32_c = try p.a.alloc(f32, kv_n);
                p.h_f32_d = try p.a.alloc(f32, q_n);
                p.h_f16_a = try p.a.alloc(f16, p.n_heads * HD);
                p.h_f16_b = try p.a.alloc(f16, p.n_kv * HD);
                fillF32(rng, fill, p.h_f32_a, 0.5);
                fillF32(rng, fill, p.h_f32_b, 0.5);
                fillF32(rng, fill, p.h_f32_c, 0.5);
                fillF32(rng, fill, p.h_f32_d, 0.5);
                if (fill == .nonfinite) p.h_f32_a[0] = std.math.nan(f32);
                for (p.h_f16_a) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
                for (p.h_f16_b) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
                p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_a));
                p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_b));
                p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_c));
                p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_d));
                p.r_in[4] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_a));
                p.r_in[5] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_b));
                p.r_in[6] = try p.rig.input(std.mem.sliceAsBytes(p.tm[0..rows]));
                p.r_out[0] = try p.rig.output(q_n * 2);
                p.r_sc[0] = try p.rig.scratch(q_n * 2);
                p.r_out[1] = try p.rig.output(c_n * 2);
                p.r_sc[1] = try p.rig.scratch(c_n * 2);
            },
            .attn_split => {
                const q_n = rows * p.n_heads * HD;
                const c_n = p.ring_size * p.n_kv * HD;
                p.h_u16_a = try p.a.alloc(u16, q_n);
                p.h_u16_b = try p.a.alloc(u16, c_n);
                p.h_u16_c = try p.a.alloc(u16, c_n);
                p.h_u16_d = try p.a.alloc(u16, q_n);
                fillBf16(rng, fill, p.h_u16_a, 0.3);
                fillBf16(rng, fill, p.h_u16_b, 0.3);
                fillBf16(rng, fill, p.h_u16_c, 0.3);
                fillBf16(rng, fill, p.h_u16_d, 0.5);
                if (fill == .nonfinite) p.h_u16_a[0] = 0x7fc1;
                p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_a));
                p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_b));
                p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_c));
                p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.tm[0..rows]));
                p.r_in[4] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_d));
                p.r_out[0] = try p.rig.output(q_n * 2);
                p.r_sc[0] = try p.rig.scratch(rows * p.n_heads * HD * 4);
                p.r_sc[1] = try p.rig.scratch(rows * p.n_heads * 4);
                p.r_sc[2] = try p.rig.scratch(rows * p.n_heads * 4);
            },
            .df_qk_rope => {
                const kv_n = rows * p.n_kv * HD;
                const c_n = p.ring_size * p.n_kv * HD;
                p.h_u16_a = try p.a.alloc(u16, kv_n);
                p.h_u16_b = try p.a.alloc(u16, kv_n);
                p.h_u16_c = try p.a.alloc(u16, HD);
                fillBf16(rng, fill, p.h_u16_a, 0.5);
                fillBf16(rng, fill, p.h_u16_b, 0.5);
                fillBf16(rng, fill, p.h_u16_c, 0.5);
                if (fill == .nonfinite) p.h_u16_a[0] = 0x7fc1;
                p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_a));
                p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_b));
                p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_c));
                p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.tm[0..rows]));
                p.r_out[0] = try p.rig.output(c_n * 2);
                p.r_sc[0] = try p.rig.scratch(c_n * 2);
            },
            .compact_kv => {
                const c_n = p.ring_size * p.n_kv * HD;
                p.h_u16_a = try p.a.alloc(u16, c_n);
                p.h_u16_b = try p.a.alloc(u16, c_n);
                for (p.h_u16_a, 0..) |*x, i| x.* = @truncate(0x3C00 +% i * 7);
                for (p.h_u16_b, 0..) |*x, i| x.* = @truncate(0x3D00 +% i * 11);
                p.r_out[0] = try p.rig.output(c_n * 2);
                p.r_out[1] = try p.rig.output(c_n * 2);
            },
            .df_edges => {
                const slots: usize = @min(rows, 4);
                const top: usize = 16;
                const rank: usize = 256;
                p.h_f32_a = try p.a.alloc(f32, slots * top);
                p.h_u32 = try p.a.alloc(u32, slots * top);
                p.h_u16_a = try p.a.alloc(u16, slots * rank);
                p.h_u16_b = try p.a.alloc(u16, p.vocab * rank);
                p.h_u16_c = try p.a.alloc(u16, p.vocab * rank);
                fillF32(rng, fill, p.h_f32_a, 1.0);
                if (fill == .nonfinite) p.h_f32_a[0] = std.math.nan(f32);
                for (p.h_u32, 0..) |*x, i| x.* = @intCast((i * 5 + 1) % p.vocab);
                fillBf16(rng, fill, p.h_u16_a, 0.3);
                fillBf16(rng, fill, p.h_u16_b, 0.3);
                fillBf16(rng, fill, p.h_u16_c, 0.3);
                p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_a));
                p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_u32));
                p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_a));
                p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_b));
                p.r_in[4] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_c));
                p.r_out[0] = try p.rig.output(slots * top * top * 4);
            },
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const c_n = p.ring_size * p.n_kv * 128;
        switch (p.v.kind) {
            .qk_rope => {
                @memcpy(p.rig.bytes(p.r_out[0], p.h_u16_a.len * 2), std.mem.sliceAsBytes(p.h_u16_a));
                @memset(p.rig.bytes(p.r_out[1], c_n * 2), 0);
            },
            .exl3_qkvg => @memset(p.rig.bytes(p.r_out[1], c_n * 2), 0),
            .df_qk_rope => @memset(p.rig.bytes(p.r_out[0], c_n * 2), 0),
            .compact_kv => {
                @memcpy(p.rig.bytes(p.r_out[0], c_n * 2), std.mem.sliceAsBytes(p.h_u16_a));
                @memcpy(p.rig.bytes(p.r_out[1], c_n * 2), std.mem.sliceAsBytes(p.h_u16_b));
            },
            else => {},
        }
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        switch (p.v.kind) {
            .qk_rope => {
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 0);
                e.setBuffer(p.r_in[0].buf, p.r_in[0].off, 1);
                e.setBuffer(p.r_in[1].buf, p.r_in[1].off, 2);
                e.setBuffer(p.r_out[1].buf, p.r_out[1].off, 3);
                e.setBuffer(p.r_sc[0].buf, p.r_sc[0].off, 4);
                e.setBuffer(p.r_in[2].buf, p.r_in[2].off, 5);
                e.setValue(QkRopeArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .eps = p.eps, .qk_scale = p.qk_scale, .theta = p.theta }, 6);
                e.dispatchGroups(mtl.Size.of(p.n_heads + p.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            },
            .exl3_qkvg => {
                for (0..4) |i| e.setBuffer(p.r_in[i].buf, p.r_in[i].off, i);
                e.setBuffer(p.r_in[4].buf, p.r_in[4].off, 4);
                e.setBuffer(p.r_in[5].buf, p.r_in[5].off, 5);
                e.setBuffer(p.r_in[5].buf, p.r_in[5].off, 6);
                e.setBuffer(p.r_in[4].buf, p.r_in[4].off, 7);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 8);
                e.setBuffer(p.r_sc[0].buf, p.r_sc[0].off, 9);
                e.setBuffer(p.r_out[1].buf, p.r_out[1].off, 10);
                e.setBuffer(p.r_sc[1].buf, p.r_sc[1].off, 11);
                e.setBuffer(p.r_in[6].buf, p.r_in[6].off, 12);
                e.setValue(Exl3QkvgRopeArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .sv_signs_mask = 0, .eps = p.eps, .qk_scale = p.qk_scale, .theta = p.theta }, 13);
                e.dispatchGroups(mtl.Size.of(2 * p.n_heads + p.n_kv, rows, 1), mtl.Size.of(32, 1, 1));
            },
            .attn_split => {
                e.setBuffer(p.r_in[0].buf, p.r_in[0].off, 0);
                e.setBuffer(p.r_in[1].buf, p.r_in[1].off, 1);
                e.setBuffer(p.r_in[2].buf, p.r_in[2].off, 2);
                e.setBuffer(p.r_in[3].buf, p.r_in[3].off, 3);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 4);
                e.setBuffer(p.r_sc[0].buf, p.r_sc[0].off, 5);
                e.setBuffer(p.r_sc[1].buf, p.r_sc[1].off, 6);
                e.setBuffer(p.r_sc[2].buf, p.r_sc[2].off, 7);
                e.setBuffer(p.r_in[4].buf, p.r_in[4].off, 8);
                e.setValue(TreeAttnArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .window = 8, .splits = 1, .sm_scale = 1.0 / @sqrt(128.0), .base_pos = p.base_pos }, 9);
                e.dispatchGroups(mtl.Size.of((p.n_heads + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .df_qk_rope => {
                e.setBuffer(p.r_in[0].buf, p.r_in[0].off, 0);
                e.setBuffer(p.r_in[1].buf, p.r_in[1].off, 1);
                e.setBuffer(p.r_in[2].buf, p.r_in[2].off, 2);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 3);
                e.setBuffer(p.r_sc[0].buf, p.r_sc[0].off, 4);
                e.setBuffer(p.r_in[3].buf, p.r_in[3].off, 5);
                e.setValue(TreeDfQkRopeArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .ring_size = p.ring_size, .ring_mask = p.ring_size - 1, .slot = 0, .pos0 = 0, .mode = 0, .eps = p.eps, .theta = p.theta }, 6);
                e.dispatchGroups(mtl.Size.of(p.n_kv, rows, 1), mtl.Size.of(64, 1, 1));
            },
            .compact_kv => {
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 0);
                e.setBuffer(p.r_out[1].buf, p.r_out[1].off, 1);
                var p16: [16]u32 = @splat(0);
                p16[0] = 0;
                p16[1] = 2;
                p16[2] = 4;
                p16[3] = 5;
                e.setValue(TreeCompactArgs{ .slot = 0, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .n_kv = p.n_kv, .head_dim = 128, .base_pos = p.base_pos, .path_len = 4, .path = p16 }, 2);
                e.dispatchGroups(mtl.Size.of(p.n_kv, 1, 1), mtl.Size.of(128, 1, 1));
            },
            .df_edges => {
                const slots: u32 = @min(rows, 4);
                for (0..5) |i| e.setBuffer(p.r_in[i].buf, p.r_in[i].off, i);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 5);
                e.setValue(DfTreeEdgesArgs{ .slots = slots, .rank = 256, .top = 16, .vocab = p.vocab, .anchor_tok = p.anchor_tok }, 6);
                e.dispatchGroups(mtl.Size.of(16, slots, 1), mtl.Size.of(256, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        const rows = p.shape.rows;
        const c_n = p.ring_size * p.n_kv * 128;
        return switch (p.v.kind) {
            .qk_rope, .exl3_qkvg => rows * p.n_heads * 128 + c_n,
            .attn_split => rows * p.n_heads * 128,
            .df_qk_rope => c_n,
            .compact_kv => c_n * 4,
            .df_edges => @as(usize, @min(rows, 4)) * 16 * 16,
        };
    }

    fn eval(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const rows = p.shape.rows;
        switch (p.v.kind) {
            .qk_rope => try tref.evalQkRope(p.a, rows, p.n_heads, p.n_kv, p.ring_size, p.h_u16_a, p.h_u16_b, p.tm[0..rows], p.eps, p.qk_scale, p.theta, acc, order, want, mag),
            .exl3_qkvg => try tref.evalExl3Qkvg(p.a, rows, p.n_heads, p.n_kv, p.ring_size, p.h_f32_a, p.h_f32_b, p.h_f16_a, p.h_f16_b, p.tm[0..rows], p.eps, p.qk_scale, p.theta, acc, order, want, mag),
            .attn_split => tref.evalAttnSplit(rows, p.n_heads, p.ring_size, p.base_pos, 8, p.h_u16_a, p.h_u16_b, p.h_u16_c, p.h_u16_d, p.tm[0..rows], acc, order, want, mag),
            .df_qk_rope => tref.evalDfQkRope(rows, p.ring_size, p.h_u16_a, p.h_u16_c, p.tm[0..rows], p.eps, p.theta, acc, order, want, mag),
            .compact_kv => {
                @memset(want, 0.0);
                if (mag) |mb| @memset(mb, 0.0);
            },
            .df_edges => tref.evalDfEdges(@min(rows, 4), p.anchor_tok, p.h_f32_a, p.h_u32, p.h_u16_a, p.h_u16_b, p.h_u16_c, acc, order, want, mag),
        }
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.eval(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }

    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        if (p.v.kind == .df_edges) {
            const n = p.count();
            const want = try p.a.alloc(f64, n);
            defer p.a.free(want);
            tref.evalDfEdges(@min(p.shape.rows, 4), p.anchor_tok, p.h_f32_a, p.h_u32, p.h_u16_a, p.h_u16_b, p.h_u16_c, null, .sequential, want, null);
            const raw = p.rig.bytes(p.r_out[0], n * 4);
            for (want, 0..) |w, i| {
                const got: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                if (!std.math.isFinite(got)) return "df_edges produced non-finite probability";
                if (gate == .nonfinite and i == 0 and got != 0.0) return "df_edges NaN unary did not yield 0 probability";
                if (@abs(@as(f64, got) - w) > 5e-5) return "df_edges probability mismatch vs fp64 reference";
            }
            return null;
        }
        if (p.v.kind != .compact_kv) return null;
        const c_n = p.ring_size * p.n_kv * 128;
        const kc = try p.a.dupe(u16, p.h_u16_a);
        defer p.a.free(kc);
        const vc = try p.a.dupe(u16, p.h_u16_b);
        defer p.a.free(vc);
        const path = [_]u32{ 0, 2, 4, 5 };
        for (path, 0..) |sr, j| {
            if (sr == j) continue;
            const sc = (p.base_pos + sr) & (p.ring_size - 1);
            const dc = (p.base_pos + @as(u32, @intCast(j))) & (p.ring_size - 1);
            @memcpy(kc[dc * 128 ..][0..128], kc[sc * 128 ..][0..128]);
            @memcpy(vc[dc * 128 ..][0..128], vc[sc * 128 ..][0..128]);
        }
        const gk = p.rig.bytes(p.r_out[0], c_n * 2);
        const gv = p.rig.bytes(p.r_out[1], c_n * 2);
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(kc), gk) or !std.mem.eql(u8, std.mem.sliceAsBytes(vc), gv)) return "compacted KV mismatch";
        return null;
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const is_copy = (p.v.kind == .compact_kv);
        const is_f32 = (p.v.kind == .df_edges);
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = if (is_copy) .none else .f32,
                .depth = if (is_copy) noDepth else depthOf,
                .ops = if (is_copy) 0 else 16,
                .out = if (is_copy) .raw else if (is_f32) .f32 else .bf16,
                .nan = if (is_f32) .{ .stated = edge_rule } else .propagate,
                .served = &p.served_buf,
                .sums = .{
                    .f16 = 0,
                    .bf16 = 0,
                    .exact = true,
                    .why = if (is_copy) copy_why else sums_why,
                },
            },
            .ctx = p,
            .vt = if (is_copy) &vt_copy else if (is_f32) &vt_edges else &vt_full,
            .control = if (p.v.ctl == .none) null else .shapes,
        };
    }

    const vt_copy = blk: {
        var v = g.hooks(Probe);
        v.simulate = null;
        break :blk v;
    };
    const vt_edges = g.hooks(Probe);
    const vt_full = blk: {
        var v = g.hooks(Probe);
        v.check = null;
        break :blk v;
    };
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,
    rope: ?*tree_rope.Suite = null,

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
        s.rope = try tree_rope.Suite.create(a, device, queue, kernels, only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.rope) |r| r.destroy();
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
