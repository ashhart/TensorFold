//! Five-gate Metal contract suite for Muse Glimmer 1.5 EXL3 decode glue & 1-pass GQA tree-verify attention kernels.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const tref = @import("metal_muse_glimmer_tree_ref.zig");

const c = contract.spec;
const g = contract.gates;
const TreeRowMeta = tref.TreeRowMeta;

const base = "muse_glimmer exl3 tree_attn ";
const sums_why = "fp32 attention softmax, RMSNorm and 128-pt Sylvester Hadamard match fp64 reference";
const inv_sqrt128: f64 = 1.0 / @sqrt(@as(f64, 128.0));

const Kind = enum { rot_in, seam, reduce_rot, onepass4, onepass16, split_gqa4 };
const Control = enum { none, drop_su_scale, drop_seam_add_one, drop_sigmoid, drop_anc, drop_sm_scale, bad_split_idx };

const Variant = struct {
    name: []const u8,
    kind: Kind,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = base ++ "mg_exl3_rot_in", .kind = .rot_in },
    .{ .name = base ++ "mg_exl3_rot_out_post_norm_rot_in", .kind = .seam },
    .{ .name = base ++ "mg_exl3_attn_reduce_rot_in", .kind = .reduce_rot },
    .{ .name = base ++ "mg_tree_attn_1pass_rot_in", .kind = .onepass4 },
    .{ .name = base ++ "mg_tree_attn_1pass16_rot_in", .kind = .onepass16 },
    .{ .name = base ++ "mg_tree_attn_split_gqa4", .kind = .split_gqa4 },
    .{ .name = base ++ "control: rot_in drop su scale", .kind = .rot_in, .ctl = .drop_su_scale },
    .{ .name = base ++ "control: seam drop add_one", .kind = .seam, .ctl = .drop_seam_add_one },
    .{ .name = base ++ "control: reduce_rot drop sigmoid", .kind = .reduce_rot, .ctl = .drop_sigmoid },
    .{ .name = base ++ "control: onepass4 drop anc_mask", .kind = .onepass4, .ctl = .drop_anc },
    .{ .name = base ++ "control: onepass16 drop sm_scale", .kind = .onepass16, .ctl = .drop_sm_scale },
    .{ .name = base ++ "control: split_gqa4 bad split_idx", .kind = .split_gqa4, .ctl = .bad_split_idx },
};

const RotInArgs = extern struct { D: u32, rows: u32, su_signs: u32 };
const SeamArgs = extern struct { D: u32, rows: u32, has_post: u32, add_one: u32, n_out: u32, sv_signs: u32, su_signs_mask: u32, ntaps: u32, tap_idx: u32, post_eps: f32, next_eps: f32 };
const ReduceRotArgs = extern struct { rows: u32, n_heads: u32, splits: u32, su_signs: u32 };
const TreeAttnArgs = extern struct { rows: u32, n_heads: u32, n_kv: u32, head_dim: u32, kv_stride_slot: u32, ring_mask: u32, window: u32, splits: u32, sm_scale: f32, base_pos: u32 };

fn depthOf(sh: c.Shape) usize {
    return @max(sh.k, 128);
}

fn fillBf16(rng: std.Random, fill: g.Fill, dst: []u16, scale: f32) void {
    if (fill == .stress) {
        for (dst, 0..) |*x, i| x.* = c.toBf16(if ((i & 1) == 0) scale * 4.0 else -scale * 2.0);
        return;
    }
    for (dst) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF32(rng: std.Random, fill: g.Fill, dst: []f32, scale: f32) void {
    if (fill == .stress) {
        for (dst, 0..) |*x, i| x.* = if ((i & 1) == 0) scale * 4.0 else -scale * 2.0;
        return;
    }
    for (dst) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * scale;
}

fn sumSlice(vals: []const f64, acc: ?c.Accum, order: g.Order) f64 {
    if (acc) |a| return contract.rows.sumIn(a, order, vals);
    var s: f64 = 0.0;
    for (vals) |v| s += v;
    return s;
}

fn hadamard128(in_vals: []const f64, out_vals: []f64, acc: ?c.Accum, order: g.Order) void {
    var terms: [128]f64 = undefined;
    for (0..128) |i| {
        for (0..128) |j| {
            const sgn: f64 = if ((@popCount(i & j) & 1) == 1) -1.0 else 1.0;
            terms[j] = sgn * in_vals[j];
        }
        out_vals[i] = sumSlice(&terms, acc, order) * inv_sqrt128;
    }
}

fn compilePipe(a: std.mem.Allocator, device: mtl.Device, v: Variant) !mtl.Pipeline {
    const src = switch (v.kind) {
        .rot_in, .seam, .reduce_rot => sources.muse_glimmer_exl3_fuse,
        .onepass4, .onepass16, .split_gqa4 => sources.muse_glimmer_tree,
    };
    const fn_name: []const u8 = switch (v.kind) {
        .rot_in => "mg_exl3_rot_in",
        .seam => "mg_exl3_rot_out_post_norm_rot_in",
        .reduce_rot => "mg_exl3_attn_reduce_rot_in",
        .onepass4 => "mg_tree_attn_1pass_rot_in",
        .onepass16 => "mg_tree_attn_1pass16_rot_in",
        .split_gqa4 => "mg_tree_attn_split_gqa4",
    };
    if (v.ctl == .none) {
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return mtl.Pipeline.init(device, lib, fn_name, false);
    }
    const needle: []const u8 = switch (v.ctl) {
        .drop_su_scale => "const float4 p4 = xv * mg_exl3_scale4(su, k0, a.su_signs);",
        .drop_seam_add_one => "const float4 sc = a.add_one ? (1.0f + wv) : wv;",
        .drop_sigmoid => "mg_sigmoid(gv.x) * av.x",
        .drop_anc => "for (uint j = 0u; j < row_lim; ++j) if (((meta.anc_mask >> j) & 1u) != 0u) anc_rows[n_anc++] = uchar(j);",
        .drop_sm_scale => "simd_sum(dot(qv[i], kv)) * sm_scale;",
        .bad_split_idx => "const uint h0 = tg.x * 4u, r = tg.y, sp = tg.z * 4u + sg;",
        .none => unreachable,
    };
    const repl: []const u8 = switch (v.ctl) {
        .drop_su_scale => "const float4 p4 = xv;",
        .drop_seam_add_one => "const float4 sc = wv;",
        .drop_sigmoid => "av.x",
        .drop_anc => "for (uint j = 0u; j < row_lim; ++j) anc_rows[n_anc++] = uchar(j);",
        .drop_sm_scale => "simd_sum(dot(qv[i], kv));",
        .bad_split_idx => "const uint h0 = tg.x * 4u, r = tg.y, sp = tg.z * 4u;",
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
    splits: u32 = 4,
    post_eps: f32 = 1e-5,
    next_eps: f32 = 1e-6,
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
    h_f16_su: []f16 = &.{},
    h_f16_sv: []f16 = &.{},
    h_f32_o: []f32 = &.{},
    h_f32_m: []f32 = &.{},
    h_f32_l: []f32 = &.{},
    r_in: [6]rig_.Ref = undefined,
    r_sc: [2]rig_.Ref = undefined,
    r_out: [3]rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant) !Probe {
        var p = Probe{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .pipe = try compilePipe(a, device, v) };
        p.served_buf = if (v.kind == .rot_in or v.kind == .seam) .{ .{ .rows = 4, .n = 256, .k = 256 }, .{ .rows = 6, .n = 512, .k = 512 } } else .{ .{ .rows = 4, .n = 128, .k = 128 }, .{ .rows = 6, .n = 128, .k = 128 } };
        return p;
    }

    fn drop(p: *Probe) void {
        inline for (.{ "h_u16_a", "h_u16_b", "h_u16_c", "h_u16_d", "h_f16_su", "h_f16_sv", "h_f32_o", "h_f32_m", "h_f32_l" }) |f| {
            p.a.free(@field(p, f));
            @field(p, f) = &.{};
        }
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.drop();
        p.pipe.deinit();
        p.rig.deinit();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 6) return false;
        if ((p.v.kind == .rot_in or p.v.kind == .seam) and (shape.k == 0 or shape.k % 128 != 0 or shape.k > 8192)) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows = shape.rows;

        if (p.v.kind == .rot_in) {
            const D = shape.k;
            p.h_u16_a = try p.a.alloc(u16, rows * D);
            p.h_f16_su = try p.a.alloc(f16, D);
            fillBf16(rng, fill, p.h_u16_a, 0.5);
            for (p.h_f16_su) |*x| x.* = if (fill == .stress) @as(f16, 0.5) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 1.2);
            if (fill == .nonfinite) p.h_u16_a[0] = 0x7fc1;
            p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_a));
            p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_su));
            p.r_out[0] = try p.rig.output(rows * D * 2);
            return true;
        }
        if (p.v.kind == .seam) {
            const D = shape.k;
            p.h_u16_a = try p.a.alloc(u16, rows * D);
            p.h_f32_o = try p.a.alloc(f32, rows * D);
            p.h_f16_sv = try p.a.alloc(f16, D);
            p.h_u16_b = try p.a.alloc(u16, D);
            p.h_u16_c = try p.a.alloc(u16, D);
            p.h_f16_su = try p.a.alloc(f16, D);
            fillBf16(rng, fill, p.h_u16_a, 0.5);
            fillF32(rng, fill, p.h_f32_o, 0.5);
            fillBf16(rng, fill, p.h_u16_b, 0.25);
            fillBf16(rng, fill, p.h_u16_c, 0.25);
            for (p.h_f16_sv) |*x| x.* = if (fill == .stress) @as(f16, 0.5) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.8);
            for (p.h_f16_su) |*x| x.* = if (fill == .stress) @as(f16, 0.5) else @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.8);
            if (fill == .nonfinite) p.h_f32_o[0] = std.math.nan(f32);
            p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_a));
            p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_o));
            p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_sv));
            p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_b));
            p.r_in[4] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_c));
            p.r_in[5] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_su));
            p.r_sc[0] = try p.rig.scratch(rows * D * 2);
            p.r_sc[1] = try p.rig.scratch(rows * D * 2);
            p.r_out[0] = try p.rig.output(rows * D * 2);
            return true;
        }

        const q_n = rows * p.n_heads * 128;
        if (p.v.kind == .reduce_rot) {
            const slots = rows * p.n_heads * p.splits;
            p.h_f32_o = try p.a.alloc(f32, slots * 128);
            p.h_f32_m = try p.a.alloc(f32, slots);
            p.h_f32_l = try p.a.alloc(f32, slots);
            p.h_u16_d = try p.a.alloc(u16, q_n);
            p.h_f16_su = try p.a.alloc(f16, p.n_heads * 128);
            fillF32(rng, fill, p.h_f32_o, 0.3);
            for (p.h_f32_m) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
            for (p.h_f32_l) |*x| x.* = 0.5 + rng.float(f32) * 2.0;
            fillBf16(rng, fill, p.h_u16_d, 0.5);
            for (p.h_f16_su) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
            if (fill == .nonfinite) p.h_f32_m[0] = std.math.nan(f32);
            p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_o));
            p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_m));
            p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_f32_l));
            p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_d));
            p.r_in[4] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_su));
            p.r_out[0] = try p.rig.output(q_n * 2);
            return true;
        }

        const c_n = p.ring_size * p.n_kv * 128;
        p.h_u16_a = try p.a.alloc(u16, q_n);
        p.h_u16_b = try p.a.alloc(u16, c_n);
        p.h_u16_c = try p.a.alloc(u16, c_n);
        fillBf16(rng, fill, p.h_u16_a, 0.3);
        fillBf16(rng, fill, p.h_u16_b, 0.3);
        fillBf16(rng, fill, p.h_u16_c, 0.3);
        if (fill == .nonfinite) p.h_u16_a[0] = 0x7fc1;
        p.r_in[0] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_a));
        p.r_in[1] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_b));
        p.r_in[2] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_c));
        p.r_in[3] = try p.rig.input(std.mem.sliceAsBytes(p.tm[0..rows]));
        if (p.v.kind == .split_gqa4) {
            const slots = rows * p.n_heads * p.splits;
            p.r_out[0] = try p.rig.output(slots * 128 * 4);
            p.r_out[1] = try p.rig.output(slots * 4);
            p.r_out[2] = try p.rig.output(slots * 4);
        } else {
            p.h_u16_d = try p.a.alloc(u16, q_n);
            p.h_f16_su = try p.a.alloc(f16, p.n_heads * 128);
            fillBf16(rng, fill, p.h_u16_d, 0.5);
            for (p.h_f16_su) |*x| x.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
            p.r_in[4] = try p.rig.input(std.mem.sliceAsBytes(p.h_u16_d));
            p.r_in[5] = try p.rig.input(std.mem.sliceAsBytes(p.h_f16_su));
            p.r_out[0] = try p.rig.output(q_n * 2);
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const D: u32 = @intCast(p.shape.k);
        if (p.v.kind == .seam) @memcpy(p.rig.bytes(p.r_sc[0], p.shape.rows * p.shape.k * 2), std.mem.sliceAsBytes(p.h_u16_a));
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        switch (p.v.kind) {
            .rot_in => {
                e.setBuffer(p.r_in[0].buf, p.r_in[0].off, 0);
                e.setBuffer(p.r_in[1].buf, p.r_in[1].off, 1);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 2);
                e.setValue(RotInArgs{ .D = D, .rows = rows, .su_signs = 0 }, 3);
                e.dispatchGroups(mtl.Size.of(D / 128, rows, 1), mtl.Size.of(32, 1, 1));
            },
            .seam => {
                e.setBuffer(p.r_sc[0].buf, p.r_sc[0].off, 0);
                e.setBuffer(p.r_in[1].buf, p.r_in[1].off, 1);
                e.setBuffer(p.r_in[2].buf, p.r_in[2].off, 2);
                e.setBuffer(p.r_in[3].buf, p.r_in[3].off, 3);
                e.setBuffer(p.r_in[4].buf, p.r_in[4].off, 4);
                e.setBuffer(p.r_sc[1].buf, p.r_sc[1].off, 5);
                for (0..4) |i| {
                    e.setBuffer(p.r_in[5].buf, p.r_in[5].off, 6 + i);
                    e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 10 + i);
                }
                e.setValue(SeamArgs{ .D = D, .rows = rows, .has_post = 1, .add_one = 1, .n_out = 1, .sv_signs = 0, .su_signs_mask = 0, .ntaps = 1, .tap_idx = 0, .post_eps = p.post_eps, .next_eps = p.next_eps }, 14);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
            },
            .reduce_rot => {
                for (0..5) |i| e.setBuffer(p.r_in[i].buf, p.r_in[i].off, i);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 5);
                e.setValue(ReduceRotArgs{ .rows = rows, .n_heads = p.n_heads, .splits = p.splits, .su_signs = 0 }, 6);
                e.dispatchGroups(mtl.Size.of((p.n_heads + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
            },
            .onepass4, .onepass16 => {
                for (0..6) |i| e.setBuffer(p.r_in[i].buf, p.r_in[i].off, i);
                e.setBuffer(p.r_out[0].buf, p.r_out[0].off, 6);
                e.setValue(TreeAttnArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .window = 8, .splits = 0, .sm_scale = 1.0 / @sqrt(128.0), .base_pos = p.base_pos }, 7);
                e.dispatchGroups(mtl.Size.of(p.n_heads / 2, rows, 1), mtl.Size.of(if (p.v.kind == .onepass16) 512 else 128, 1, 1));
            },
            .split_gqa4 => {
                for (0..4) |i| e.setBuffer(p.r_in[i].buf, p.r_in[i].off, i);
                for (0..3) |i| e.setBuffer(p.r_out[i].buf, p.r_out[i].off, 4 + i);
                e.setValue(TreeAttnArgs{ .rows = rows, .n_heads = p.n_heads, .n_kv = p.n_kv, .head_dim = 128, .kv_stride_slot = p.ring_size, .ring_mask = p.ring_size - 1, .window = 8, .splits = p.splits, .sm_scale = 1.0 / @sqrt(128.0), .base_pos = p.base_pos }, 7);
                e.dispatchGroups(mtl.Size.of(p.n_heads / 4, rows, (p.splits + 3) / 4), mtl.Size.of(128, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        const rows = p.shape.rows;
        return switch (p.v.kind) {
            .rot_in, .seam => rows * p.shape.k,
            .split_gqa4 => rows * p.n_heads * p.splits * 128,
            else => rows * p.n_heads * 128,
        };
    }

    fn eval(p: *Probe, acc: ?c.Accum, order: g.Order, want: []f64, mag: ?[]f64) !void {
        const rows = p.shape.rows;
        if (p.v.kind == .rot_in) {
            const D = p.shape.k;
            var h_in: [128]f64 = undefined;
            var h_out: [128]f64 = undefined;
            for (0..rows) |r| for (0..D / 128) |blk| {
                const bi = blk * 128;
                var l1: f64 = 0.0;
                for (0..128) |j| {
                    h_in[j] = tref.bfToF64(p.h_u16_a[r * D + bi + j]) * @as(f64, p.h_f16_su[bi + j]);
                    l1 += @abs(h_in[j]);
                }
                hadamard128(&h_in, &h_out, acc, order);
                for (0..128) |j| {
                    want[r * D + bi + j] = h_out[j];
                    if (mag) |mb| mb[r * D + bi + j] = @abs(h_out[j]) + l1 * inv_sqrt128 + 1.0;
                }
            };
            return;
        }
        if (p.v.kind == .seam) {
            const D = p.shape.k;
            const u = try p.a.alloc(f64, D);
            defer p.a.free(u);
            const nr = try p.a.alloc(f64, D);
            defer p.a.free(nr);
            const sq = try p.a.alloc(f64, D);
            defer p.a.free(sq);
            var h_in: [128]f64 = undefined;
            var h_out: [128]f64 = undefined;
            for (0..rows) |r| {
                for (0..D / 128) |blk| {
                    const bi = blk * 128;
                    for (0..128) |j| h_in[j] = p.h_f32_o[r * D + bi + j];
                    hadamard128(&h_in, &h_out, acc, order);
                    for (0..128) |j| {
                        u[bi + j] = tref.bfRound(h_out[j] * @as(f64, p.h_f16_sv[bi + j]));
                        sq[bi + j] = u[bi + j] * u[bi + j];
                    }
                }
                const rstd_p = 1.0 / @sqrt(sumSlice(sq, acc, order) / @as(f64, @floatFromInt(D)) + @as(f64, p.post_eps));
                for (0..D) |d| {
                    const normed = tref.bfRound((u[d] * rstd_p) * (1.0 + tref.bfToF64(p.h_u16_b[d])));
                    nr[d] = tref.bfRound(tref.bfToF64(p.h_u16_a[r * D + d]) + normed);
                    sq[d] = nr[d] * nr[d];
                }
                const rstd_n = 1.0 / @sqrt(sumSlice(sq, acc, order) / @as(f64, @floatFromInt(D)) + @as(f64, p.next_eps));
                for (0..D / 128) |blk| {
                    const bi = blk * 128;
                    var l1: f64 = 0.0;
                    for (0..128) |j| {
                        const yn = tref.bfRound((nr[bi + j] * rstd_n) * (1.0 + tref.bfToF64(p.h_u16_c[bi + j])));
                        h_in[j] = yn * @as(f64, p.h_f16_su[bi + j]);
                        l1 += @abs(h_in[j]);
                    }
                    hadamard128(&h_in, &h_out, acc, order);
                    for (0..128) |j| {
                        want[r * D + bi + j] = h_out[j];
                        if (mag) |mb| mb[r * D + bi + j] = @abs(h_out[j]) + l1 * inv_sqrt128 + 1.0;
                    }
                }
            }
            return;
        }
        if (p.v.kind == .reduce_rot) {
            var h_in: [128]f64 = undefined;
            var h_out: [128]f64 = undefined;
            for (0..rows) |r| for (0..p.n_heads) |h| {
                const base_sp = (r * p.n_heads + h) * p.splits;
                var m_max: f64 = -std.math.inf(f64);
                var has_nan = false;
                for (0..p.splits) |sp| {
                    const ms: f64 = p.h_f32_m[base_sp + sp];
                    const ls: f64 = p.h_f32_l[base_sp + sp];
                    if (std.math.isNan(ms) or std.math.isNan(ls)) has_nan = true else if (ms > m_max) m_max = ms;
                }
                var acc_v: [128]f64 = @splat(0.0);
                var l_tot: f64 = 0.0;
                if (has_nan) {
                    @memset(&acc_v, std.math.nan(f64));
                    l_tot = std.math.nan(f64);
                } else {
                    for (0..p.splits) |sp| {
                        const ms: f64 = p.h_f32_m[base_sp + sp];
                        const ls: f64 = p.h_f32_l[base_sp + sp];
                        if (ls > 0.0 and ms > -std.math.inf(f64)) {
                            const w = @exp(ms - m_max);
                            l_tot += ls * w;
                            for (0..128) |d| acc_v[d] += @as(f64, p.h_f32_o[(base_sp + sp) * 128 + d]) * w;
                        }
                    }
                }
                const qb = (r * p.n_heads + h) * 128;
                var l1: f64 = 0.0;
                for (0..128) |d| {
                    const av = if (std.math.isNan(l_tot)) std.math.nan(f64) else tref.bfRound(acc_v[d] / l_tot);
                    const gv = tref.bfToF64(p.h_u16_d[qb + d]);
                    const gbf = tref.bfRound((1.0 / (1.0 + @exp(-gv))) * av);
                    h_in[d] = gbf * @as(f64, p.h_f16_su[h * 128 + d]);
                    l1 += @abs(h_in[d]);
                }
                hadamard128(&h_in, &h_out, acc, order);
                for (0..128) |d| {
                    want[qb + d] = h_out[d];
                    if (mag) |mb| mb[qb + d] = @abs(h_out[d]) + l1 * inv_sqrt128 + 1.0;
                }
            };
            return;
        }
        if (p.v.kind == .split_gqa4) {
            const sm = 1.0 / @sqrt(128.0);
            var terms: [128]f64 = undefined;
            for (0..rows) |r| {
                const m = p.tm[r];
                var anc: [16]u32 = undefined;
                var na: usize = 0;
                for (0..rows) |j| if (((m.anc_mask >> @intCast(j)) & 1) != 0) {
                    anc[na] = @intCast(j);
                    na += 1;
                };
                const k_min: u32 = if (m.rope_pos + 1 > 8) m.rope_pos + 1 - 8 else 0;
                const k_len: u32 = (m.rope_pos + 1) - k_min;
                const chunk: u32 = (k_len + p.splits - 1) / p.splits;
                for (0..p.n_heads) |h| {
                    const qb = (r * p.n_heads + h) * 128;
                    for (0..p.splits) |sp| {
                        const s_lo = @min(k_len, @as(u32, @intCast(sp)) * chunk);
                        const s_hi = @min(k_len, s_lo + chunk);
                        const ob = ((r * p.n_heads + h) * p.splits + sp) * 128;
                        var mv: f64 = -std.math.inf(f64);
                        var acc_v: [128]f64 = @splat(0.0);
                        var mag_v: [128]f64 = @splat(0.0);
                        for (s_lo..s_hi) |t| {
                            const lp = k_min + @as(u32, @intCast(t));
                            const kp = if (lp < p.base_pos) lp else p.base_pos + anc[lp - p.base_pos];
                            const cp = kp & (p.ring_size - 1);
                            for (0..128) |d| terms[d] = tref.bfToF64(p.h_u16_a[qb + d]) * tref.bfToF64(p.h_u16_b[cp * 128 + d]);
                            const sc = sumSlice(&terms, acc, order) * sm;
                            const nm = if (std.math.isNan(sc) or std.math.isNan(mv)) std.math.nan(f64) else @max(mv, sc);
                            const eo = if (mv == -std.math.inf(f64)) 0.0 else @exp(mv - nm);
                            const ec = @exp(sc - nm);
                            for (0..128) |d| {
                                const vv = tref.bfToF64(p.h_u16_c[cp * 128 + d]);
                                acc_v[d] = acc_v[d] * eo + vv * ec;
                                mag_v[d] = mag_v[d] * @abs(eo) + @abs(vv * ec);
                            }
                            mv = nm;
                        }
                        for (0..128) |d| {
                            want[ob + d] = acc_v[d];
                            if (mag) |mb| mb[ob + d] = @abs(acc_v[d]) + mag_v[d] + 1.0;
                        }
                    }
                }
            }
            return;
        }
        // onepass4 / onepass16: exact contiguous split-K (4 or 16 partitions) + OutGate + rot_in.
        const q_n = rows * p.n_heads * 128;
        const gated = try p.a.alloc(f64, q_n);
        defer p.a.free(gated);
        const gmag = try p.a.alloc(f64, q_n);
        defer p.a.free(gmag);
        tref.evalAttnSplit(rows, p.n_heads, p.ring_size, p.base_pos, 8, p.h_u16_a, p.h_u16_b, p.h_u16_c, p.h_u16_d, p.tm[0..rows], acc, order, gated, gmag);
        var h_in: [128]f64 = undefined;
        var h_out: [128]f64 = undefined;
        for (0..rows) |r| for (0..p.n_heads) |h| {
            const qb = (r * p.n_heads + h) * 128;
            var l1: f64 = 0.0;
            for (0..128) |d| {
                h_in[d] = tref.bfRound(gated[qb + d]) * @as(f64, p.h_f16_su[h * 128 + d]);
                l1 += @abs(h_in[d]) + gmag[qb + d] * @abs(@as(f64, p.h_f16_su[h * 128 + d]));
            }
            hadamard128(&h_in, &h_out, acc, order);
            for (0..128) |d| {
                want[qb + d] = h_out[d];
                if (mag) |mb| mb[qb + d] = @abs(h_out[d]) + l1 * inv_sqrt128 + 1.0;
            }
        };
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.eval(null, .sequential, want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.eval(acc, order, out, null);
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{ .name = p.v.name, .accum = .f32, .depth = depthOf, .ops = 20, .mids = if (p.v.kind == .seam) 2 else 0, .out = if (p.v.kind == .split_gqa4) .f32 else .f16, .nan = .propagate, .served = &p.served_buf, .sums = .{ .f16 = 0, .bf16 = 0, .exact = (p.v.kind != .seam), .why = sums_why } },
            .ctx = p,
            .vt = &vt_full,
            .control = if (p.v.ctl == .none) null else .shapes,
        };
    }

    const vt_full = blk: {
        var v = g.hooks(Probe);
        v.check = null;
        break :blk v;
    };
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Probe) = .empty,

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
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
