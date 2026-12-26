//! Shared fixtures, planted-control source mutators, and specs for the Ozaki-II MoE contract suite.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const ex = tf.exl3_projection;

pub const n_exp: u32 = 8;
pub const n_topk: u32 = 2;

const kept_mul1 = "0x83DCD12Du";
const planted_mul1 = "0x83DCD12Eu";
const kept_hlut = "return int2(float2(half2(hl[sa], hl[sb])) * 131072.0f);";
const planted_hlut = "return int2(float2(half2(hl[sa], hl[sb])) * 131072.0f) ^ int2(16, 0);";
const kept_b2_guard = "const bool lossy_coord = (trunc(s) != s) || (raw_min_exact > 30);";
const planted_b2_guard = "const bool lossy_coord = false;";
const kept_b2_fixup = "if (ex[row] != 0x7fffffff) continue;";
const planted_b2_fixup = "continue;";
const kept_b2_radix = "long(238)";
const planted_b2_radix = "long(239)";
const kept_b2_act = "(1.0f / 448.0f)";
const planted_b2_act = "(1.0f / 256.0f)";
const kept_b2_comb = "part[j][2u * i] + part[j][2u * i + 1u]";
const planted_b2_comb = "part[j][2u * i]";
const kept_sm_guard = "const bool lc = trunc(sc) != sc;";
const planted_sm_guard = "const bool lc = false;";
const kept_sm_dn_fix = "if (dn_ex[slot] == kTfOzMsNoEx) {";
const planted_sm_dn_fix = "if (false) {";
const kept_sm_hc = "y[k * dim] = bfloat(post[k] * b + mm);";
const planted_sm_hc = "y[k * dim] = bfloat(mm);";

pub const Kind = enum { b2_proj, b2_full, sm_full, sm_combpost };
pub const Control = enum {
    none,
    mul1_lut,
    b2_radix,
    b2_lossy_guard,
    b2_fixup_skip,
    b2_act_scale,
    b2_combine_tree,
    sm_hlut,
    sm_lossy_guard,
    sm_dn_fixup_skip,
    sm_combpost_hc,
};
pub const Variant = struct {
    kind: Kind,
    halves: u16 = 6,
    rows: u32 = 64,
    high_bx: bool = false,
    lossy_gu: bool = false,
    lossy_dn: bool = false,
    ctl: Control = .none,
};

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const b2_served = [_]c.Shape{sh(64, 256, 256)};
const sm_r1_served = [_]c.Shape{sh(1, 256, 256)};
const sm_multi_served = [_]c.Shape{sh(8, 256, 256)};

pub fn spec(v: Variant, name: []const u8) c.Spec {
    const is_b2 = v.kind == .b2_proj or v.kind == .b2_full;
    const is_proj = v.kind == .b2_proj;
    return .{
        .name = name,
        .accum = .f32,
        .depth = struct {
            fn d(s: c.Shape) usize {
                return s.k + 32;
            }
        }.d,
        .ops = 4,
        .out = if (v.kind == .b2_full or v.kind == .sm_full) .f32 else .bf16,
        .replaces = if (is_proj) "exact-rounded rn(sum_R x_k w_k) routed EXL3 projection" else "exact-rounded universal MoE chain",
        .nan = .{ .stated = "exact ascending-k FP32 dot product over fp16 rotated x and mul1 fp16 weights" },
        .tiles = if (is_b2)
            .{ .{ .size = 64, .min = 1 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } }
        else if (v.rows == 1)
            .{ .{ .size = 1, .min = 1 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } }
        else
            .{ .{ .size = 8, .min = 1 }, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
        .served = if (is_b2) &b2_served else if (v.rows == 1) &sm_r1_served else &sm_multi_served,
        .sums = if (is_proj)
            .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "bf16 output rounds bf16-accumulated sums while fp16 sums separate cleanly" }
        else
            .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "end-to-end nonlinear SwiGLU + act_quant MoE chain; accumulator precision verified by b2_proj Gate 4" },
    };
}

fn replaceOne(a: std.mem.Allocator, src: []const u8, kept: []const u8, planted: []const u8) ![]u8 {
    if (std.mem.count(u8, src, kept) != 1) return error.ControlNotPlanted;
    return try std.mem.replaceOwned(u8, a, src, kept, planted);
}

fn replaceAny(a: std.mem.Allocator, src: []const u8, kept: []const u8, planted: []const u8) ![]u8 {
    if (std.mem.count(u8, src, kept) == 0) return error.ControlNotPlanted;
    return try std.mem.replaceOwned(u8, a, src, kept, planted);
}

pub fn buildMoeSources(a: std.mem.Allocator, v: Variant) !struct { b2: ?[]u8, sm: ?[]u8 } {
    var int8: []const u8 = sources.ozaki_int8;
    var ozm: []const u8 = sources.ozaki_moe;
    var ozb: []const u8 = sources.ozaki_moe_b2;
    var ozs: []const u8 = sources.ozaki_moe_small;
    var m_i: ?[]u8 = null;
    var m_m: ?[]u8 = null;
    var m_b: ?[]u8 = null;
    var m_s: ?[]u8 = null;
    defer {
        if (m_i) |q| a.free(q);
        if (m_m) |q| a.free(q);
        if (m_b) |q| a.free(q);
        if (m_s) |q| a.free(q);
    }
    switch (v.ctl) {
        .none => return .{ .b2 = null, .sm = null },
        .mul1_lut => {
            m_i = try replaceAny(a, int8, kept_mul1, planted_mul1);
            int8 = m_i.?;
        },
        .b2_radix => {
            m_b = try replaceOne(a, ozb, kept_b2_radix, planted_b2_radix);
            ozb = m_b.?;
        },
        .b2_lossy_guard => {
            m_m = try replaceOne(a, ozm, kept_b2_guard, planted_b2_guard);
            ozm = m_m.?;
        },
        .b2_fixup_skip => {
            m_m = try replaceOne(a, ozm, kept_b2_fixup, planted_b2_fixup);
            ozm = m_m.?;
        },
        .b2_act_scale => {
            m_m = try replaceOne(a, ozm, kept_b2_act, planted_b2_act);
            ozm = m_m.?;
        },
        .b2_combine_tree => {
            m_m = try replaceOne(a, ozm, kept_b2_comb, planted_b2_comb);
            ozm = m_m.?;
        },
        .sm_hlut => {
            m_i = try replaceOne(a, int8, kept_hlut, planted_hlut);
            int8 = m_i.?;
        },
        .sm_lossy_guard => {
            m_s = try replaceAny(a, ozs, kept_sm_guard, planted_sm_guard);
            ozs = m_s.?;
        },
        .sm_dn_fixup_skip => {
            m_s = try replaceOne(a, ozs, kept_sm_dn_fix, planted_sm_dn_fix);
            ozs = m_s.?;
        },
        .sm_combpost_hc => {
            m_s = try replaceOne(a, ozs, kept_sm_hc, planted_sm_hc);
            ozs = m_s.?;
        },
    }
    const b2 = try std.mem.concat(a, u8, &.{ sources.core_exl3_rows, sources.core_exl3_tensorops_dense, int8, ozm, ozb });
    errdefer a.free(b2);
    const sm = try std.mem.concat(a, u8, &.{ int8, ozs });
    return .{ .b2 = b2, .sm = sm };
}

pub fn fillLossyRow(row_u16: []u16) void {
    @memset(row_u16, 0);
    var blk: usize = 0;
    while (blk + 128 <= row_u16.len) : (blk += 128) {
        row_u16[blk + 0] = c.toBf16(0.00048828125);
        row_u16[blk + 2] = c.toBf16(32768.0);
        row_u16[blk + 3] = c.toBf16(-32768.0);
        row_u16[blk + 4] = c.toBf16(-0.00048828125);
    }
}

pub const ExpPack = struct {
    desc_ref: rig_.Ref = undefined,
    res_bufs: [n_exp * 3]mtl.Buffer = undefined,
    has_res: bool = false,
    words: [n_exp][]i16 = @splat(&.{}),
    suh: [n_exp][]u16 = @splat(&.{}),
    svh: [n_exp][]u16 = @splat(&.{}),
    wq: [n_exp][]f16 = @splat(&.{}),

    pub fn use(ep: *const ExpPack, e: mtl.ComputeEncoder) void {
        if (!ep.has_res) return;
        for (ep.res_bufs) |b| e.useResource(b, mtl.ResourceUsage.read);
    }

    pub fn free(ep: *ExpPack, a: std.mem.Allocator) void {
        for (0..n_exp) |e| {
            if (ep.words[e].len > 0) a.free(ep.words[e]);
            if (ep.suh[e].len > 0) a.free(ep.suh[e]);
            if (ep.svh[e].len > 0) a.free(ep.svh[e]);
            if (ep.wq[e].len > 0) a.free(ep.wq[e]);
            ep.words[e] = &.{};
            ep.suh[e] = &.{};
            ep.svh[e] = &.{};
            ep.wq[e] = &.{};
        }
    }

    pub fn build(ep: *ExpPack, a: std.mem.Allocator, rig: *rig_.Rig, rng: std.Random, k: usize, n: usize, halves: u16, zero_w: bool, wide_sv: bool) !void {
        ep.free(a);
        ep.has_res = false;
        const tile_words = (ex.format.Width{ .halves = halves }).tileWords();
        const tw: usize = (k / 16) * (n / 16) * tile_words;
        var dlist: [n_exp]ex.ExpertDescriptor = undefined;
        for (0..n_exp) |e| {
            ep.words[e] = try a.alloc(i16, tw);
            if (zero_w) @memset(ep.words[e], 0) else for (ep.words[e]) |*w| w.* = @bitCast(rng.int(u16));
            ep.suh[e] = try a.alloc(u16, k);
            ep.svh[e] = try a.alloc(u16, n);
            for (ep.suh[e]) |*sv| sv.* = if (zero_w) 0x3C00 else if (rng.boolean()) 0x3C00 else 0xBC00;
            for (ep.svh[e], 0..) |*sv, idx| sv.* = if (wide_sv) (if (idx < 128) @as(u16, 0x4800) else @as(u16, 0x0001)) else if (zero_w) 0x3C00 else if (rng.boolean()) 0x3C00 else 0xBC00;
            const tr_r = try rig.input(std.mem.sliceAsBytes(ep.words[e]));
            const su_r = try rig.input(std.mem.sliceAsBytes(ep.suh[e]));
            const sv_r = try rig.input(std.mem.sliceAsBytes(ep.svh[e]));
            ep.res_bufs[e * 3 + 0] = tr_r.buf;
            ep.res_bufs[e * 3 + 1] = su_r.buf;
            ep.res_bufs[e * 3 + 2] = sv_r.buf;
            dlist[e] = .{
                .trellis = tr_r.buf.gpuAddress() + tr_r.off,
                .suh = su_r.buf.gpuAddress() + su_r.off,
                .svh = sv_r.buf.gpuAddress() + sv_r.off,
                .bias = sv_r.buf.gpuAddress() + sv_r.off,
                .tile_k_stride = @as(u64, n / 16) * tile_words * 2,
                .tile_n_stride = @as(u64, tile_words) * 2,
                .halves = halves,
                .codebook = 2,
                .suh_signs = 0,
                .svh_signs = 0,
                .has_bias = 0,
                .reserved = 0,
            };
            ep.wq[e] = try a.alloc(f16, k * n);
            ex.format.unpack(.{ .halves = halves }, .mul1, ep.words[e], k / 16, n / 16, ep.wq[e]);
        }
        ep.desc_ref = try rig.input(std.mem.sliceAsBytes(&dlist));
        ep.has_res = true;
    }
};

const silu_src =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_test_silu_lut(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    \\  if (i < 65536u) { const float x = float(as_type<bfloat>(ushort(i))); out[i] = x / (1.0f + precise::exp(-x)); }
    \\}
;

/// Build the 65536-entry device precise::exp SiLU table once for 0-ULP host/GPU parity.
pub fn buildGpuSiluLut(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue) ![]f32 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const lib = try mtl.Library.fromSource(device, silu_src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    const pipe = try mtl.Pipeline.init(device, lib, "tf_test_silu_lut", false);
    defer pipe.deinit();
    const buf = try device.buffer(65536 * 4, mtl.ResourceOptions.shared);
    defer buf.deinit();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    e.setPipeline(pipe);
    e.setBuffer(buf, 0, 0);
    e.dispatchGroups(.{ .width = 256 }, .{ .width = 256 });
    e.end();
    cb.commit();
    cb.wait();
    const out = try a.alloc(f32, 65536);
    @memcpy(std.mem.sliceAsBytes(out), buf.contents()[0 .. 65536 * 4]);
    return out;
}
