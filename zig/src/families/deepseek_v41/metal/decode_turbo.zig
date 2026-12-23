//! DeepSeek V4.1 M5+ lossless decode turbo: hcPart, LBF11 head, KS4 gatePlan, prenorm, combpost, BF16 mv.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const fused = @import("fused.zig");
const glue = @import("glue.zig");
const fold = @import("fold.zig");

const HcArgs = extern struct { dim: u32, rows: u32, iters: u32, eps: f32, hc_eps: f32, alpha: f32 };
const LbfArgs = extern struct { K: u32, N: u32, rows: u32, base_pair: u32 };
const GateArgs = extern struct { rows: u32, k: u32, experts: u32, topk: u32, rows_group: u32, scale: f32, eps: f32 };
const NormArgs = extern struct { dim: u32, rows: u32, eps: f32 };
const PostArgs = extern struct { dim: u32, rows: u32, topk: u32 };
const MvArgs = extern struct { k: u32, n: u32, rows: u32 };

pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub fn eligible(m: fused.Mix) bool {
    return m.h.dim > 0 and m.h.dim % 8 == 0 and m.x.off % 16 == 0 and m.w[0].off % 16 == 0;
}

pub const Pipelines = struct {
    hc_part: mtl.Pipeline,
    lbf_head: [4]mtl.Pipeline,
    lbf_head_56: [3]mtl.Pipeline,
    gate_plan: [4]mtl.Pipeline,
    gate_plan_6: mtl.Pipeline,
    prenorm: mtl.Pipeline,
    combpost: mtl.Pipeline,
    mv_f32: [4]mtl.Pipeline,
    mv_bf16: [4]mtl.Pipeline,
    mv_ks4_f32: [4]mtl.Pipeline,
    mv_ks4_bf16: [4]mtl.Pipeline,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        const lib = try mtl.Library.fromSource(device, sources.dsv41.decode_turbo, mtl.CompileOptions.mlx());
        defer lib.deinit();
        var p: Pipelines = undefined;
        var built: [40]mtl.Pipeline = undefined;
        var nb: usize = 0;
        errdefer for (built[0..nb]) |x| x.deinit();
        const mk = struct {
            fn f(d: mtl.Device, l: mtl.Library, name: []const u8, b: *[40]mtl.Pipeline, n: *usize) !mtl.Pipeline {
                const pipe = try mtl.Pipeline.init(d, l, name, false);
                b[n.*] = pipe;
                n.* += 1;
                return pipe;
            }
        }.f;
        p.hc_part = try mk(device, lib, "tf_dsv41_hcmix_part_turbo", &built, &nb);
        const lbf_n = [4][]const u8{
            "tf_dsv41_lbf11_head_r1", "tf_dsv41_lbf11_head_r2",
            "tf_dsv41_lbf11_head_r4", "tf_dsv41_lbf11_head_r8",
        };
        for (lbf_n, 0..) |name, i| p.lbf_head[i] = try mk(device, lib, name, &built, &nb);
        p.lbf_head_56 = .{
            try mk(device, lib, "tf_dsv41_lbf11_head_r5", &built, &nb),
            try mk(device, lib, "tf_dsv41_lbf11_head_r6", &built, &nb),
            try mk(device, lib, "tf_dsv41_lbf11_head_r7", &built, &nb),
        };
        const gp_n = [4][]const u8{
            "tf_dsv41_gate_plan_turbo_r1", "tf_dsv41_gate_plan_turbo_r2",
            "tf_dsv41_gate_plan_turbo_r4", "tf_dsv41_gate_plan_turbo_r8",
        };
        for (gp_n, 0..) |name, i| p.gate_plan[i] = try mk(device, lib, name, &built, &nb);
        p.gate_plan_6 = try mk(device, lib, "tf_dsv41_gate_plan_turbo_r6", &built, &nb);
        p.prenorm = try mk(device, lib, "tf_dsv41_prenorm_turbo", &built, &nb);
        p.combpost = try mk(device, lib, "tf_dsv41_combpost_turbo", &built, &nb);
        const f32_n = [4][]const u8{
            "tf_dsv41_bf16_mv_f32_r1", "tf_dsv41_bf16_mv_f32_r2",
            "tf_dsv41_bf16_mv_f32_r4", "tf_dsv41_bf16_mv_f32_r8",
        };
        const bf_n = [4][]const u8{
            "tf_dsv41_bf16_mv_bf16_r1", "tf_dsv41_bf16_mv_bf16_r2",
            "tf_dsv41_bf16_mv_bf16_r4", "tf_dsv41_bf16_mv_bf16_r8",
        };
        const ks4_f32_n = [4][]const u8{
            "tf_dsv41_bf16_mv_ks4_f32_r1", "tf_dsv41_bf16_mv_ks4_f32_r2",
            "tf_dsv41_bf16_mv_ks4_f32_r4", "tf_dsv41_bf16_mv_ks4_f32_r8",
        };
        const ks4_bf_n = [4][]const u8{
            "tf_dsv41_bf16_mv_ks4_bf16_r1", "tf_dsv41_bf16_mv_ks4_bf16_r2",
            "tf_dsv41_bf16_mv_ks4_bf16_r4", "tf_dsv41_bf16_mv_ks4_bf16_r8",
        };
        for (0..4) |i| {
            p.mv_f32[i] = try mk(device, lib, f32_n[i], &built, &nb);
            p.mv_bf16[i] = try mk(device, lib, bf_n[i], &built, &nb);
            p.mv_ks4_f32[i] = try mk(device, lib, ks4_f32_n[i], &built, &nb);
            p.mv_ks4_bf16[i] = try mk(device, lib, ks4_bf_n[i], &built, &nb);
        }
        return p;
    }

    pub fn deinit(p: *Pipelines) void {
        p.hc_part.deinit();
        for (p.lbf_head) |x| x.deinit();
        for (p.lbf_head_56) |x| x.deinit();
        for (p.gate_plan) |x| x.deinit();
        p.gate_plan_6.deinit();
        p.prenorm.deinit();
        p.combpost.deinit();
        for (p.mv_f32) |x| x.deinit();
        for (p.mv_bf16) |x| x.deinit();
        for (p.mv_ks4_f32) |x| x.deinit();
        for (p.mv_ks4_bf16) |x| x.deinit();
    }
};

pub fn hcPart(p: *const Pipelines, e: mtl.ComputeEncoder, m: fused.Mix, rows: u32) void {
    if (rows == 0) return;
    std.debug.assert(eligible(m));
    e.setPipeline(p.hc_part);
    e.setBuffer(m.x.buf, m.x.off, 0);
    e.setBuffer(m.w[0].buf, m.w[0].off, 1);
    e.setBuffer(m.part.buf, m.part.off, 2);
    e.setValue(HcArgs{ .dim = m.h.dim, .rows = rows, .iters = m.h.iters, .eps = m.h.eps, .hc_eps = m.h.hc_eps, .alpha = m.h.alpha }, 3);
    e.dispatchGroups(mtl.Size.of(7, 8, rows), mtl.Size.of(128, 1, 1));
}

/// LM head on LBF11 weights: 8-SG launches of at most 8 rows, one tree a row at any row count (#11182).
pub fn lbf11Head(p: *const Pipelines, e: mtl.ComputeEncoder, x: glue.Ref, hl: mtl.lbf11.PackedWeight, logits: glue.Ref, rows: u32) void {
    var r0: u32 = 0;
    while (r0 < rows) : (r0 += head_rows) {
        const n = @min(head_rows, rows - r0);
        const xr: glue.Ref = .{ .buf = x.buf, .off = x.off + @as(usize, r0) * hl.k * 2 };
        const lr: glue.Ref = .{ .buf = logits.buf, .off = logits.off + @as(usize, r0) * hl.n * 4 };
        e.setBuffer(xr.buf, xr.off, 0);
        e.setBuffer(hl.data, 0, 1);
        e.setBuffer(hl.esc, 0, 2);
        e.setBuffer(hl.row_esc, 0, 3);
        e.setBuffer(lr.buf, lr.off, 4);
        e.setValue(LbfArgs{ .K = hl.k, .N = hl.n, .rows = n, .base_pair = hl.base_pair }, 5);
        e.setPipeline(headPipe(p, n));
        e.dispatchGroups(mtl.Size.of((@as(usize, hl.n) + 7) / 8, 1, 1), mtl.Size.of(256, 1, 1));
    }
}

/// Rows one LM head launch takes: the 8-SG kernel's widest template (each row read and reduced the same way).
pub const head_rows: u32 = 8;

fn headPipe(p: *const Pipelines, rows: u32) mtl.Pipeline {
    const i = headSlot(rows);
    return if (i < 4) p.lbf_head[i] else p.lbf_head_56[i - 4];
}

/// The 8-SG head template for `rows` (1..8): r1, r2, r4, r8 at 0..3, r5, r6, r7 at 4..6.
pub fn headSlot(rows: u32) usize {
    return switch (rows) {
        1 => 0,
        2 => 1,
        3, 4 => 2,
        5 => 4,
        6 => 5,
        7 => 6,
        else => 3,
    };
}

pub fn gatePlan(p: *const Pipelines, e: mtl.ComputeEncoder, r: glue.Route, plan: [4]glue.Ref, x: glue.Ref, gate: glue.Ref, sync: glue.Ref, rows: u32, k: u32, experts: u32, topk: u32, scale: f32) void {
    e.setBuffer(r.logits.buf, r.logits.off, 0);
    e.setBuffer(r.bias.buf, r.bias.off, 1);
    e.setBuffer(r.bias_vl.buf, r.bias_vl.off, 2);
    e.setBuffer(r.image.buf, r.image.off, 3);
    e.setBuffer(r.picks.buf, r.picks.off, 4);
    e.setBuffer(r.weights.buf, r.weights.off, 5);
    e.setBuffer(plan[0].buf, plan[0].off, 6);
    e.setBuffer(plan[1].buf, plan[1].off, 7);
    e.setBuffer(plan[2].buf, plan[2].off, 8);
    e.setBuffer(plan[3].buf, plan[3].off, 9);
    e.setBuffer(x.buf, x.off, 10);
    e.setBuffer(gate.buf, gate.off, 11);
    e.setBuffer(sync.buf, sync.off, 12);
    if (rows == 1) {
        e.setPipeline(p.gate_plan[0]);
        e.setValue(GateArgs{ .rows = 1, .k = k, .experts = experts, .topk = topk, .rows_group = 1, .scale = scale, .eps = 1e-20 }, 13);
        e.dispatchGroups(mtl.Size.of(@as(usize, experts), 1, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    const slices: u32 = (rows + 7) / 8;
    const per: u32 = (rows + slices - 1) / slices;
    e.setValue(GateArgs{ .rows = rows, .k = k, .experts = experts, .topk = topk, .rows_group = per, .scale = scale, .eps = 1e-20 }, 13);
    const pipe = if (per <= 2) p.gate_plan[1] else if (per <= 4) p.gate_plan[2] else if (per <= 6) p.gate_plan_6 else p.gate_plan[3];
    e.setPipeline(pipe);
    e.dispatchGroups(mtl.Size.of(@as(usize, experts) * slices, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn prenorm(p: *const Pipelines, e: mtl.ComputeEncoder, x: fold.Ref, pre: fold.Ref, w: fold.Ref, h: fold.Ref, hn: fold.Ref, hq: fold.Ref, rows: u32, dim: u32, eps: f32) void {
    e.setPipeline(p.prenorm);
    for ([_]fold.Ref{ x, pre, w, h, hn, hq }, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
    e.setValue(NormArgs{ .dim = dim, .rows = rows, .eps = eps }, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

pub fn combpost(p: *const Pipelines, e: mtl.ComputeEncoder, r: fold.Routed, sh: fold.Ref, b: fold.Ref, res: fold.Ref, post: fold.Ref, comb: fold.Ref, y: fold.Ref, rows: u32, dim: u32) void {
    e.setPipeline(p.combpost);
    for ([_]fold.Ref{ r.out, r.where, r.weights, sh, b, res, post, comb, y, r.sum }, 0..) |rf, i| e.setBuffer(rf.buf, rf.off, i);
    e.setValue(PostArgs{ .dim = dim, .rows = rows, .topk = r.topk }, 10);
    e.dispatchThreads(mtl.Size.of(dim / 4, rows, 1), mtl.Size.of(64, 1, 1));
}

pub fn bf16Mv(p: *const Pipelines, e: mtl.ComputeEncoder, x: glue.Ref, w: glue.Ref, y: glue.Ref, rows: u32, k: u32, n: u32, f32_out: bool) void {
    const slot: usize = if (rows == 1) 0 else if (rows <= 2) 1 else if (rows <= 4) 2 else 3;
    const rb: u32 = ([4]u32{ 1, 2, 4, 8 })[slot];
    e.setBuffer(x.buf, x.off, 0);
    e.setBuffer(w.buf, w.off, 1);
    e.setBuffer(y.buf, y.off, 2);
    e.setValue(MvArgs{ .k = k, .n = n, .rows = rows }, 3);
    if (n <= 1024 and k >= 512) {
        e.setPipeline(if (f32_out) p.mv_ks4_f32[slot] else p.mv_ks4_bf16[slot]);
        e.dispatchGroups(mtl.Size.of(@as(usize, n), (@as(usize, rows) + rb - 1) / rb, 1), mtl.Size.of(128, 1, 1));
        return;
    }
    e.setPipeline(if (f32_out) p.mv_f32[slot] else p.mv_bf16[slot]);
    e.dispatchGroups(mtl.Size.of((@as(usize, n) + 3) / 4, (@as(usize, rows) + rb - 1) / rb, 1), mtl.Size.of(128, 1, 1));
}

test "decode_turbo eligible enforces 8-element width and 16-byte buffer alignment" {
    const z: fused.Ref = .{ .buf = undefined, .off = 0 };
    const mis: fused.Ref = .{ .buf = undefined, .off = 8 };
    const base: fused.Mix = .{ .x = z, .w = .{ z, z, z }, .out = .{ z, z, z }, .part = z, .h = .{ .dim = 20480, .iters = 20, .eps = 1e-6, .hc_eps = 1e-4, .alpha = 2.0 } };
    try std.testing.expect(eligible(base));
    var bad_dim = base;
    bad_dim.h.dim = 20484;
    try std.testing.expect(!eligible(bad_dim));
    var bad_x = base;
    bad_x.x = mis;
    try std.testing.expect(!eligible(bad_x));
    var bad_w = base;
    bad_w.w[0] = mis;
    try std.testing.expect(!eligible(bad_w));
}

test "decode_turbo LM head and gate keep one reduction tree a row across 1..16 rows" {
    try std.testing.expectEqual(@as(usize, 0), headSlot(1));
    try std.testing.expectEqual(@as(usize, 2), headSlot(3));
    try std.testing.expectEqual(@as(usize, 6), headSlot(7));
    try std.testing.expectEqual(@as(usize, 3), headSlot(8));
    const src = sources.dsv41.decode_turbo;
    // the r1 and grouped gate kernels both split K over 4 SGs and add their partials as (0 + 1) + (2 + 3)
    try std.testing.expect(std.mem.count(u8, src, "(red[lane][0] + red[lane][1]) + (red[lane][2] + red[lane][3])") >= 1);
    try std.testing.expect(std.mem.indexOf(u8, src, "(red[0] + red[1]) + (red[2] + red[3])") != null);
}

test "decode turbo tiles a vector store writes are 16-byte aligned" {
    const s = sources.dsv41;
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, s.decode_fused, "\n  threadgroup bfloat wt["));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, s.fp8_dec_turbo, "\n  threadgroup bfloat wt["));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, s.fp8_dec_turbo, "alignas(16) threadgroup bfloat wt["));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, s.decode_fused, "alignas(16) threadgroup bfloat wt["));
    try std.testing.expect(std.mem.indexOf(u8, s.decode_turbo, "tf_dsv41_lbf11_head_sk") == null);
    try std.testing.expect(std.mem.indexOf(u8, s.decode_turbo, "tf_dsv41_lbf11_head_nax") == null);
    try std.testing.expect(std.mem.indexOf(u8, s.decode_turbo, "tf_dsv41_gate_plan_8sg") == null);
    try std.testing.expect(std.mem.indexOf(u8, s.decode_turbo, "dt_gate_route_plan<8>") == null);
}
