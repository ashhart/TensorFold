//! Pruned MoE fixture preparation helper for NemoChonk FITQ 2.0 Metal contracts.
const std = @import("std");
const contract = @import("contract");
const ref = @import("metal_nemochonk_exl3_ref.zig");
const fq2_ref = @import("metal_nemochonk_fq2_ref.zig");

const c = contract.spec;
const g = contract.gates;

pub fn prepareFq2Moe(p: anytype, rows: usize, L: usize, fill: g.Fill, rng: std.Random) !void {
    const E: usize = 4;
    const topk: usize = 2;
    const active_is = [E]u32{ 0, 127, 128, 257 };
    const padded_is = [E]u32{ 128, 128, 128, 384 };
    p.max_pad = 384;
    const tile_b: usize = 80;
    const pair_b: usize = 160;
    const pairs = rows * topk;

    p.h_bf_x = try p.a.alloc(u16, rows * L);
    p.h_suh = try p.a.alloc(f16, L);
    p.h_norm_w = try p.a.alloc(u16, L);
    p.h_tids = try p.a.alloc(u32, pairs);
    p.h_tw = try p.a.alloc(f32, pairs);
    for (0..rows) |r| {
        p.h_tids[r * topk + 0] = 3;
        p.h_tids[r * topk + 1] = @intCast(r % 3);
        p.h_tw[r * topk + 0] = 0.6;
        p.h_tw[r * topk + 1] = 0.4;
    }
    if (fill == .stress) {
        @memset(p.h_bf_x, c.toBf16(128.0));
        @memset(p.h_suh, @as(f16, 1.0));
        @memset(p.h_norm_w, c.toBf16(1.0));
    } else {
        for (p.h_bf_x) |*x| x.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.2);
        for (p.h_suh) |*s| s.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
        for (p.h_norm_w) |*w| w.* = c.toBf16(0.5 + rng.float(f32));
        if (fill == .nonfinite) {
            p.h_bf_x[0] = 0x7fc0;
            if (rows > 1) p.h_bf_x[L + 1] = 0x7f80;
        }
    }

    var total_slab: usize = 0;
    for (padded_is) |pad| {
        const tr_b = (L / 16) * (@as(usize, pad) / 16) * tile_b;
        total_slab += ref.align16(tr_b) * 2 + ref.align16(@as(usize, pad) * 4) + ref.align16(@as(usize, pad) * 2) + ref.align16(L * 4);
    }
    const slab = try p.a.alloc(u8, ref.align16(total_slab));
    defer p.a.free(slab);
    @memset(slab, 0);
    p.h_experts = try p.a.alloc(fq2_ref.Fq2ExpertHost, E);
    @memset(p.h_experts, .{ .active_i = 0, .padded_i = 0, .w1_f16 = &.{}, .w2_f16 = &.{}, .w1_svh = &.{}, .w2_suh = &.{}, .w2_svh = &.{} });
    var descs: [E]ref.ExpertDesc = undefined;
    var off: usize = 0;
    for (0..E) |ei| {
        const pad: usize = padded_is[ei];
        const tr_b = (L / 16) * (pad / 16) * tile_b;
        const r1 = try p.a.alloc(u8, tr_b);
        defer p.a.free(r1);
        const r2 = try p.a.alloc(u8, tr_b);
        defer p.a.free(r2);
        rng.bytes(r1);
        rng.bytes(r2);
        const w1_f16 = try fq2_ref.unpackFq2TransposedF16(p.a, .fq2p5, r1, pad, L);
        const w2_f16 = try fq2_ref.unpackFq2TransposedF16(p.a, .fq2p5, r2, L, pad);
        const rep1 = try fq2_ref.pairRepackFq2(p.a, r1, L, pad, 20, 20);
        defer p.a.free(rep1);
        const rep2 = try fq2_ref.pairRepackFq2(p.a, r2, pad, L, 20, 20);
        defer p.a.free(rep2);
        const w1_sv = try p.a.alloc(f32, pad);
        const w2_su = try p.a.alloc(f16, pad);
        const w2_sv = try p.a.alloc(f32, L);
        for (w1_sv) |*v| v.* = (if (rng.boolean()) @as(f32, 1.0) else -1.0) * (0.015 + 0.015 * rng.float(f32));
        for (w2_su) |*v| v.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
        for (w2_sv) |*v| v.* = (if (rng.boolean()) @as(f32, 1.0) else -1.0) * (0.015 + 0.015 * rng.float(f32));
        p.h_experts[ei] = .{ .active_i = active_is[ei], .padded_i = padded_is[ei], .w1_f16 = w1_f16, .w2_f16 = w2_f16, .w1_svh = w1_sv, .w2_suh = w2_su, .w2_svh = w2_sv };

        const o1 = off;
        @memcpy(slab[o1..][0..tr_b], rep1);
        off = ref.align16(o1 + tr_b);
        const o2 = off;
        @memcpy(slab[o2..][0..tr_b], rep2);
        off = ref.align16(o2 + tr_b);
        const osv1 = off;
        @memcpy(slab[osv1..][0 .. pad * 4], std.mem.sliceAsBytes(w1_sv));
        off = ref.align16(osv1 + pad * 4);
        const osu2 = off;
        @memcpy(slab[osu2..][0 .. pad * 2], std.mem.sliceAsBytes(w2_su));
        off = ref.align16(osu2 + pad * 2);
        const osv2 = off;
        @memcpy(slab[osv2..][0 .. L * 4], std.mem.sliceAsBytes(w2_sv));
        off = ref.align16(osv2 + L * 4);
        descs[ei] = .{
            .w1_trellis = o1,
            .w2_trellis = o2,
            .w1_svh = osv1,
            .w2_suh = osu2,
            .w2_svh = osv2,
            .active_i = active_is[ei],
            .padded_i = padded_is[ei],
            .w1_n_stride = (L / 16) * pair_b,
            .w2_n_stride = (pad / 16) * pair_b,
        };
    }
    p.r_slab = try p.rig.input(slab);
    const slab_addr = p.r_slab.buf.gpuAddress() + p.r_slab.off;
    for (&descs) |*d| {
        d.w1_trellis += slab_addr;
        d.w2_trellis += slab_addr;
        d.w1_svh += slab_addr;
        d.w2_suh += slab_addr;
        d.w2_svh += slab_addr;
    }
    p.r_tbl = try p.rig.input(std.mem.sliceAsBytes(&descs));
    p.r_in0 = try p.rig.input(std.mem.sliceAsBytes(p.h_bf_x));
    p.r_suh = try p.rig.input(std.mem.sliceAsBytes(p.h_suh));
    p.r_tids = try p.rig.input(std.mem.sliceAsBytes(p.h_tids));
    p.r_tw = try p.rig.input(std.mem.sliceAsBytes(p.h_tw));
    p.r_norm = try p.rig.input(std.mem.sliceAsBytes(p.h_norm_w));
    p.r_s0 = try p.rig.scratch(rows * L * 2);
    p.r_s1 = try p.rig.scratch(pairs * L * 2);
    p.r_s2 = try p.rig.scratch(pairs * p.max_pad * 2);
    p.r_s3 = try p.rig.scratch(pairs * L * 4);
    p.r_s4 = try p.rig.scratch(pairs * L * 2);
    p.r_s5 = try p.rig.scratch((E + pairs / 8 + 64) * 16);
    p.r_s6 = try p.rig.scratch(pairs * 4);
    p.r_s7 = try p.rig.scratch(pairs * 4);
    p.r_s8 = try p.rig.scratch(80);
    p.r_out = try p.rig.output(rows * L * 2);
}
