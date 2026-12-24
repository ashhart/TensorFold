//! Pruned EXL3 MoE prepare & dispatch helpers for the NemoChonk Metal contract suite.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const ref = @import("metal_nemochonk_exl3_ref.zig");

const c = contract.spec;
const g = contract.gates;

pub fn prepareMoe(p: anytype, rows: usize, L: usize, fill: g.Fill, rng: std.Random) !void {
    const E: usize = 4;
    const topk: usize = 2;
    const active_is = [E]u32{ 0, 127, 128, 257 };
    const padded_is = [E]u32{ 128, 128, 128, 384 };
    p.max_pad = 384;
    const tile_b: usize = if (p.v.bits == 3) 96 else 128;
    const pair_b: usize = tile_b * 2;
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
        total_slab += ref.align16(tr_b) * 2 + ref.align16(@as(usize, pad) * 2) * 2 + ref.align16(L * 2);
    }
    const slab = try p.a.alloc(u8, ref.align16(total_slab));
    defer p.a.free(slab);
    @memset(slab, 0);
    p.h_experts = try p.a.alloc(ref.ExpertHost, E);
    @memset(p.h_experts, .{
        .active_i = 0,
        .padded_i = 0,
        .w1_f16 = &.{},
        .w2_f16 = &.{},
        .w1_svh = &.{},
        .w2_suh = &.{},
        .w2_svh = &.{},
    });
    var descs: [E]ref.ExpertDesc = undefined;
    var off: usize = 0;
    for (0..E) |ei| {
        const pad: usize = padded_is[ei];
        const tr_b = (L / 16) * (pad / 16) * tile_b;
        const r1 = try p.a.alignedAlloc(u8, .@"2", tr_b);
        defer p.a.free(r1);
        const r2 = try p.a.alignedAlloc(u8, .@"2", tr_b);
        defer p.a.free(r2);
        rng.bytes(r1);
        rng.bytes(r2);
        const w1_f16 = try ref.unpackTransposedF16(p.a, p.v.bits, r1, pad, L);
        const w2_f16 = try ref.unpackTransposedF16(p.a, p.v.bits, r2, L, pad);
        const rep1 = try ref.pairRepack(p.a, r1, L, pad, tile_b);
        defer p.a.free(rep1);
        const rep2 = try ref.pairRepack(p.a, r2, pad, L, tile_b);
        defer p.a.free(rep2);
        const w1_sv = try p.a.alloc(f16, pad);
        const w2_su = try p.a.alloc(f16, pad);
        const w2_sv = try p.a.alloc(f16, L);
        for (w1_sv) |*v| v.* = @floatCast(0.5 + 0.5 * rng.float(f32));
        for (w2_su) |*v| v.* = @floatCast(if (rng.boolean()) @as(f32, 1.0) else -1.0);
        for (w2_sv) |*v| v.* = @floatCast(0.5 + 0.5 * rng.float(f32));
        p.h_experts[ei] = .{
            .active_i = active_is[ei],
            .padded_i = padded_is[ei],
            .w1_f16 = w1_f16,
            .w2_f16 = w2_f16,
            .w1_svh = w1_sv,
            .w2_suh = w2_su,
            .w2_svh = w2_sv,
        };

        const o1 = off;
        @memcpy(slab[o1..][0..tr_b], rep1);
        off = ref.align16(o1 + tr_b);
        const o2 = off;
        @memcpy(slab[o2..][0..tr_b], rep2);
        off = ref.align16(o2 + tr_b);
        const osv1 = off;
        @memcpy(slab[osv1..][0 .. pad * 2], std.mem.sliceAsBytes(w1_sv));
        off = ref.align16(osv1 + pad * 2);
        const osu2 = off;
        @memcpy(slab[osu2..][0 .. pad * 2], std.mem.sliceAsBytes(w2_su));
        off = ref.align16(osu2 + pad * 2);
        const osv2 = off;
        @memcpy(slab[osv2..][0 .. L * 2], std.mem.sliceAsBytes(w2_sv));
        off = ref.align16(osv2 + L * 2);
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

pub fn runMoe(p: anytype, e: anytype, rows: u32, L: u32) void {
    const E: u32 = 4;
    const topk: u32 = 2;
    const pairs = rows * topk;
    const ma = ref.MoeArgs{
        .rows = rows,
        .latent = L,
        .max_inter = p.max_pad,
        .experts = E,
        .topk = topk,
        .bucketed = if (rows > 1) 1 else 0,
        .clamp_scale = 16.0,
    };
    e.useResource(p.r_slab.buf, 1);
    e.setPipeline(p.p_rot_in);
    e.setBuffer(p.r_in0.buf, p.r_in0.off, 0);
    e.setBuffer(p.r_suh.buf, p.r_suh.off, 1);
    e.setBuffer(p.r_s0.buf, p.r_s0.off, 2);
    e.setValue(ref.RotInArgs{ .rows = rows, .k = L, .x_stride = L }, 3);
    e.dispatchGroups(mtl.Size.of((L / 128 + 3) / 4, rows, 1), mtl.Size.of(128, 1, 1));
    if (rows >= 2) {
        e.setPipeline(p.p_bucket.?);
        e.setBuffer(p.r_tids.buf, p.r_tids.off, 0);
        e.setBuffer(p.r_s5.buf, p.r_s5.off, 1);
        e.setBuffer(p.r_s6.buf, p.r_s6.off, 2);
        e.setBuffer(p.r_s7.buf, p.r_s7.off, 3);
        e.setBuffer(p.r_s8.buf, p.r_s8.off, 4);
        e.setBuffer(p.r_s8.buf, p.r_s8.off + 16, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        e.setPipeline(p.p_gather.?);
        e.setBuffer(p.r_s0.buf, p.r_s0.off, 0);
        e.setBuffer(p.r_s6.buf, p.r_s6.off, 1);
        e.setBuffer(p.r_s1.buf, p.r_s1.off, 2);
        e.setValue(ma, 3);
        e.dispatchGroups(mtl.Size.of((pairs + 3) / 4, 1, 1), mtl.Size.of(128, 1, 1));
    }
    if (rows == 1) {
        e.setPipeline(p.p_w1_act[0].?);
        e.setBuffer(p.r_s0.buf, p.r_s0.off, 0);
        e.setBuffer(p.r_tbl.buf, p.r_tbl.off, 1);
        e.setBuffer(p.r_tids.buf, p.r_tids.off, 2);
        e.setBuffer(p.r_s5.buf, p.r_s5.off, 3);
        e.setBuffer(p.r_s8.buf, p.r_s8.off, 4);
        e.setBuffer(p.r_s2.buf, p.r_s2.off, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of((p.max_pad + 127) / 128, topk, 1), mtl.Size.of(256, 1, 1));
    } else if (rows <= 32) {
        const wi: usize = if (rows <= 8) 1 else if (rows <= 16) 2 else 3;
        e.setPipeline(p.p_w1_act[wi].?);
        e.setBuffer(p.r_s1.buf, p.r_s1.off, 0);
        e.setBuffer(p.r_tbl.buf, p.r_tbl.off, 1);
        e.setBuffer(p.r_tids.buf, p.r_tids.off, 2);
        e.setBuffer(p.r_s5.buf, p.r_s5.off, 3);
        e.setBuffer(p.r_s8.buf, p.r_s8.off, 4);
        e.setBuffer(p.r_s2.buf, p.r_s2.off, 5);
        e.setValue(ma, 6);
        e.dispatchIndirect(p.r_s8.buf, p.r_s8.off + 16 + 32, mtl.Size.of(256, 1, 1));
    } else {
        e.setPipeline(p.p_w1_p128.?);
        e.setBuffer(p.r_s1.buf, p.r_s1.off, 0);
        e.setBuffer(p.r_tbl.buf, p.r_tbl.off, 1);
        e.setBuffer(p.r_s5.buf, p.r_s5.off, 2);
        e.setBuffer(p.r_s8.buf, p.r_s8.off, 3);
        e.setBuffer(p.r_s2.buf, p.r_s2.off, 4);
        e.setValue(ma, 5);
        e.dispatchIndirect(p.r_s8.buf, p.r_s8.off + 16 + 32, mtl.Size.of(256, 1, 1));
    }
    if (rows == 1) {
        e.setPipeline(p.p_w2_dec[0].?);
        e.setBuffer(p.r_s2.buf, p.r_s2.off, 0);
        e.setBuffer(p.r_tbl.buf, p.r_tbl.off, 1);
        e.setBuffer(p.r_tids.buf, p.r_tids.off, 2);
        e.setBuffer(p.r_s5.buf, p.r_s5.off, 3);
        e.setBuffer(p.r_s8.buf, p.r_s8.off, 4);
        e.setBuffer(p.r_s3.buf, p.r_s3.off, 5);
        e.setValue(ma, 6);
        e.dispatchGroups(mtl.Size.of(L / 32, topk, 1), mtl.Size.of(256, 1, 1));
    } else if (rows <= 32) {
        const wi: usize = if (rows <= 8) 1 else if (rows <= 16) 2 else 3;
        e.setPipeline(p.p_w2_dec[wi].?);
        e.setBuffer(p.r_s2.buf, p.r_s2.off, 0);
        e.setBuffer(p.r_tbl.buf, p.r_tbl.off, 1);
        e.setBuffer(p.r_tids.buf, p.r_tids.off, 2);
        e.setBuffer(p.r_s5.buf, p.r_s5.off, 3);
        e.setBuffer(p.r_s8.buf, p.r_s8.off, 4);
        e.setBuffer(p.r_s3.buf, p.r_s3.off, 5);
        e.setValue(ma, 6);
        e.dispatchIndirect(p.r_s8.buf, p.r_s8.off + 16 + 16, mtl.Size.of(256, 1, 1));
    } else {
        e.setPipeline(p.p_w2_p128.?);
        e.setBuffer(p.r_s2.buf, p.r_s2.off, 0);
        e.setBuffer(p.r_tbl.buf, p.r_tbl.off, 1);
        e.setBuffer(p.r_s5.buf, p.r_s5.off, 2);
        e.setBuffer(p.r_s8.buf, p.r_s8.off, 3);
        e.setBuffer(p.r_s3.buf, p.r_s3.off, 4);
        e.setValue(ma, 5);
        e.dispatchIndirect(p.r_s8.buf, p.r_s8.off + 16 + 48, mtl.Size.of(256, 1, 1));
    }
    if (rows <= 32) {
        e.setPipeline(p.p_w2_out.?);
        e.setBuffer(p.r_s3.buf, p.r_s3.off, 0);
        e.setBuffer(p.r_tbl.buf, p.r_tbl.off, 1);
        e.setBuffer(p.r_tids.buf, p.r_tids.off, 2);
        e.setBuffer(p.r_s6.buf, p.r_s6.off, 3);
        e.setBuffer(p.r_s4.buf, p.r_s4.off, 4);
        e.setValue(ma, 5);
        e.dispatchGroups(mtl.Size.of(L / 128, pairs, 1), mtl.Size.of(32, 1, 1));
    }
    const comb_src = if (rows > 32) p.r_s3 else p.r_s4;
    e.setPipeline(p.p_combine.?);
    e.setBuffer(comb_src.buf, comb_src.off, 0);
    e.setBuffer(p.r_tids.buf, p.r_tids.off, 1);
    e.setBuffer(p.r_s7.buf, p.r_s7.off, 2);
    e.setBuffer(p.r_tw.buf, p.r_tw.off, 3);
    e.setBuffer(p.r_norm.buf, p.r_norm.off, 4);
    e.setBuffer(p.r_out.buf, p.r_out.off, 5);
    e.setValue(ma, 6);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
}
