//! High-grid decode gated MLP AR+gates+blend_ss+router+rot_gu (<=2.1 KB TG, 0-ULP).
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
const state = @import("state.zig");
const loop = @import("loop.zig");
const decode_aux_w9 = @import("decode_aux_w9.zig");

pub const max_rows: u32 = 64;
pub const experts: u32 = 128;
pub const rank: u32 = 64;
pub const Ref = state.Ref;
pub const RotInputs = decode_aux_w9.RotInputs;

const ArGateArgs = extern struct { sources: u32, rows: u32, m_stride: u32, scratch_stride: u32 };
const LoopArgs = extern struct { rows: u32, m_stride: u32, scratch_stride: u32, pad: u32 = 0 };
const GnrArgs = extern struct { rows: u32, has_rot: u32, signs: u32, pad: u32 = 0 };

comptime {
    if (@sizeOf(ArGateArgs) != 16 or @sizeOf(LoopArgs) != 16 or @sizeOf(GnrArgs) != 16)
        @compileError("DecodeGnrW10 ABI drift");
}

pub const Pipelines = struct {
    lib: mtl.Library,
    mlp_ar_gates_par: mtl.Pipeline,
    gated_zeta: mtl.Pipeline,
    blend_ss: mtl.Pipeline,
    router_scores_inv: mtl.Pipeline,
    norm_rot_gu: mtl.Pipeline,
    router_pick: mtl.Pipeline,
    ss_lane: mtl.Buffer,

    pub fn load(device: mtl.Device) !Pipelines {
        const lib = try mtl.Library.fromSource(device, src.decode_gnr_w10, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        errdefer lib.deinit();
        const mlp_ar_gates_par = try initP(device, lib, "tf_ink2_w10_mlp_ar_gates_par", 1024);
        errdefer mlp_ar_gates_par.deinit();
        const gated_zeta = try initP(device, lib, "tf_ink2_w10_gated_zeta", 32);
        errdefer gated_zeta.deinit();
        const blend_ss = try initP(device, lib, "tf_ink2_w10_blend_ss", 288);
        errdefer blend_ss.deinit();
        const router_scores_inv = try initP(device, lib, "tf_ink2_w10_router_scores_inv", 32);
        errdefer router_scores_inv.deinit();
        const norm_rot_gu = try initP(device, lib, "tf_ink2_w10_norm_rot_gu", 32);
        errdefer norm_rot_gu.deinit();
        const router_pick = try initP(device, lib, "tf_ink2_w10_router_pick", 32);
        errdefer router_pick.deinit();
        const ss_lane = try device.buffer(@as(usize, max_rows) * 256 * 4, mtl.ResourceOptions.private);
        errdefer ss_lane.deinit();
        return .{
            .lib = lib,
            .mlp_ar_gates_par = mlp_ar_gates_par,
            .gated_zeta = gated_zeta,
            .blend_ss = blend_ss,
            .router_scores_inv = router_scores_inv,
            .norm_rot_gu = norm_rot_gu,
            .router_pick = router_pick,
            .ss_lane = ss_lane,
        };
    }

    pub fn loadIf(device: mtl.Device, on: bool) !?Pipelines {
        if (!on) return null;
        return try load(device);
    }

    pub fn deinit(p: *Pipelines) void {
        p.ss_lane.deinit();
        p.router_pick.deinit();
        p.norm_rot_gu.deinit();
        p.router_scores_inv.deinit();
        p.blend_ss.deinit();
        p.gated_zeta.deinit();
        p.mlp_ar_gates_par.deinit();
        p.lib.deinit();
        p.* = undefined;
    }

    fn initP(device: mtl.Device, lib: mtl.Library, name: [:0]const u8, min_t: usize) !mtl.Pipeline {
        const pipe = try mtl.Pipeline.init(device, lib, name, false);
        errdefer pipe.deinit();
        if (pipe.maxThreads() < min_t) return error.UnsupportedPipelineShape;
        return pipe;
    }

    /// 1-launch fused MLP AR(F32) + h & m RMSNorm into loop.normalized (replaces ar_src + ar_mix + gates_w8).
    pub fn encodeGatedMlpArGates(
        p: *const Pipelines,
        lp: *const loop.Pipelines,
        e: mtl.ComputeEncoder,
        blocks: Ref,
        partial: Ref,
        query: Ref,
        m_in: Ref,
        mlp_ar: Ref,
        sources: u32,
        rows: u32,
        m_stride: u32,
    ) void {
        std.debug.assert(sources > 0 and sources <= 5 and rows > 0 and rows <= max_rows);
        const nl = loop.normalizedRef(lp);
        const norm_ref = Ref{ .buf = nl.buf, .off = nl.off };
        e.setPipeline(p.mlp_ar_gates_par);
        inline for (.{ blocks, partial, query, m_in, mlp_ar, norm_ref }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(ArGateArgs{ .sources = sources, .rows = rows, .m_stride = m_stride, .scratch_stride = loop.scratchStride(lp) }, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    /// High-grid zeta -> blend_ss -> (router_scores_inv || norm_rot_gu) -> router_pick after normalized is populated.
    pub fn encodeGatedLoopNormRouter(
        p: *const Pipelines,
        lp: *const loop.Pipelines,
        e: mtl.ComputeEncoder,
        mlp_ar: Ref,
        m_in: Ref,
        down: Ref,
        forget: Ref,
        gain: Ref,
        mlp_gated: Ref,
        norm_w: Ref,
        r_weight: Ref,
        r_bias: Ref,
        mlp_normed: Ref,
        scores: Ref,
        ids: Ref,
        r_weights: Ref,
        rot: ?RotInputs,
        rows: u32,
        m_stride: u32,
    ) void {
        std.debug.assert(rows > 0 and rows <= max_rows);
        const nl = loop.normalizedRef(lp);
        const zl = loop.zetaRef(lp);
        const norm_ref = Ref{ .buf = nl.buf, .off = nl.off };
        const zeta_ref = Ref{ .buf = zl.buf, .off = zl.off };
        const ss_ref = Ref{ .buf = p.ss_lane, .off = 0 };
        const row_tiles4: u32 = (rows + 3) / 4;
        const largs = LoopArgs{ .rows = rows, .m_stride = m_stride, .scratch_stride = loop.scratchStride(lp) };

        e.setPipeline(p.gated_zeta);
        inline for (.{ norm_ref, down, zeta_ref }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(largs, 3);
        e.dispatchGroups(mtl.Size.of(rank, row_tiles4, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        p.encodeBlendNormRouter(e, mlp_ar, m_in, zeta_ref, forget, gain, mlp_gated, norm_w, r_weight, r_bias, mlp_normed, scores, ids, r_weights, rot, rows, m_stride, ss_ref);
    }

    /// High-grid blend_ss -> (router_scores_inv || norm_rot_gu) -> router_pick (2.1 KB TG, 0-ULP).
    pub fn encodeBlendNormRouter(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        mlp_ar: Ref,
        m_in: Ref,
        zeta_ref: Ref,
        forget: Ref,
        gain: Ref,
        mlp_gated: Ref,
        norm_w: Ref,
        r_weight: Ref,
        r_bias: Ref,
        mlp_normed: Ref,
        scores: Ref,
        ids: Ref,
        r_weights: Ref,
        rot: ?RotInputs,
        rows: u32,
        m_stride: u32,
        ss_override: ?Ref,
    ) void {
        const ss_ref = ss_override orelse Ref{ .buf = p.ss_lane, .off = 0 };
        const row_tiles8: u32 = (rows + 7) / 8;
        const row_tiles4: u32 = (rows + 3) / 4;
        const largs = LoopArgs{ .rows = rows, .m_stride = m_stride, .scratch_stride = 0 };
        const gargs = GnrArgs{
            .rows = rows,
            .has_rot = @intFromBool(rot != null),
            .signs = if (rot) |rt| @intFromBool(rt.signs) else 0,
        };
        e.setPipeline(p.blend_ss);
        inline for (.{ mlp_ar, m_in, zeta_ref, forget, gain, mlp_gated, ss_ref }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(largs, 7);
        e.dispatchGroups(mtl.Size.of(64, row_tiles8, 1), mtl.Size.of(288, 1, 1));
        e.barrier();

        e.setPipeline(p.router_scores_inv);
        inline for (.{ mlp_gated, norm_w, ss_ref, r_weight, scores }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(gargs, 5);
        e.dispatchGroups(mtl.Size.of(experts, row_tiles4, 1), mtl.Size.of(32, 1, 1));

        const su_g = if (rot) |rt| rt.su_g else norm_w;
        const su_u = if (rot) |rt| rt.su_u else norm_w;
        const rot_g = if (rot) |rt| rt.rot_g else mlp_normed;
        const rot_u = if (rot) |rt| rt.rot_u else mlp_normed;
        e.setPipeline(p.norm_rot_gu);
        inline for (.{ mlp_gated, norm_w, ss_ref, su_g, su_u, mlp_normed, rot_g, rot_u }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(gargs, 8);
        e.dispatchGroups(mtl.Size.of(18, rows, 1), mtl.Size.of(32, 1, 1));
        e.barrier();

        e.setPipeline(p.router_pick);
        inline for (.{ scores, r_bias, ids, r_weights }, 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
        e.setValue(gargs, 4);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
    }
};
