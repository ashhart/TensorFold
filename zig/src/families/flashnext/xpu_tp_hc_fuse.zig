//! Opt-in Flash Next TP=2 spin AllReduce (`XPU_TP_SPIN=1`) and fused HC writeback + RMSNorm (`XPU_TP_HC_FUSE=1`).
const ld = @import("xpu_load.zig");
const ops = @import("xpu_ops.zig");
const Runner = @import("xpu_forward.zig").Runner;

const max_tp = ld.max_tp;
const eps = ld.eps;

/// XPU_TP_SPIN=1: decode and verify TP=2 AllReduces (up to 48 rows) run on the event-free peer-store spin kernel.
pub fn loadTpSpin(r: *Runner) !void {
    if (r.tp != 2 or r.comm.paired_f32) return;
    try r.comm.enableSpin(r.gpus[0..r.tp], r.lists[0..r.tp]);
    for (0..r.tp) |rk| r.devs[rk].g = r.gpus[rk];
}

/// XPU_TP_HC_FUSE=1: fuse TP=2 spin AllReduce with 4-stream HC writeback and RMSNorm (requires XPU_TP_SPIN=1 and TP=2).
pub fn loadTpHcFuse(r: *Runner) void {
    if (r.comm.spin_mode and r.tp == 2 and !r.comm.paired_f32) r.tp_hc_fuse = true;
}

/// True when `rows` on this runner take the fused TP=2 spin AllReduce + HC writeback + RMSNorm path.
pub fn eligible(r: *const Runner, rows: usize) bool {
    return r.tp_hc_fuse and rows > 1 and r.shp.model.format != .tfq and r.shp.reducesAttention() and r.comm.spinHcNormEligible(rows, r.shp.model.hidden);
}

const HcPtrs = struct {
    h: [max_tp]*anyopaque,
    inj: [max_tp]*anyopaque,
    scale: [max_tp]*anyopaque,
    norm: [max_tp]*anyopaque,
};

fn hcPtrs(r: *Runner, l: usize, comptime is_mlp: bool) HcPtrs {
    var out: HcPtrs = undefined;
    for (0..r.tp) |rk| {
        const a = &r.acts[rk];
        const lw = &r.weights[rk].layers[l];
        out.h[rk] = a.h;
        out.inj[rk] = a.inj;
        out.scale[rk] = if (is_mlp) lw.mlp_hc.scale else lw.attn_hc.scale;
        out.norm[rk] = a.norm;
    }
    return out;
}

/// Completes layer `l`'s attention AllReduce and `mlp_hc` readout (fused when `fuse_hc` is true).
pub fn finishLayerAttn(r: *Runner, l: usize, rows: usize, br_dst: []const *anyopaque, fuse_hc: bool) !void {
    if (fuse_hc) {
        const p = hcPtrs(r, l, true);
        try r.comm.allReduceHcNormSpin(
            r.gpus[0..r.tp],
            r.lists[0..r.tp],
            null,
            p.h[0..r.tp],
            p.inj[0..r.tp],
            p.scale[0..r.tp],
            p.norm[0..r.tp],
            eps,
            rows,
            r.shp.model.hidden,
        );
        for (0..r.tp) |rk| try ops.hcReadoutPostNorm(&r.devs[rk], &r.acts[rk], r.weights[rk].layers[l].mlp_hc, rows);
    } else {
        if (r.shp.reducesAttention()) try r.comm.allReduceF32(r.gpus[0..r.tp], r.lists[0..r.tp], null, br_dst, rows * r.shp.model.hidden);
        for (0..r.tp) |rk| try ops.hcReadout(&r.devs[rk], &r.acts[rk], r.weights[rk].layers[l].mlp_hc, r.acts[rk].h, r.acts[rk].branch, r.acts[rk].inj, 1, rows);
    }
}

/// Completes layer `l`'s MoE AllReduce (fused with layer `l + 1`'s `attn_hc` writeback + norm when `fuse_hc` is true).
pub fn finishLayerMoe(r: *Runner, l: usize, rows: usize, br_dst: []const *anyopaque, fuse_hc: bool, pending_br: *i32) !void {
    if (fuse_hc and l + 1 < r.shp.model.layers) {
        const p = hcPtrs(r, l + 1, false);
        try r.comm.allReduceHcNormSpin(
            r.gpus[0..r.tp],
            r.lists[0..r.tp],
            null,
            p.h[0..r.tp],
            p.inj[0..r.tp],
            p.scale[0..r.tp],
            p.norm[0..r.tp],
            eps,
            rows,
            r.shp.model.hidden,
        );
    } else {
        try r.finishMoe(rows, br_dst);
        pending_br.* = 1;
    }
}
