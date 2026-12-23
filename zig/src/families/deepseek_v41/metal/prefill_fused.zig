//! DeepSeek-V4.1 M5+ lossless fused prefill kernels (NAX hcmix, prenorm, actq, RoPE, joinpost).
const mtl = @import("metal");
const sources = @import("kernel_sources");
const hc = @import("hc.zig");

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };

const HcMixArgs = extern struct { dim: u32, rows: u32, iters: u32, eps: f32, hc_eps: f32, alpha: f32 };
const NormArgs = extern struct { dim: u32, rows: u32, eps: f32 };
const QuantArgs = extern struct { k: u32, nb: u32, na: u32, sa: u32, sb: u32, ta: u32, tb: u32 };
const RopeArgs = extern struct { heads: u32, head_stride: u32, row_stride: u32, off: u32, positions: u32, rows: u32 };
const PostArgs = extern struct { dim: u32, rows: u32 };
const CombPostArgs = extern struct { dim: u32, rows: u32, topk: u32, per_group: u32 };

pub const Pipelines = struct {
    hcmix_nax: ?mtl.Pipeline = null,
    prenorm_actq: [2]mtl.Pipeline,
    post_prenorm_actq: [2]mtl.Pipeline,
    actq_v8: mtl.Pipeline,
    rope_inplace: mtl.Pipeline,
    joinpost_v4: mtl.Pipeline,
    combine_joinpost_v4: mtl.Pipeline,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!device.tensorUnits()) return null;
        const lib = try mtl.Library.fromSource(device, sources.dsv41.prefill_fused, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const hcmix_nax = mtl.Pipeline.initOptional(device, lib, "tf_dsv41_pf_hcmix_nax", false) catch null;
        errdefer if (hcmix_nax) |p| p.deinit();
        const pre5 = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_prenorm_actq_v5", false);
        errdefer pre5.deinit();
        const pre8 = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_prenorm_actq_v8", false);
        errdefer pre8.deinit();
        const post5 = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_post_prenorm_actq_v5", false);
        errdefer post5.deinit();
        const post8 = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_post_prenorm_actq_v8", false);
        errdefer post8.deinit();
        const actq8 = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_actq_v8", false);
        errdefer actq8.deinit();
        const rope_ip = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_rope_inplace", false);
        errdefer rope_ip.deinit();
        const jp = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_joinpost_v4", false);
        errdefer jp.deinit();
        const cjp = try mtl.Pipeline.init(device, lib, "tf_dsv41_pf_combine_joinpost_v4", false);
        return .{
            .hcmix_nax = hcmix_nax,
            .prenorm_actq = .{ pre5, pre8 },
            .post_prenorm_actq = .{ post5, post8 },
            .actq_v8 = actq8,
            .rope_inplace = rope_ip,
            .joinpost_v4 = jp,
            .combine_joinpost_v4 = cjp,
        };
    }

    pub fn deinit(p: *Pipelines) void {
        if (p.hcmix_nax) |q| q.deinit();
        for (p.prenorm_actq) |q| q.deinit();
        for (p.post_prenorm_actq) |q| q.deinit();
        p.actq_v8.deinit();
        p.rope_inplace.deinit();
        p.joinpost_v4.deinit();
        p.combine_joinpost_v4.deinit();
    }
};

fn bind(e: mtl.ComputeEncoder, refs: []const Ref) void {
    for (refs, 0..) |r, i| e.setBuffer(r.buf, r.off, i);
}

pub fn canNorm(dim: u32) bool {
    return dim > 0 and dim % 32 == 0 and dim <= 256 * 4 * 8;
}

pub fn canHcMixNax(p: *const Pipelines, rows: u32, dim: u32) bool {
    return p.hcmix_nax != null and rows >= 32 and dim > 0 and dim % 64 == 0;
}

pub fn canActqV8(x: Ref, y: Ref, s: anytype) bool {
    return s.k > 0 and s.k % 32 == 0 and s.sa % 8 == 0 and s.sb % 8 == 0 and s.ta % 8 == 0 and s.tb % 8 == 0 and
        x.off % 16 == 0 and y.off % 16 == 0;
}

/// Multi-row Metal 4 NAX hcmix: shares FN [24][dim] across 32 rows (16 KiB TGSM).
pub fn hcmixNax(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, w: [3]Ref, out: [3]Ref, rows: u32, h: hc.Hc) void {
    e.setPipeline(p.hcmix_nax.?);
    bind(e, &.{ x, w[0], w[1], w[2], out[0], out[1], out[2] });
    e.setValue(HcMixArgs{ .dim = h.dim, .rows = rows, .iters = h.iters, .eps = h.eps, .hc_eps = h.hc_eps, .alpha = h.alpha }, 7);
    e.dispatchGroups(mtl.Size.of((rows + 31) / 32, 1, 1), mtl.Size.of(128, 1, 1));
}

/// Vectorized bfloat4 fused hc_pre + rmsnorm + act_quant: writes hn and hq directly.
pub fn prenormActq(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, pre: Ref, w: Ref, hn: Ref, hq: Ref, rows: u32, dim: u32, eps: f32) void {
    e.setPipeline(p.prenorm_actq[if (dim <= 256 * 4 * 5) 0 else 1]);
    bind(e, &.{ x, pre, w, hn, hq });
    e.setValue(NormArgs{ .dim = dim, .rows = rows, .eps = eps }, 5);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Vectorized bfloat4 fused hc_post(b, res -> x1) + hc_pre(x1 -> h2) + rmsnorm(h2 -> hn2) + act_quant(hn2 -> hq2).
pub fn postPrenormActq(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    branch: Ref,
    res: Ref,
    post: Ref,
    comb: Ref,
    pre: Ref,
    w: Ref,
    x1: Ref,
    hn2: Ref,
    hq2: Ref,
    rows: u32,
    dim: u32,
    eps: f32,
) void {
    e.setPipeline(p.post_prenorm_actq[if (dim <= 256 * 4 * 5) 0 else 1]);
    bind(e, &.{ branch, res, post, comb, pre, w, x1, hn2, hq2 });
    e.setValue(NormArgs{ .dim = dim, .rows = rows, .eps = eps }, 9);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Vectorized uint4 (8-wide, 4-lane block) exact E4M3 act_quant round trip.
pub fn actqV8(p: *const Pipelines, e: mtl.ComputeEncoder, x: Ref, y: Ref, s: anytype) void {
    e.setPipeline(p.actq_v8);
    bind(e, &.{ x, y });
    e.setValue(QuantArgs{ .k = s.k, .nb = s.nb, .na = s.na, .sa = s.sa, .sb = s.sb, .ta = s.ta, .tb = s.tb }, 2);
    const k8 = s.k / 8;
    e.dispatchThreads(mtl.Size.of(k8, s.nb, s.na), mtl.Size.of(@min(k8, 256), 1, 1));
}

/// In-place RoPE over only the last 64 dims of each head (eliminates unrotated prefix copy).
pub fn ropeInplace(p: *const Pipelines, e: mtl.ComputeEncoder, y: Ref, pos: Ref, table: Ref, rows: u32, heads: u32, head: u32, positions: u32) void {
    if (rows == 0 or heads == 0) return;
    e.setPipeline(p.rope_inplace);
    bind(e, &.{ y, pos, table });
    e.setValue(RopeArgs{ .heads = heads, .head_stride = head, .row_stride = heads * head, .off = head - 64, .positions = positions, .rows = rows }, 3);
    e.dispatchGroups(mtl.Size.of((heads + 7) / 8, rows, 1), mtl.Size.of(256, 1, 1));
}

/// Vectorized 4-wide fused MoE join + hc_post (skips dead mout write, 0-ULP exact; dim % 4 == 0).
pub fn joinpostV4(p: *const Pipelines, e: mtl.ComputeEncoder, routed: Ref, shared: Ref, res: Ref, post: Ref, comb: Ref, y: Ref, rows: u32, dim: u32) void {
    e.setPipeline(p.joinpost_v4);
    bind(e, &.{ routed, shared, res, post, comb, y });
    e.setValue(PostArgs{ .dim = dim, .rows = rows }, 6);
    e.dispatchThreads(mtl.Size.of(dim / 4, rows, 1), mtl.Size.of(@min(dim / 4, 256), 1, 1));
}

/// Vectorized 4-wide fused routed combine + shared join + hc_post (skips s.yr + s.mout R/W, 0-ULP bit-exact).
pub fn combineJoinpostV4(
    p: *const Pipelines,
    e: mtl.ComputeEncoder,
    eout: Ref,
    where: Ref,
    ids: Ref,
    shared: Ref,
    res: Ref,
    post: Ref,
    comb: Ref,
    y: Ref,
    rows: u32,
    dim: u32,
    topk: u32,
    per_group: u32,
) void {
    e.setPipeline(p.combine_joinpost_v4);
    bind(e, &.{ eout, where, ids, shared, res, post, comb, y });
    e.setValue(CombPostArgs{ .dim = dim, .rows = rows, .topk = topk, .per_group = per_group }, 8);
    e.dispatchThreads(mtl.Size.of(dim / 4, rows, 1), mtl.Size.of(@min(dim / 4, 256), 1, 1));
}
