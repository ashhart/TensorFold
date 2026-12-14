//! ERNIE 5.5's kernel modules: core's and the family's, loaded together for the model's blocks.
const cuda = @import("cuda");
const hca_cuda = @import("cuda_hca.zig");
const index_cuda = @import("cuda_index.zig");
const mhc_cuda = @import("cuda_mhc.zig");
const head_cuda = @import("cuda_head.zig");
const moe_cuda = @import("cuda_moe.zig");
const dspark_cuda = @import("cuda_dspark.zig");

/// The modules the blocks launch from.
pub const Kernels = struct {
    lane: cuda.qmmf.Lane,
    norms: cuda.norms.Norms,
    mla: cuda.mla.Mla,
    attn: hca_cuda.Attn,
    hca: hca_cuda.Hca,
    act: cuda.act_rows.ActRows,
    mhc: mhc_cuda.Mhc,
    qk: cuda.qk_rows.QkRows,
    si: cuda.sparse_index.SparseIndex,
    topk: cuda.topk_rows.TopkRows,
    index: index_cuda.Index,
    head: head_cuda.Head,
    moe: moe_cuda.Moe,
    glue: cuda.moe_glue.MoeGlue,
    mx: cuda.experts.Mxfp4Experts,
    experts: cuda.Module, // the plan's kernels
    router: cuda.grouped.Router,
    dsp: dspark_cuda.Dspark,
    tfq: ?cuda.tfq6.Kernels = null, // TFQ v6 experts' module and batch room, for weights that carry them (withTfq6)

    pub fn load(d: *const cuda.Driver, sm: u32) !Kernels {
        var k: Kernels = undefined;
        k.lane = try cuda.qmmf.Lane.load(d, sm);
        errdefer k.lane.unload();
        k.norms = try cuda.norms.Norms.load(d);
        errdefer k.norms.unload();
        k.mla = try cuda.mla.Mla.load(d);
        errdefer k.mla.unload();
        k.attn = try hca_cuda.Attn.load(d);
        errdefer k.attn.unload();
        k.hca = try hca_cuda.Hca.load(d);
        errdefer k.hca.unload();
        k.act = try cuda.act_rows.ActRows.load(d);
        errdefer k.act.unload();
        k.mhc = try mhc_cuda.Mhc.load(d);
        errdefer k.mhc.unload();
        k.qk = try cuda.qk_rows.QkRows.load(d);
        errdefer k.qk.unload();
        k.si = try cuda.sparse_index.SparseIndex.load(d);
        errdefer k.si.unload();
        k.topk = try cuda.topk_rows.TopkRows.load(d);
        errdefer k.topk.unload();
        k.index = try index_cuda.Index.load(d);
        errdefer k.index.unload();
        k.head = try head_cuda.Head.load(d);
        errdefer k.head.unload();
        k.moe = try moe_cuda.Moe.load(d);
        errdefer k.moe.unload();
        k.glue = try cuda.moe_glue.MoeGlue.load(d);
        errdefer k.glue.unload();
        k.mx = try cuda.experts.Mxfp4Experts.load(d, k.lane.prompt_sms);
        errdefer k.mx.unload();
        k.experts = try cuda.Module.load(d, cuda.kernels.experts);
        errdefer k.experts.unload();
        k.router = try cuda.grouped.Router.resolve(k.experts);
        k.dsp = try dspark_cuda.Dspark.load(d);
        k.tfq = null;
        return k;
    }

    /// TFQ v6's experts module, with batch room for `slots` (rows x top-k) picks a call.
    pub fn withTfq6(k: *Kernels, d: *const cuda.Driver, slots: usize) !void {
        if (k.tfq == null) k.tfq = try cuda.tfq6.Kernels.load(d);
        try k.tfq.?.reserveMoeBatch(slots);
    }

    pub fn unload(k: *Kernels) void {
        k.dsp.unload();
        if (k.tfq) |*t| t.unload();
        k.experts.unload();
        k.mx.unload();
        k.glue.unload();
        k.moe.unload();
        k.head.unload();
        k.index.unload();
        k.topk.unload();
        k.si.unload();
        k.qk.unload();
        k.mhc.unload();
        k.act.unload();
        k.hca.unload();
        k.attn.unload();
        k.mla.unload();
        k.norms.unload();
        k.lane.unload();
    }
};
