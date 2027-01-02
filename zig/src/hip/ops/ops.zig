//! Typed launches of the model-free kernels: shapes checked here, as the kernels trust them; `Ops` holds them.

const std = @import("std");
const abi = @import("../abi.zig");
const Launcher = @import("../launches.zig").Launcher;
const Arena = @import("../arena.zig").Arena;
const types = @import("types.zig");
const products = @import("project.zig");
const attention = @import("attention.zig");
const recurrence = @import("recurrence.zig");
const norms = @import("norms.zig");
const elementwise = @import("elementwise.zig");
const moe = @import("moe.zig");
const draw = @import("draw.zig");
const tp = @import("tp.zig");
pub const mamba = @import("mamba.zig");
/// The DFlash2 drafter's ops (tap gathers, key ring, dynamic conv, block attention).
pub const draft = @import("draft.zig");

pub const Kind = types.Kind;
pub const Error = types.Error;
pub const Tensor = types.Tensor;
pub const ConvSplit = recurrence.ConvSplit;
pub const Affine = types.Affine;
/// The gated norm's gate: SiLU or sigmoid.
pub const Gate = norms.Gate;
pub const Projection = @import("core").quant.Projection;

/// Optional eager router observer invoked after `moeSelect` with the raw device `pick` buffer.
pub const RouteTap = struct {
    ctx: *anyopaque,
    record: *const fn (ctx: *anyopaque, pick_dev: u64, rows: usize, slots: usize, top_k: usize) Error!void,
};

pub const Ops = struct {
    l: *const Launcher,
    /// The activations are bf16 (fp16 where the GPU has no bf16 dot2: RDNA2).
    bf16: bool,
    stream: abi.Stream,
    arena: *Arena,
    /// A prompt's span: products and router take prefill's kernel, so rows have the same bits however cut.
    prefill: bool = false,
    /// A lane round's forward: decode tiles at any row count, so a row's bits ignore the rows it shares a round with.
    window: bool = false,
    /// rocBLAS on this stream, for bf16 projections (null: the model has none).
    blas: ?*const @import("../blas.zig").Blas = null,
    /// Drafter-only route: allows gfx12 batch-invariant draft BF16 WMMA tiles instead of rocBLAS.
    draft_bf16: bool = false,
    /// Drafter launches: admits opt-in gfx12 WMMA 4-bit affine tiles and fused conv/RMS kernels (TF_HIP_DRAFT_WMMA=1).
    draft: bool = false,
    route_tap: ?RouteTap = null,

    pub const project = products.project;
    pub const projectInto = products.projectInto;
    pub const projectSilu = products.projectSilu;
    pub const projectGroup = products.projectGroup;
    pub const projectPairSilu = draft.projectPairSilu;
    pub const projectSwiglu = products.projectSwiglu;
    pub const projectRoutedAct = products.projectRoutedAct;
    pub const projectRouted = products.projectRouted;
    pub const projectRelu2 = products.projectRelu2;
    pub const projectRoutedRelu2 = products.projectRoutedRelu2;
    pub const projectRoutedPlainRelu2 = products.projectRoutedPlainRelu2;
    pub const embedRows = products.embedRows;
    pub const affine = products.affine;
    pub const affineGroup = products.affineGroup;
    pub const affineRoutedAct = products.affineRoutedAct;
    pub const affineRouted = products.affineRouted;
    pub const embedAffine = products.embedAffine;
    pub const denseRows = products.denseRows;
    pub const denseGemm = products.denseGemm;

    /// Whether decode.hip's merged launches are on.
    pub fn fused(o: Ops) bool {
        return o.l.fuse;
    }

    /// Whether opt-in gfx12 WMMA DFlash2 drafter tiles and fused conv/RMS passes are enabled for this call.
    pub fn draftFused(o: Ops) bool {
        return o.draft and o.l.draft_wmma and o.l.fuse;
    }

    pub const attnGate = attention.attnGate;
    pub const headsRows = attention.headsRows;
    pub const ropePrefill = attention.ropePrefill;
    pub const qkRope = attention.qkRope;
    pub const ropeDecode = attention.ropeDecode;
    pub const kvWrite = attention.kvWrite;
    pub const kvWriteAt = attention.kvWriteAt;
    pub const Cache = attention.Cache;
    pub const Paged = attention.Paged;
    pub const pageWrite = attention.pageWrite;
    pub const causalPaged = attention.causalPaged;
    pub const causalPrefill = attention.causalPrefill;
    pub const causalAt = attention.causalAt;
    pub const convPrefill = recurrence.convPrefill;
    pub const convDecode = recurrence.convDecode;
    pub const convRows = recurrence.convRows;
    pub const gdnGatePrefill = recurrence.gdnGatePrefill;
    pub const gdnGate = recurrence.gdnGate;
    pub const gatedDelta = recurrence.gatedDelta;
    pub const rms = norms.rms;
    pub const rms2 = norms.rms2;
    pub const gnormOut = norms.gnormOut;
    pub const addRms = norms.addRms;
    pub const residualRms = norms.residualRms;
    pub const residualMoeRms = norms.residualMoeRms;
    pub const MoeRows = norms.MoeRows;
    pub const gnormSilu = norms.gnormSilu;
    pub const cast = elementwise.cast;
    pub const siluMul = elementwise.siluMul;
    pub const add = elementwise.add;
    pub const copyCols = elementwise.copyCols;
    pub const moeTail = moe.moeTail;
    pub const moeRouter = moe.moeRouter;
    pub const moeRouterRows = moe.moeRouterRows;
    pub const moeSelect = moe.moeSelect;
    pub const moeRoute = moe.moeRoute;
    pub const moeAct = moe.moeAct;
    pub const moeCombine = moe.moeCombine;
    pub const moeCombineGate = moe.moeCombineGate;
    pub const argmaxRows = draw.argmaxRows;
    pub const topkRows = draw.topkRows;
    pub const topkMergeTail = draw.topkMergeTail;
    pub const tokenProb = draw.tokenProb;
    pub const addWide = tp.addWide;
    pub const moeLocalize = tp.moeLocalize;
    pub const moeForeignItems = tp.moeForeignItems;
    pub const moeZeroForeign = tp.moeZeroForeign;
    pub const mambaConv = mamba.mambaConv;
    pub const mambaDt = mamba.mambaDt;
    pub const mambaScan = mamba.mambaScan;
    pub const mambaGroupNorm = mamba.mambaGroupNorm;
    pub const mambaMixer = mamba.mambaMixer;
    pub const mambaWindow = mamba.mambaWindow;
};

test "dtype numberings of the three kernel families" {
    try std.testing.expectEqual(@as(c_int, 1), @backingInt(Kind.f16));
    try std.testing.expectEqual(@as(c_int, 0), Kind.f16.cache());
    try std.testing.expectEqual(@as(c_int, 2), Kind.f16.table());
    try std.testing.expectEqual(@as(c_int, 1), Kind.bf16.table());
}

test "every launch compiles" {
    std.testing.refAllDecls(Ops);
    std.testing.refAllDecls(draft);
}
