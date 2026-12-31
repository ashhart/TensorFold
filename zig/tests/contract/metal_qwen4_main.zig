//! Qwen4's Metal contract suites behind one hook: the routers, the TFP6 expert blocks, QSA, the projections and GDN.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const g = contract.gates;

const qwen4_hc = @import("metal_qwen4_hc.zig");
const qwen4_qsa_select = @import("metal_qwen4_qsa_select.zig");
const qwen4_qsa_scores = @import("metal_qwen4_qsa_scores.zig");
const qwen4_qsa_attn = @import("metal_qwen4_qsa_attn.zig");
const qwen4_qsa_norm = @import("metal_qwen4_qsa_norm.zig");
const qwen4_qsa_stage = @import("metal_qwen4_qsa_stage.zig");
const qwen4_ple = @import("metal_qwen4_ple.zig");
const qwen4_gdn = @import("metal_qwen4_gdn.zig");
const qwen4_argmax = @import("metal_qwen4_argmax.zig");
const qwen4_nax_bf16 = @import("metal_qwen4_nax_bf16.zig");
const qwen4_nax_ops = @import("metal_qwen4_nax_ops.zig");
const qwen4_nax_qsa_sparse = @import("metal_qwen4_nax_qsa_sparse.zig");
const qwen4_nax_exl3 = @import("metal_qwen4_nax_exl3.zig");
const qwen4_nax_exl3_fused = @import("metal_qwen4_nax_exl3_fused.zig");
const qwen4_q8 = @import("metal_qwen4_q8.zig");
const qwen4_dflash2_nax = @import("metal_qwen4_dflash2_nax.zig");
const qwen4_batch = @import("metal_qwen4_batch.zig");
const qwen4_batch_exl3 = @import("metal_qwen4_batch_exl3.zig");
const qwen4_nax_q8_dense = @import("metal_qwen4_nax_q8_dense.zig");
const qwen4_nax_mr = @import("metal_qwen4_nax_mr.zig");
const qwen4_nax_hc_i8 = @import("metal_qwen4_nax_hc_i8.zig");
const qwen4_nax_exl3_i8 = @import("metal_qwen4_nax_exl3_i8.zig");
const qwen4_nax_i8_default = @import("metal_qwen4_nax_i8_default.zig");
const qwen4_copy_cache = @import("metal_qwen4_copy_cache.zig");

pub const Suites = struct {
    exlr8: *@import("metal_qwen4_exlr8.zig").Suite,
    moe: *@import("metal_qwen4_moe.zig").Suite,
    nvfp4: *@import("metal_qwen4_nvfp4.zig").Suite,
    blocks: *@import("metal_qwen4_blocks.zig").Suite,
    hc: *qwen4_hc.Suite,
    qsa_select: *qwen4_qsa_select.Suite,
    qsa_scores: *qwen4_qsa_scores.Suite,
    qsa_attn: *qwen4_qsa_attn.Suite,
    qsa_norm: *qwen4_qsa_norm.Suite,
    qsa_stage: *qwen4_qsa_stage.Suite,
    ple: *qwen4_ple.Suite,
    gdn: *qwen4_gdn.Suite,
    argmax: *qwen4_argmax.Suite,
    nax_bf16: *qwen4_nax_bf16.Suite,
    nax_ops: *qwen4_nax_ops.Suite,
    nax_qsa_sparse: *qwen4_nax_qsa_sparse.Suite,
    nax_exl3: *qwen4_nax_exl3.Suite,
    nax_exl3_fused: *qwen4_nax_exl3_fused.Suite,
    q8: *qwen4_q8.Suite,
    dflash2_nax: *qwen4_dflash2_nax.Suite,
    batch: *qwen4_batch.Suite,
    batch_exl3: *qwen4_batch_exl3.Suite,
    nax_q8_dense: *qwen4_nax_q8_dense.Suite,
    nax_mr: *qwen4_nax_mr.Suite,
    nax_hc_i8: *qwen4_nax_hc_i8.Suite,
    nax_exl3_i8: *qwen4_nax_exl3_i8.Suite,
    nax_i8_default: *qwen4_nax_i8_default.Suite,
    copy_cache: *qwen4_copy_cache.Suite,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !Suites {
        const exlr8 = try @import("metal_qwen4_exlr8.zig").Suite.create(a, device, queue, kernels, only);
        errdefer exlr8.destroy();
        const moe = try @import("metal_qwen4_moe.zig").Suite.create(a, device, queue, kernels, only);
        errdefer moe.destroy();
        const nvfp4 = try @import("metal_qwen4_nvfp4.zig").Suite.create(a, device, queue, kernels, only);
        errdefer nvfp4.destroy();
        const blocks = try @import("metal_qwen4_blocks.zig").Suite.create(a, device, queue, kernels, only);
        errdefer blocks.destroy();
        const hc = try qwen4_hc.Suite.create(a, device, queue, kernels, only);
        errdefer hc.destroy();
        const qsa_select = try qwen4_qsa_select.Suite.create(a, device, queue, kernels, only);
        errdefer qsa_select.destroy();
        const qsa_scores = try qwen4_qsa_scores.Suite.create(a, device, queue, kernels, only);
        errdefer qsa_scores.destroy();
        const qsa_attn = try qwen4_qsa_attn.Suite.create(a, device, queue, kernels, only);
        errdefer qsa_attn.destroy();
        const qsa_norm = try qwen4_qsa_norm.Suite.create(a, device, queue, kernels, only);
        errdefer qsa_norm.destroy();
        const qsa_stage = try qwen4_qsa_stage.Suite.create(a, device, queue, kernels, only);
        errdefer qsa_stage.destroy();
        const ple = try qwen4_ple.Suite.create(a, device, queue, kernels, only);
        errdefer ple.destroy();
        const gdn = try qwen4_gdn.Suite.create(a, device, queue, kernels, only);
        errdefer gdn.destroy();
        const argmax = try qwen4_argmax.Suite.create(a, device, queue, kernels, only);
        errdefer argmax.destroy();
        const nax_bf16 = try qwen4_nax_bf16.Suite.create(a, device, queue, kernels, only);
        errdefer nax_bf16.destroy();
        const nax_ops = try qwen4_nax_ops.Suite.create(a, device, queue, kernels, only);
        errdefer nax_ops.destroy();
        const nax_qsa_sparse = try qwen4_nax_qsa_sparse.Suite.create(a, device, queue, kernels, only);
        errdefer nax_qsa_sparse.destroy();
        const nax_exl3 = try qwen4_nax_exl3.Suite.create(a, device, queue, kernels, only);
        errdefer nax_exl3.destroy();
        const nax_exl3_fused = try qwen4_nax_exl3_fused.Suite.create(a, device, queue, kernels, only);
        errdefer nax_exl3_fused.destroy();
        const q8 = try qwen4_q8.Suite.create(a, device, queue, kernels, only);
        errdefer q8.destroy();
        const dflash2_nax = try qwen4_dflash2_nax.Suite.create(a, device, queue, kernels, only);
        errdefer dflash2_nax.destroy();
        const batch = try qwen4_batch.Suite.create(a, device, queue, kernels, only);
        errdefer batch.destroy();
        const batch_exl3 = try qwen4_batch_exl3.Suite.create(a, device, queue, kernels, only);
        errdefer batch_exl3.destroy();
        const nax_q8_dense = try qwen4_nax_q8_dense.Suite.create(a, device, queue, kernels, only);
        errdefer nax_q8_dense.destroy();
        const nax_mr = try qwen4_nax_mr.Suite.create(a, device, queue, kernels, only);
        errdefer nax_mr.destroy();
        const nax_hc_i8 = try qwen4_nax_hc_i8.Suite.create(a, device, queue, kernels, only);
        errdefer nax_hc_i8.destroy();
        const nax_exl3_i8 = try qwen4_nax_exl3_i8.Suite.create(a, device, queue, kernels, only);
        errdefer nax_exl3_i8.destroy();
        const nax_i8_default = try qwen4_nax_i8_default.Suite.create(a, device, queue, kernels, only);
        errdefer nax_i8_default.destroy();
        const copy_cache = try qwen4_copy_cache.Suite.create(a, device, queue, kernels, only);
        errdefer copy_cache.destroy();
        return .{ .exlr8 = exlr8, .moe = moe, .nvfp4 = nvfp4, .blocks = blocks, .hc = hc, .qsa_select = qsa_select, .qsa_scores = qsa_scores, .qsa_attn = qsa_attn, .qsa_norm = qsa_norm, .qsa_stage = qsa_stage, .ple = ple, .gdn = gdn, .argmax = argmax, .nax_bf16 = nax_bf16, .nax_ops = nax_ops, .nax_qsa_sparse = nax_qsa_sparse, .nax_exl3 = nax_exl3, .nax_exl3_fused = nax_exl3_fused, .q8 = q8, .dflash2_nax = dflash2_nax, .batch = batch, .batch_exl3 = batch_exl3, .nax_q8_dense = nax_q8_dense, .nax_mr = nax_mr, .nax_hc_i8 = nax_hc_i8, .nax_exl3_i8 = nax_exl3_i8, .nax_i8_default = nax_i8_default, .copy_cache = copy_cache };
    }

    pub fn destroy(s: *Suites) void {
        s.copy_cache.destroy();
        s.nax_i8_default.destroy();
        s.nax_exl3_i8.destroy();
        s.nax_hc_i8.destroy();
        s.nax_mr.destroy();
        s.nax_q8_dense.destroy();
        s.batch_exl3.destroy();
        s.batch.destroy();
        s.dflash2_nax.destroy();
        s.q8.destroy();
        s.nax_exl3_fused.destroy();
        s.nax_exl3.destroy();
        s.nax_qsa_sparse.destroy();
        s.nax_ops.destroy();
        s.nax_bf16.destroy();
        s.argmax.destroy();
        s.exlr8.destroy();
        s.nvfp4.destroy();
        s.moe.destroy();
        s.blocks.destroy();
        s.gdn.destroy();
        s.ple.destroy();
        s.qsa_stage.destroy();
        s.qsa_norm.destroy();
        s.qsa_attn.destroy();
        s.qsa_scores.destroy();
        s.qsa_select.destroy();
        s.hc.destroy();
    }
};
