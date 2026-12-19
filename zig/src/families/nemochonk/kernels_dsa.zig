//! Long-context DSA pipelines and dispatchers: 80-part parallel radix top-k, M=1..16 NAX scores, and INT8 ix_cache.
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");

const Ref = abi.Ref;
const DsaArgs = abi.DsaArgs;
const DsaTreeArgs = abi.DsaTreeArgs;
const DsaTopkPartArgs = abi.DsaTopkPartArgs;

pub const max_topk_parts: u32 = 80;
pub const nax_long_kv_min: u32 = 16384;
pub const parallel_topk_kv_min: u32 = 8192;

pub const TopkScratch = struct {
    hist: Ref,
    state: Ref,
    blk_cnt: Ref,
};

pub fn topkParts(active_len: u32) u32 {
    if (active_len <= parallel_topk_kv_min) return 1;
    return @min(max_topk_parts, @max(@as(u32, 16), (active_len + 1023) / 1024));
}

pub const Pipelines = struct {
    ix_scores_nax8: ?mtl.Pipeline = null,
    ix_scores_nax16: ?mtl.Pipeline = null,
    topk_init: mtl.Pipeline,
    topk_hist: mtl.Pipeline,
    topk_pick: mtl.Pipeline,
    topk_count: mtl.Pipeline,
    topk_emit: mtl.Pipeline,
    kv_ix_write_q8: mtl.Pipeline,
    tree_commit_kv_q8: mtl.Pipeline,
    ik_quant: mtl.Pipeline,
    ix_scores_q8: mtl.Pipeline,
    ix_scores_nax_q8_16: ?mtl.Pipeline = null,
    ix_scores_nax_q8_64: ?mtl.Pipeline = null,
    ix_scores_nax_q8_i8_8: ?mtl.Pipeline = null,
    ix_scores_nax_q8_i8_16: ?mtl.Pipeline = null,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        const loadNax = @import("kernels_load.zig").loadOptionalNax;
        return .{
            .ix_scores_nax8 = loadNax(mtl.Pipeline, device, lib, "nc_dsa_ix_scores_nax8"),
            .ix_scores_nax16 = loadNax(mtl.Pipeline, device, lib, "nc_dsa_ix_scores_nax16"),
            .topk_init = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_init", false),
            .topk_hist = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_hist", false),
            .topk_pick = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_pick", false),
            .topk_count = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_count", false),
            .topk_emit = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_emit", false),
            .kv_ix_write_q8 = try mtl.Pipeline.init(device, lib, "nc_dsa_kv_ix_write_q8", false),
            .tree_commit_kv_q8 = try mtl.Pipeline.init(device, lib, "nc_dsa_tree_commit_kv_q8", false),
            .ik_quant = try mtl.Pipeline.init(device, lib, "nc_dsa_ik_quant", false),
            .ix_scores_q8 = try mtl.Pipeline.init(device, lib, "nc_dsa_ix_scores_q8", false),
            .ix_scores_nax_q8_16 = loadNax(mtl.Pipeline, device, lib, "nc_dsa_ix_scores_nax_q8_16"),
            .ix_scores_nax_q8_64 = loadNax(mtl.Pipeline, device, lib, "nc_dsa_ix_scores_nax_q8_64"),
            .ix_scores_nax_q8_i8_8 = loadNax(mtl.Pipeline, device, lib, "nc_dsa_ix_scores_nax_q8_i8_8"),
            .ix_scores_nax_q8_i8_16 = loadNax(mtl.Pipeline, device, lib, "nc_dsa_ix_scores_nax_q8_i8_16"),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        inline for (@typeInfo(Pipelines).@"struct".field_names, @typeInfo(Pipelines).@"struct".field_types) |f, T| {
            if (T == mtl.Pipeline) @field(p, f).deinit();
            if (T == ?mtl.Pipeline) if (@field(p, f)) |pipe| pipe.deinit();
        }
    }
};

fn bind(e: mtl.ComputeEncoder, refs: anytype) void {
    inline for (refs, 0..) |r, idx| e.setBuffer(r.buf, r.off, idx);
}

pub fn kvIxWrite(
    p: *const Pipelines,
    base_pipe: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    qkv: Ref,
    kv: Ref,
    ln_w: Ref,
    ln_b: Ref,
    ix: Ref,
    ix_scale: ?Ref,
    mrows: Ref,
    a: DsaArgs,
) void {
    if (ix_scale) |sc| {
        e.setPipeline(p.kv_ix_write_q8);
        bind(e, .{ qkv, kv, ln_w, ln_b, ix, sc, mrows });
        e.setValue(a, 7);
    } else {
        e.setPipeline(base_pipe);
        bind(e, .{ qkv, kv, ln_w, ln_b, ix, mrows });
        e.setValue(a, 6);
    }
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn treeCommitKv(
    p: *const Pipelines,
    base_pipe: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    qkv: Ref,
    accept_ids: Ref,
    kv: Ref,
    ln_w: Ref,
    ln_b: Ref,
    ix: Ref,
    ix_scale: ?Ref,
    a: DsaTreeArgs,
) void {
    if (ix_scale) |sc| {
        e.setPipeline(p.tree_commit_kv_q8);
        bind(e, .{ qkv, accept_ids, kv, ln_w, ln_b, ix, sc });
        e.setValue(a, 7);
    } else {
        e.setPipeline(base_pipe);
        bind(e, .{ qkv, accept_ids, kv, ln_w, ln_b, ix });
        e.setValue(a, 6);
    }
    e.dispatchGroups(mtl.Size.of(a.n_accept, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn ikQuant(p: *const Pipelines, e: mtl.ComputeEncoder, src_bf16: Ref, dst_q8: Ref, dst_scale: Ref, rows: u32) void {
    e.setPipeline(p.ik_quant);
    bind(e, .{ src_bf16, dst_q8, dst_scale });
    e.setValue(rows, 3);
    e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn ixScoresScalar(
    p: *const Pipelines,
    base_pipe: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    q_ix: Ref,
    w_ix: Ref,
    ix: Ref,
    ix_scale: ?Ref,
    mrows: Ref,
    scores: Ref,
    active_len: u32,
    a: DsaArgs,
) void {
    if (ix_scale) |sc| {
        e.setPipeline(p.ix_scores_q8);
        bind(e, .{ q_ix, w_ix, ix, sc, mrows, scores });
        e.setValue(a, 6);
    } else {
        e.setPipeline(base_pipe);
        bind(e, .{ q_ix, w_ix, ix, mrows, scores });
        e.setValue(a, 5);
    }
    e.dispatchGroups(mtl.Size.of((active_len + 31) / 32, a.rows, 1), mtl.Size.of(128, 1, 1));
}

pub fn ixScores(
    p: *const Pipelines,
    base_pipe: mtl.Pipeline,
    base_nax: ?mtl.Pipeline,
    e: mtl.ComputeEncoder,
    q_ix: Ref,
    w_ix: Ref,
    ix: Ref,
    ix_scale: ?Ref,
    mrows: Ref,
    scores: Ref,
    active_len: u32,
    single_slot: bool,
    a: DsaArgs,
) void {
    const can_nax = (single_slot or a.rows == 1) and (a.rows >= 16 or active_len >= nax_long_kv_min);
    if (ix_scale) |sc| {
        if (can_nax) {
            if (a.rows <= 8) if (p.ix_scores_nax_q8_i8_8) |pipe| {
                e.setPipeline(pipe);
                bind(e, .{ q_ix, w_ix, ix, sc, mrows, scores });
                e.setValue(a, 6);
                e.dispatchGroups(mtl.Size.of((active_len + 127) / 128, (a.rows + 7) / 8, 1), mtl.Size.of(128, 1, 1));
                return;
            };
            if (p.ix_scores_nax_q8_i8_16) |pipe| {
                e.setPipeline(pipe);
                bind(e, .{ q_ix, w_ix, ix, sc, mrows, scores });
                e.setValue(a, 6);
                e.dispatchGroups(mtl.Size.of((active_len + 127) / 128, (a.rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                return;
            }
            if (a.rows >= 17) if (p.ix_scores_nax_q8_64) |pipe| {
                e.setPipeline(pipe);
                bind(e, .{ q_ix, w_ix, ix, sc, mrows, scores });
                e.setValue(a, 6);
                e.dispatchGroups(mtl.Size.of((active_len + 63) / 64, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
                return;
            };
            if (p.ix_scores_nax_q8_16) |pipe| {
                e.setPipeline(pipe);
                bind(e, .{ q_ix, w_ix, ix, sc, mrows, scores });
                e.setValue(a, 6);
                e.dispatchGroups(mtl.Size.of((active_len + 63) / 64, (a.rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
                return;
            }
        }
        ixScoresScalar(p, base_pipe, e, q_ix, w_ix, ix, sc, mrows, scores, active_len, a);
        return;
    }

    if (can_nax) {
        if (a.rows >= 17) if (base_nax) |pipe| {
            e.setPipeline(pipe);
            bind(e, .{ q_ix, w_ix, ix, mrows, scores });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((active_len + 63) / 64, (a.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
            return;
        };
        if (a.rows <= 8) if (p.ix_scores_nax8) |pipe| {
            e.setPipeline(pipe);
            bind(e, .{ q_ix, w_ix, ix, mrows, scores });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((active_len + 127) / 128, (a.rows + 7) / 8, 1), mtl.Size.of(128, 1, 1));
            return;
        };
        if (p.ix_scores_nax16) |pipe| {
            e.setPipeline(pipe);
            bind(e, .{ q_ix, w_ix, ix, mrows, scores });
            e.setValue(a, 5);
            e.dispatchGroups(mtl.Size.of((active_len + 127) / 128, (a.rows + 15) / 16, 1), mtl.Size.of(128, 1, 1));
            return;
        }
    }
    ixScoresScalar(p, base_pipe, e, q_ix, w_ix, ix, null, mrows, scores, active_len, a);
}

pub fn ixTopkSingle(base_pipe: mtl.Pipeline, e: mtl.ComputeEncoder, scores: Ref, mrows: Ref, topk_idx: Ref, a: DsaArgs) void {
    e.setPipeline(base_pipe);
    bind(e, .{ scores, mrows, topk_idx });
    e.setValue(a, 3);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn ixTopk(
    p: *const Pipelines,
    base_pipe: mtl.Pipeline,
    e: mtl.ComputeEncoder,
    scores: Ref,
    mrows: Ref,
    topk_idx: Ref,
    active_len: u32,
    ts: TopkScratch,
    a: DsaArgs,
) void {
    const parts = topkParts(active_len);
    if (parts == 1) {
        ixTopkSingle(base_pipe, e, scores, mrows, topk_idx, a);
        return;
    }
    const sync_conc = (e.dispatchType() == .concurrent);
    var pa = DsaTopkPartArgs{
        .rows = a.rows,
        .slot_keys = a.slot_keys,
        .topk = a.topk,
        .row_base = a.row_base,
        .scores_stride = a.scores_stride,
        .parts = parts,
    };
    e.setPipeline(p.topk_init);
    bind(e, .{ ts.hist, ts.state });
    e.setValue(pa, 2);
    e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
    if (sync_conc) e.barrier();

    for (0..4) |pi| {
        pa.pass = @intCast(pi);
        e.setPipeline(p.topk_hist);
        bind(e, .{ scores, mrows, ts.state, ts.hist });
        e.setValue(pa, 4);
        e.dispatchGroups(mtl.Size.of(parts, a.rows, 1), mtl.Size.of(256, 1, 1));
        if (sync_conc) e.barrier();

        e.setPipeline(p.topk_pick);
        bind(e, .{ ts.hist, mrows, ts.state });
        e.setValue(pa, 3);
        e.dispatchGroups(mtl.Size.of(a.rows, 1, 1), mtl.Size.of(256, 1, 1));
        if (sync_conc) e.barrier();
    }

    e.setPipeline(p.topk_count);
    bind(e, .{ scores, mrows, ts.state, ts.blk_cnt });
    e.setValue(pa, 4);
    e.dispatchGroups(mtl.Size.of(parts, a.rows, 1), mtl.Size.of(256, 1, 1));
    if (sync_conc) e.barrier();

    e.setPipeline(p.topk_emit);
    bind(e, .{ scores, mrows, ts.state, ts.blk_cnt, topk_idx });
    e.setValue(pa, 5);
    e.dispatchGroups(mtl.Size.of(parts, a.rows, 1), mtl.Size.of(256, 1, 1));
}

test "nemochonk parallel DSA top-k partition schedule and ABI layout" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 32), @sizeOf(DsaTopkPartArgs));
    try t.expectEqual(@as(usize, 48), @sizeOf(DsaArgs));
    try t.expectEqual(@as(u32, 1), topkParts(2049));
    try t.expectEqual(@as(u32, 1), topkParts(8192));
    try t.expectEqual(@as(u32, 16), topkParts(8193));
    try t.expectEqual(@as(u32, 16), topkParts(16384));
    try t.expectEqual(@as(u32, 64), topkParts(65536));
    try t.expectEqual(@as(u32, 80), topkParts(262144));
    try t.expectEqual(@as(u32, 80), topkParts(1048576));
}
