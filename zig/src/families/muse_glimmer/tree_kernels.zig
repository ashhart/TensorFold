//! Tree-DFlash2 Metal kernel argument structs, pipelines, and dispatch helpers for Muse Glimmer 1.5.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const kernels = @import("kernels.zig");

const Ref = store.Ref;

pub const TreeAttnArgs = extern struct {
    rows: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    kv_stride_slot: u32,
    ring_mask: u32,
    window: u32,
    splits: u32,
    sm_scale: f32,
    base_pos: u32,
};

pub const TreeCompactArgs = extern struct {
    slot: u32,
    kv_stride_slot: u32,
    ring_mask: u32,
    n_kv: u32,
    head_dim: u32,
    base_pos: u32,
    path_len: u32,
    path: [16]u32,
};

pub const TreeGrammarMaskArgs = extern struct {
    vocab: u32,
    stride: u32,
    words: u32,
    rows: u32,
};

pub const sample_topk_pg: u32 = 32;
pub const sample_topk_kmax: u32 = 64;
pub const sample_topk_max_vocab: u32 = 32 * 512 * 16;

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

pub const Pipelines = struct {
    qk_norm_rope_kv: mtl.Pipeline,
    exl3_qkvg_rot_out_rope_kv: mtl.Pipeline,
    attn_split: mtl.Pipeline,
    compact_kv: mtl.Pipeline,
    grammar_mask_f32: mtl.Pipeline,
    argmax_f32: mtl.Pipeline,
    sample_full_f32: mtl.Pipeline,
    topk_slices_f32: mtl.Pipeline,
    topk_race_f32: mtl.Pipeline,

    pub fn init(dev: mtl.Device, lib: mtl.Library) !Pipelines {
        const qk = try mtl.Pipeline.init(dev, lib, "mg_tree_qk_norm_rope_kv", false);
        errdefer qk.deinit();
        const ex = try mtl.Pipeline.init(dev, lib, "mg_tree_exl3_qkvg_rot_out_rope_kv", false);
        errdefer ex.deinit();
        const at = try mtl.Pipeline.init(dev, lib, "mg_tree_attn_split", false);
        errdefer at.deinit();
        const cp = try mtl.Pipeline.init(dev, lib, "mg_tree_compact_kv", false);
        errdefer cp.deinit();
        const gm = try mtl.Pipeline.init(dev, lib, "mg_tree_grammar_mask_f32", false);
        errdefer gm.deinit();
        const am = try mtl.Pipeline.init(dev, lib, "mg_tree_argmax_f32", false);
        errdefer am.deinit();
        const sf = try mtl.Pipeline.init(dev, lib, "mg_tree_sample_full_f32", false);
        errdefer sf.deinit();
        const ts = try mtl.Pipeline.init(dev, lib, "mg_tree_topk_slices_f32", false);
        errdefer ts.deinit();
        const tr = try mtl.Pipeline.init(dev, lib, "mg_tree_topk_race_f32", false);
        return .{
            .qk_norm_rope_kv = qk,
            .exl3_qkvg_rot_out_rope_kv = ex,
            .attn_split = at,
            .compact_kv = cp,
            .grammar_mask_f32 = gm,
            .argmax_f32 = am,
            .sample_full_f32 = sf,
            .topk_slices_f32 = ts,
            .topk_race_f32 = tr,
        };
    }

    pub fn deinit(p: *const Pipelines) void {
        p.qk_norm_rope_kv.deinit();
        p.exl3_qkvg_rot_out_rope_kv.deinit();
        p.attn_split.deinit();
        p.compact_kv.deinit();
        p.grammar_mask_f32.deinit();
        p.argmax_f32.deinit();
        p.sample_full_f32.deinit();
        p.topk_slices_f32.deinit();
        p.topk_race_f32.deinit();
    }

    pub fn qkNormRopeKv(p: *const Pipelines, e: mtl.ComputeEncoder, q: Ref, k_in: Ref, v_in: Ref, k_cache: Ref, v_cache: Ref, tm: Ref, a: kernels.QkRopeArgs) void {
        e.setPipeline(p.qk_norm_rope_kv);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_in.buf, k_in.off, 1);
        e.setBuffer(v_in.buf, v_in.off, 2);
        e.setBuffer(k_cache.buf, k_cache.off, 3);
        e.setBuffer(v_cache.buf, v_cache.off, 4);
        e.setBuffer(tm.buf, tm.off, 5);
        e.setValue(a, 6);
        e.dispatchGroups(mtl.Size.of(a.n_heads + a.n_kv, a.rows, 1), mtl.Size.of(64, 1, 1));
    }

    pub fn attnDecode(p: *const Pipelines, attn_reduce: mtl.Pipeline, e: mtl.ComputeEncoder, q: Ref, k_cache: Ref, v_cache: Ref, tm: Ref, gate: Ref, out: Ref, part_o: Ref, part_m: Ref, part_l: Ref, a: TreeAttnArgs) void {
        if (a.splits > 1) {
            const need_o: usize = @as(usize, a.rows) * a.n_heads * a.splits * a.head_dim * 4;
            std.debug.assert(need_o <= part_o.buf.length() - part_o.off);
        }
        e.setPipeline(p.attn_split);
        e.setBuffer(q.buf, q.off, 0);
        e.setBuffer(k_cache.buf, k_cache.off, 1);
        e.setBuffer(v_cache.buf, v_cache.off, 2);
        e.setBuffer(tm.buf, tm.off, 3);
        e.setBuffer(out.buf, out.off, 4);
        e.setBuffer(part_o.buf, part_o.off, 5);
        e.setBuffer(part_m.buf, part_m.off, 6);
        e.setBuffer(part_l.buf, part_l.off, 7);
        e.setBuffer(gate.buf, gate.off, 8);
        e.setValue(a, 9);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.n_heads, 4), a.rows, a.splits), mtl.Size.of(128, 1, 1));
        if (a.splits > 1) {
            if (e.dispatchType() == .concurrent) e.barrier();
            e.setPipeline(attn_reduce);
            e.setBuffer(part_o.buf, part_o.off, 0);
            e.setBuffer(part_m.buf, part_m.off, 1);
            e.setBuffer(part_l.buf, part_l.off, 2);
            e.setBuffer(gate.buf, gate.off, 3);
            e.setBuffer(out.buf, out.off, 4);
            e.setValue(kernels.AttnArgs{
                .rows = a.rows,
                .n_heads = a.n_heads,
                .n_kv = a.n_kv,
                .head_dim = a.head_dim,
                .kv_stride_slot = a.kv_stride_slot,
                .ring_mask = a.ring_mask,
                .window = a.window,
                .splits = a.splits,
                .sm_scale = a.sm_scale,
            }, 5);
            e.dispatchGroups(mtl.Size.of(ceilDiv(a.n_heads, 4), a.rows, 1), mtl.Size.of(128, 1, 1));
        }
    }

    pub fn compactKv(p: *const Pipelines, e: mtl.ComputeEncoder, k_cache: Ref, v_cache: Ref, a: TreeCompactArgs) void {
        e.setPipeline(p.compact_kv);
        e.setBuffer(k_cache.buf, k_cache.off, 0);
        e.setBuffer(v_cache.buf, v_cache.off, 1);
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(a.n_kv, 1, 1), mtl.Size.of(128, 1, 1));
    }

    pub fn grammarMaskF32(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, bits: Ref, a: TreeGrammarMaskArgs) void {
        e.setPipeline(p.grammar_mask_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBuffer(bits.buf, bits.off, 1);
        e.setValue(a, 2);
        e.dispatchGroups(mtl.Size.of(ceilDiv(a.words, 256), a.rows, 1), mtl.Size.of(256, 1, 1));
    }

    pub fn argmaxF32(p: *const Pipelines, e: mtl.ComputeEncoder, logits: Ref, tokens: Ref, rows: u32, vocab: u32, stride: u32) void {
        e.setPipeline(p.argmax_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBuffer(tokens.buf, tokens.off, 1);
        const dims = [2]u32{ vocab, stride };
        e.setValue(dims, 2);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn sampleFullF32(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        logits: Ref,
        tokens: Ref,
        seeds: []const u32,
        positions: []const u32,
        cfgs: []const f32,
        caps: []const u32,
        rows: u32,
        vocab: u32,
        stride: u32,
    ) void {
        e.setPipeline(p.sample_full_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBytes(std.mem.sliceAsBytes(seeds), 1);
        e.setBytes(std.mem.sliceAsBytes(positions), 2);
        e.setBytes(std.mem.sliceAsBytes(cfgs), 3);
        e.setBytes(std.mem.sliceAsBytes(caps), 4);
        e.setBuffer(tokens.buf, tokens.off, 5);
        const dims = [2]u32{ vocab, stride };
        e.setValue(dims, 6);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }

    pub fn topkSampleF32(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        logits: Ref,
        tokens: Ref,
        ck: Ref,
        ci: Ref,
        seeds: []const u32,
        positions: []const u32,
        cfgs: []const f32,
        caps: []const u32,
        rows: u32,
        vocab: u32,
        stride: u32,
    ) void {
        const dims = [2]u32{ vocab, stride };
        e.setPipeline(p.topk_slices_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBytes(std.mem.sliceAsBytes(cfgs), 1);
        e.setBytes(std.mem.sliceAsBytes(caps), 2);
        e.setValue(dims, 3);
        e.setBuffer(ck.buf, ck.off, 4);
        e.setBuffer(ci.buf, ci.off, 5);
        e.dispatchGroups(mtl.Size.of(sample_topk_pg, rows, 1), mtl.Size.of(512, 1, 1));
        if (e.dispatchType() == .concurrent) e.barrier();
        e.setPipeline(p.topk_race_f32);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBytes(std.mem.sliceAsBytes(seeds), 1);
        e.setBytes(std.mem.sliceAsBytes(positions), 2);
        e.setBytes(std.mem.sliceAsBytes(cfgs), 3);
        e.setBytes(std.mem.sliceAsBytes(caps), 4);
        e.setBuffer(tokens.buf, tokens.off, 5);
        e.setValue(dims, 6);
        e.setBuffer(ck.buf, ck.off, 7);
        e.setBuffer(ci.buf, ci.off, 8);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    }
};
