//! Inkling 2 Mini short-convolution table prefill, resource residency and fused/segmented kernels.
const std = @import("std");
const mtl = @import("metal");
const ck = @import("../../../core/checkpoint_metal.zig");
const layer_plan = @import("../plan.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const model_file = @import("model.zig");
const small_fuse = @import("small_fuse.zig");
const decode_aux_w9 = @import("decode_aux_w9.zig");
const decode_tree_conv_w10 = @import("decode_tree_conv_w10.zig");
const pfc = @import("prefill_conv_fast.zig");
const df2_tree = @import("../dflash2_tree.zig");
const tree_ops = @import("tree_ops.zig");

const Model = model_file.Model;
pub const Ref = state.Ref;
/// A stream's rows of one forward.
pub const Segment = struct { cache: *state.Cache, rows: usize, pos: ?usize = null, pass: u32 = 0, ordered: bool = false, tree: ?*const df2_tree.TreeMeta = null };

pub fn hasTree(segments: []const Segment) bool {
    for (segments) |seg| if (seg.tree != null) return true;
    return false;
}

pub fn populateTreeSegs(s: *state.Scratch, segments: []const Segment) void {
    const out = s.tree_segs.slice(df2_tree.TreeSeg, state.max_segments);
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        const meta = if (seg.tree) |tr| tr.* else df2_tree.linearMeta(@intCast(seg.rows), @intCast(segPos(seg)));
        out[si] = meta.toSeg(@intCast(base));
        base += seg.rows;
    }
}

/// Core layers 6 to 17: a core pass's slots follow the pass before's by this many.
pub const core_span = 12;

pub fn segPos(seg: Segment) usize {
    return seg.pos orelse seg.cache.len;
}

/// The slot `seg` uses at visit `v`.
pub fn segSlot(v: *const layer_plan.Visit, seg: Segment) usize {
    return if (seg.pass > 1 and v.pass == 1) v.cache_slot + (seg.pass - 1) * core_span else v.cache_slot;
}

/// Whether the segments' convolution rows are staged one segment at a time.
pub fn ordered(segments: []const Segment) bool {
    return segments.len > 1 and segments[0].ordered;
}

fn segRef(ref: Ref, si: usize) Ref {
    return at(ref.buf, ref.off + si * @sizeOf(state.InkConvSeg));
}

/// `stageConvStatic` over every segment: one launch, or a launch a segment in order.
pub fn stageStaticSegments(m: *const Model, e: mtl.ComputeEncoder, segs: Ref, weight0: Ref, weight1: Ref, segments: []const Segment, width: usize, pairs: usize) void {
    if (!ordered(segments)) {
        stageConvStatic(m, e, segs, weight0, weight1, segments.len, width, pairs);
        e.barrier();
        return;
    }
    for (0..segments.len) |si| {
        stageConvStatic(m, e, segRef(segs, si), weight0, weight1, 1, width, pairs);
        e.barrier();
    }
}

/// `stageConvSegs` over every segment: one launch, or a launch a segment in order.
pub fn stageSegments(m: *const Model, e: mtl.ComputeEncoder, segs: Ref, segments: []const Segment, width: usize, pairs: usize) void {
    if (!ordered(segments)) {
        stageConvSegs(m, e, segs, segments.len, width, pairs);
        e.barrier();
        return;
    }
    for (0..segments.len) |si| {
        stageConvSegs(m, e, segRef(segs, si), 1, width, pairs);
        e.barrier();
    }
}
pub const Meta = state.Meta;

const StageConvArgs = extern struct { rows: u32, width: u32, commit: u32, pairs: u32 };
const CommitHistoriesArgs = extern struct { offset: u32, slots: u32, tap_rows: u32 };

fn addr(ref: Ref) u64 {
    return ref.buf.gpuAddress() + ref.off;
}

fn at(buf: mtl.Buffer, off: usize) Ref {
    return .{ .buf = buf, .off = off };
}

fn r(t: ck.Tensor) Ref {
    return .{ .buf = t.buffer, .off = t.offset };
}

pub fn declareConvResources(e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment) void {
    var ids: [state.max_segments * 3 + 13]mtl.objc.Id = undefined;
    var n: usize = 0;
    for (segments) |seg| {
        ids[n] = seg.cache.conv.id;
        ids[n + 1] = seg.cache.taps.id;
        ids[n + 2] = seg.cache.kv.id;
        n += 3;
    }
    for ([_]mtl.Buffer{ s.k_raw, s.v_raw, s.k_conv, s.v_conv, s.attn_dense, s.attn_conv, s.mlp_out, s.mlp_conv, s.q_norm, s.k_norm, s.v_norm, s.conv_stage, s.tree_segs }) |b| {
        ids[n] = b.id;
        n += 1;
    }
    e.useResources(ids[0..n], mtl.ResourceUsage.read | mtl.ResourceUsage.write);
}

pub fn convSegsRef(s: *state.Scratch, meta: ?Ref, slot: usize, kind: usize) Ref {
    if (meta) |mref| {
        return .{ .buf = mref.buf, .off = mref.off + @offsetOf(Meta, "conv_segs") + (slot * 3 + kind) * @sizeOf(state.InkConvSeg) };
    }
    return at(s.conv_segs, (slot * 3 + kind) * state.max_segments * @sizeOf(state.InkConvSeg));
}

pub fn convDynSegsRef(s: *state.Scratch, meta: ?Ref, slot: usize, cs: usize) Ref {
    if (meta) |mref| {
        return .{ .buf = mref.buf, .off = mref.off + @offsetOf(Meta, "conv_dyn_segs") + (slot * 2 + cs) * @sizeOf(glue.InkConvDynSeg) };
    }
    return at(s.conv_dyn_segs, (slot * 2 + cs) * state.max_segments * @sizeOf(glue.InkConvDynSeg));
}

pub fn prepareConvTables(m: *const Model, s: *state.Scratch, segments: []const Segment, meta: ?Ref) void {
    const mptr: ?*Meta = if (meta) |mref| @ptrCast(@alignCast(mref.buf.contents() + mref.off)) else null;
    const visits: usize = m.weight_plan.n_visits;
    std.debug.assert(visits <= s.visits and visits <= state.max_visit_slots);
    const conv_segs: []state.InkConvSeg = if (mptr == null) s.conv_segs.slice(state.InkConvSeg, s.visits * 3 * state.max_segments) else &.{};
    const conv_dyn: []glue.InkConvDynSeg = if (mptr == null) s.conv_dyn_segs.slice(glue.InkConvDynSeg, s.visits * 2 * state.max_segments) else &.{};
    var seg_bases: [state.max_segments]usize = undefined;
    var seg_conv_addrs: [state.max_segments]u64 = undefined;
    var seg_taps_addrs: [state.max_segments]u64 = undefined;
    var base: usize = 0;
    for (segments, 0..) |seg, si| {
        seg_bases[si] = base;
        seg_conv_addrs[si] = seg.cache.conv.gpuAddress();
        seg_taps_addrs[si] = seg.cache.taps.gpuAddress();
        base += seg.rows;
    }
    const single_scratch = segments.len == 1 and segments[0].cache.pending == null;
    const conv_stage_addr = s.conv_stage.gpuAddress();
    const k_raw_addr = s.k_raw.gpuAddress();
    const k_conv_addr = s.k_conv.gpuAddress();
    const v_raw_addr = s.v_raw.gpuAddress();
    const v_conv_addr = s.v_conv.gpuAddress();
    const k_norm_addr = s.k_norm.gpuAddress();
    const v_norm_addr = s.v_norm.gpuAddress();
    const attn_dense_addr = s.attn_dense.gpuAddress();
    const attn_conv_addr = s.attn_conv.gpuAddress();
    const mlp_out_addr = s.mlp_out.gpuAddress();
    const mlp_conv_addr = s.mlp_conv.gpuAddress();
    for (0..visits) |slot| {
        const is_global = m.weight_plan.at(m.weight_plan.visit(@intCast(slot)).layer).kind == .global;
        for (segments, 0..) |seg, si| {
            const cache = seg.cache;
            const b = seg_bases[si];
            const conv_addr = seg_conv_addrs[si];
            const taps_addr = seg_taps_addrs[si];
            const kv_off: u64 = @intCast(b * state.kv_width * 2);
            const h_off: u64 = @intCast(b * state.hidden * 2);
            const commit: u32 = @intFromBool(cache.pending == null);
            const st_k_addr = if (single_scratch) conv_stage_addr else taps_addr + cache.staged(slot, 0, 0).off;
            const st_v_addr = if (single_scratch) conv_stage_addr + @as(u64, @intCast((3 + seg.rows) * state.kv_width * 2)) else taps_addr + cache.staged(slot, 1, 0).off;
            const kv_desc: state.InkConvSeg = .{
                .hist0 = conv_addr + cache.history(slot, 0).off,
                .raw0 = k_raw_addr + kv_off,
                .staged0 = st_k_addr,
                .out0 = k_conv_addr + kv_off,
                .hist1 = conv_addr + cache.history(slot, 1).off,
                .raw1 = v_raw_addr + kv_off,
                .staged1 = st_v_addr,
                .out1 = v_conv_addr + kv_off,
                .rows = @intCast(seg.rows),
                .commit = commit,
            };
            if (mptr) |mp| mp.conv_segs[slot * 3 + 0] = kv_desc else conv_segs[(slot * 3 + 0) * state.max_segments + si] = kv_desc;
            if (is_global) {
                for ([_]usize{ 0, 1 }) |cs| {
                    const norm_addr = if (cs == 0) k_norm_addr else v_norm_addr;
                    const out_addr = if (cs == 0) k_conv_addr else v_conv_addr;
                    const st_kv_addr = if (cs == 0) st_k_addr else st_v_addr;
                    const dyn_desc: glue.InkConvDynSeg = .{
                        .taps = st_kv_addr,
                        .input = norm_addr + h_off,
                        .out = out_addr + kv_off,
                        .row0 = @intCast(b),
                        .rows = @intCast(seg.rows),
                    };
                    if (mptr) |mp| mp.conv_dyn_segs[slot * 2 + cs] = dyn_desc else conv_dyn[(slot * 2 + cs) * state.max_segments + si] = dyn_desc;
                }
            }
            inline for (.{ .{ 1, 2, attn_dense_addr, attn_conv_addr }, .{ 2, 3, mlp_out_addr, mlp_conv_addr } }) |entry| {
                const st_post_addr = if (single_scratch) conv_stage_addr else taps_addr + cache.staged(slot, entry[1], 0).off;
                const h_post_addr = conv_addr + cache.history(slot, entry[1]).off;
                const post_desc: state.InkConvSeg = .{
                    .hist0 = h_post_addr,
                    .raw0 = entry[2] + h_off,
                    .staged0 = st_post_addr,
                    .out0 = entry[3] + h_off,
                    .hist1 = h_post_addr,
                    .raw1 = entry[2] + h_off,
                    .staged1 = st_post_addr,
                    .out1 = entry[3] + h_off,
                    .rows = @intCast(seg.rows),
                    .commit = commit,
                };
                if (mptr) |mp| mp.conv_segs[slot * 3 + entry[0]] = post_desc else conv_segs[(slot * 3 + entry[0]) * state.max_segments + si] = post_desc;
            }
        }
    }
}

pub fn stageConv(m: *const Model, e: mtl.ComputeEncoder, hist0: Ref, raw0: Ref, staged0: Ref, hist1: Ref, raw1: Ref, staged1: Ref, rows: usize, width: usize, commit: bool, pairs: usize) void {
    std.debug.assert(pairs == 1 or pairs == 2);
    e.setPipeline(m.runtime[@backingInt(model_file.RuntimeOp.stage_conv)]);
    e.setBuffer(hist0.buf, hist0.off, 0);
    e.setBuffer(raw0.buf, raw0.off, 1);
    e.setBuffer(staged0.buf, staged0.off, 2);
    e.setBuffer(hist1.buf, hist1.off, 3);
    e.setBuffer(raw1.buf, raw1.off, 4);
    e.setBuffer(staged1.buf, staged1.off, 5);
    e.setValue(StageConvArgs{ .rows = @intCast(rows), .width = @intCast(width), .commit = @intFromBool(commit), .pairs = @intCast(pairs) }, 6);
    e.dispatchThreads(mtl.Size.of(pairs * width, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConvSegs(m: *const Model, e: mtl.ComputeEncoder, segs: Ref, n_segs: usize, width: usize, pairs: usize) void {
    std.debug.assert(pairs == 1 or pairs == 2);
    e.setPipeline(m.runtime[@backingInt(model_file.RuntimeOp.stage_conv_segs)]);
    e.setBuffer(segs.buf, segs.off, 0);
    e.setValue(state.StageConvSegsArgs{ .width = @intCast(width), .n_segs = @intCast(n_segs), .pairs = @intCast(pairs) }, 1);
    e.dispatchThreads(mtl.Size.of(pairs * width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageConvStatic(m: *const Model, e: mtl.ComputeEncoder, segs: Ref, weight0: Ref, weight1: Ref, n_segs: usize, width: usize, pairs: usize) void {
    std.debug.assert(pairs == 1 or pairs == 2);
    e.setPipeline(m.runtime[@backingInt(model_file.RuntimeOp.stage_conv_static)]);
    e.setBuffer(segs.buf, segs.off, 0);
    e.setBuffer(weight0.buf, weight0.off, 1);
    e.setBuffer(weight1.buf, weight1.off, 2);
    e.setValue(state.StageConvSegsArgs{ .width = @intCast(width), .n_segs = @intCast(n_segs), .pairs = @intCast(pairs) }, 3);
    e.dispatchThreads(mtl.Size.of(pairs * width, n_segs, 1), mtl.Size.of(256, 1, 1));
}

pub fn commitHistories(m: *const Model, e: mtl.ComputeEncoder, cache: *const state.Cache, offset: usize) void {
    e.setPipeline(m.runtime[@backingInt(model_file.RuntimeOp.commit_histories)]);
    e.setBuffer(cache.taps, 0, 0);
    e.setBuffer(cache.conv, 0, 1);
    e.setValue(CommitHistoriesArgs{ .offset = @intCast(offset), .slots = @intCast(cache.visits), .tap_rows = 3 + state.window_rows }, 2);
    e.dispatchThreads(mtl.Size.of(cache.visits * 3 * state.conv_row_values, 1, 1), mtl.Size.of(256, 1, 1));
}

pub fn stageStaticTree(m: *const Model, e: mtl.ComputeEncoder, segs: Ref, tree_segs: Ref, weight0: Ref, weight1: Ref, segments: []const Segment, width: usize, pairs: usize) void {
    tree_ops.stageConvStaticTree(&m.tree_ops, e, segs, tree_segs, weight0, weight1, segments.len, width, pairs);
    e.barrier();
}

pub fn commitTreeHistories(m: *const Model, e: mtl.ComputeEncoder, cache: *const state.Cache, idx: [3]u32) void {
    tree_ops.commitTreeHistories(&m.tree_ops, e, cache, idx);
}

pub fn commitTreeKv(m: *const Model, e: mtl.ComputeEncoder, cache: *const state.Cache, base_pos: u32, path: []const u32) void {
    tree_ops.commitTreeKv(&m.tree_ops, e, cache, base_pos, path);
}

/// Every stream's static convolution of `raw` into `out`: fused stage+conv for decode windows, split for large prefill.
pub fn postConv(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment, meta: ?Ref, slot: usize, conv_state: usize, raw: Ref, weight: ck.Tensor, out: Ref) void {
    const channels = state.convWidth(conv_state);
    if (hasTree(segments)) {
        const w = r(weight);
        stageStaticTree(m, e, convSegsRef(s, meta, slot, conv_state - 1), at(s.tree_segs, 0), w, w, segments, channels, 1);
        return;
    }
    if (segments.len > 1 or segments[0].rows <= state.window_rows) {
        const w = r(weight);
        stageStaticSegments(m, e, convSegsRef(s, meta, slot, conv_state - 1), w, w, segments, channels, 1);
        return;
    }
    var base: usize = 0;
    for (segments) |seg| {
        const taps = if (segments.len == 1 and seg.cache.pending == null) at(s.conv_stage, 0) else seg.cache.staged(slot, conv_state, 0);
        const h = seg.cache.history(slot, conv_state);
        const raw_ref = at(raw.buf, raw.off + base * channels * 2);
        stageConv(m, e, h, raw_ref, taps, h, raw_ref, taps, seg.rows, channels, seg.cache.pending == null, 1);
        base += seg.rows;
    }
    e.barrier();
    base = 0;
    for (segments) |seg| {
        const taps = if (segments.len == 1 and seg.cache.pending == null) at(s.conv_stage, 0) else seg.cache.staged(slot, conv_state, 0);
        glue.convStatic(&m.glue, e, taps, r(weight), at(out.buf, out.off + base * channels * 2), @intCast(seg.rows), @intCast(channels));
        base += seg.rows;
    }
    e.barrier();
}

/// Fused post-conv (slot 3) + mlp_partial: barrier exposes s.p; fast prefill overlaps commitConvHist after it.
pub fn postConvMlpPartial(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment, meta: ?Ref, slot: usize, raw: Ref, weight: ck.Tensor, partial: Ref, p_out: Ref) void {
    const channels = state.convWidth(3);
    if (m.prefill_conv_fast_on and segments.len == 1 and segments[0].rows > state.window_rows and segments[0].cache.pending == null) {
        const p = &m.prefill_conv_fast.?;
        const h = segments[0].cache.history(slot, 3);
        const rows: u32 = @intCast(segments[0].rows);
        if (channels % 4 == 0) {
            const wref = r(weight);
            e.setPipeline(p.conv_direct_mlp_partial);
            e.setBuffer(h.buf, h.off, 0);
            e.setBuffer(raw.buf, raw.off, 1);
            e.setBuffer(wref.buf, wref.off, 2);
            e.setBuffer(partial.buf, partial.off, 3);
            e.setBuffer(p_out.buf, p_out.off, 4);
            e.setValue(pfc.DirectConvArgs{ .rows = rows, .channels = @intCast(channels), .boundary = 0, .pad = 16 }, 5);
            e.dispatchThreads(mtl.Size.of(channels / 4, (rows + 15) / 16, 1), mtl.Size.of(64, 4, 1));
        } else {
            pfc.convDirectMlpPartial(p, e, h, raw, r(weight), partial, p_out, rows, @intCast(channels));
        }
        e.barrier();
        pfc.commitConvHist(p, e, h, raw, h, raw, rows, @intCast(channels), 1);
        return;
    }
    if (hasTree(segments)) {
        if (m.tree_conv_fuse_w10) |*tw| {
            var sr: [state.max_segments]u32 = undefined;
            var tr: usize = 0;
            for (segments, 0..) |seg, si| {
                sr[si] = @intCast(seg.rows);
                tr += seg.rows;
            }
            if (decode_tree_conv_w10.canTreePost(sr[0..segments.len], tr, ordered(segments))) {
                tw.encodeStageConvMlpPartialTree(e, convSegsRef(s, meta, slot, 2), at(s.tree_segs, 0), r(weight), raw, partial, p_out, segments.len, channels);
                e.barrier();
                return;
            }
        }
        tree_ops.stageConvMlpPartialTree(&m.tree_ops, e, convSegsRef(s, meta, slot, 2), at(s.tree_segs, 0), r(weight), raw, partial, p_out, segments.len, channels);
        e.barrier();
        return;
    }
    const sf = &m.small_fuse.?;
    if (segments.len > 1 or segments[0].rows <= state.window_rows) {
        var total_rows: usize = 0;
        for (segments) |seg| total_rows += seg.rows;
        const segs = convSegsRef(s, meta, slot, 2);
        if (m.decode_aux_w9) |*aw9| if (decode_aux_w9.Pipelines.canMlpPost(total_rows)) {
            if (!ordered(segments)) {
                aw9.encodeStageConvMlpPartial(e, segs, r(weight), raw, partial, p_out, segments.len, channels);
                e.barrier();
            } else {
                for (0..segments.len) |si| {
                    aw9.encodeStageConvMlpPartial(e, segRef(segs, si), r(weight), raw, partial, p_out, 1, channels);
                    e.barrier();
                }
            }
            return;
        };
        if (!ordered(segments)) {
            small_fuse.stageConvMlpPartial(sf, e, segs, r(weight), raw, partial, p_out, segments.len, channels);
            e.barrier();
        } else {
            for (0..segments.len) |si| {
                small_fuse.stageConvMlpPartial(sf, e, segRef(segs, si), r(weight), raw, partial, p_out, 1, channels);
                e.barrier();
            }
        }
        return;
    }
    var base: usize = 0;
    for (segments) |seg| {
        const taps = if (segments.len == 1 and seg.cache.pending == null) at(s.conv_stage, 0) else seg.cache.staged(slot, 3, 0);
        const h = seg.cache.history(slot, 3);
        const raw_ref = at(raw.buf, raw.off + base * channels * 2);
        stageConv(m, e, h, raw_ref, taps, h, raw_ref, taps, seg.rows, channels, seg.cache.pending == null, 1);
        base += seg.rows;
    }
    e.barrier();
    base = 0;
    for (segments) |seg| {
        const taps = if (segments.len == 1 and seg.cache.pending == null) at(s.conv_stage, 0) else seg.cache.staged(slot, 3, 0);
        small_fuse.convStaticMlpPartial(sf, e, taps, r(weight), at(partial.buf, partial.off + base * channels * 4), at(p_out.buf, p_out.off + base * channels * 2), @intCast(seg.rows), @intCast(channels));
        base += seg.rows;
    }
    e.barrier();
}

/// Fused static post-conv (slot 2) + attention_partial: writes s.partial and boundary s.blocks, ends with a barrier.
pub fn postConvAttnPartial(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment, meta: ?Ref, slot: usize, raw: Ref, weight: ck.Tensor, p_in: Ref, blocks: Ref, partial: Ref, boundary: usize) void {
    const channels = state.convWidth(2);
    if (m.prefill_conv_fast_on and segments.len == 1 and segments[0].rows > state.window_rows and segments[0].cache.pending == null) {
        const p = &m.prefill_conv_fast.?;
        const h = segments[0].cache.history(slot, 2);
        const rows: u32 = @intCast(segments[0].rows);
        pfc.convDirectAttnPartial(p, e, h, raw, r(weight), p_in, blocks, partial, rows, @intCast(channels), @intCast(boundary));
        e.barrier();
        pfc.commitConvHist(p, e, h, raw, h, raw, rows, @intCast(channels), 1);
        e.barrier();
        return;
    }
    if (hasTree(segments)) {
        if (m.tree_conv_fuse_w10) |*tw| {
            var sr: [state.max_segments]u32 = undefined;
            var tr: usize = 0;
            for (segments, 0..) |seg, si| {
                sr[si] = @intCast(seg.rows);
                tr += seg.rows;
            }
            if (decode_tree_conv_w10.canTreePost(sr[0..segments.len], tr, ordered(segments))) {
                tw.encodeStageConvAttnPartialTree(e, convSegsRef(s, meta, slot, 1), at(s.tree_segs, 0), r(weight), raw, p_in, blocks, partial, segments.len, channels, boundary);
                e.barrier();
                return;
            }
        }
        tree_ops.stageConvAttnPartialTree(&m.tree_ops, e, convSegsRef(s, meta, slot, 1), at(s.tree_segs, 0), r(weight), raw, p_in, blocks, partial, segments.len, channels, boundary);
        e.barrier();
        return;
    }
    const sf = &m.small_fuse.?;
    if (segments.len > 1 or segments[0].rows <= state.window_rows) {
        const segs = convSegsRef(s, meta, slot, 1);
        if (!ordered(segments)) {
            small_fuse.stageConvAttnPartial(sf, e, segs, r(weight), raw, p_in, blocks, partial, segments.len, channels, boundary);
            e.barrier();
        } else {
            for (0..segments.len) |si| {
                small_fuse.stageConvAttnPartial(sf, e, segRef(segs, si), r(weight), raw, p_in, blocks, partial, 1, channels, boundary);
                e.barrier();
            }
        }
        return;
    }
    var base: usize = 0;
    for (segments) |seg| {
        const taps = if (segments.len == 1 and seg.cache.pending == null) at(s.conv_stage, 0) else seg.cache.staged(slot, 2, 0);
        const h = seg.cache.history(slot, 2);
        const raw_ref = at(raw.buf, raw.off + base * channels * 2);
        stageConv(m, e, h, raw_ref, taps, h, raw_ref, taps, seg.rows, channels, seg.cache.pending == null, 1);
        base += seg.rows;
    }
    e.barrier();
    base = 0;
    for (segments) |seg| {
        const taps = if (segments.len == 1 and seg.cache.pending == null) at(s.conv_stage, 0) else seg.cache.staged(slot, 2, 0);
        small_fuse.convStaticAttnPartial(sf, e, taps, r(weight), at(p_in.buf, p_in.off + base * channels * 2), at(blocks.buf, blocks.off + base * state.block_slots * channels * 2), at(partial.buf, partial.off + base * channels * 4), @intCast(seg.rows), @intCast(channels), @intCast(boundary));
        base += seg.rows;
    }
    e.barrier();
}

const ConvInput = struct { raw: Ref, projected: Ref, normalized: Ref, taps: Ref, state: usize };

fn convInput(s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, local_ungated: bool, base: usize, rows: usize, scratch_stage: bool, key: bool) ConvInput {
    const cs: usize = if (key) 0 else 1;
    const normalized = if (key) at(s.k_norm, 0) else if (local_ungated) at(s.q_norm, 0) else at(s.v_norm, 0);
    const taps = if (scratch_stage) at(s.conv_stage, if (key) 0 else (3 + rows) * state.kv_width * 2) else cache.staged(v.cache_slot, cs, 0);
    return .{
        .raw = if (key) at(s.k_conv, base * state.kv_width * 2) else at(s.v_conv, base * state.kv_width * 2),
        .projected = if (key) at(s.k_raw, base * state.kv_width * 2) else at(s.v_raw, base * state.kv_width * 2),
        .normalized = at(normalized.buf, normalized.off + base * state.hidden * 2),
        .taps = taps,
        .state = cs,
    };
}

/// Stage both K and V convolution histories and new rows in one launch; updates history in place when not pending.
pub fn stageConvKv(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize, scratch_stage: bool) void {
    const local_ungated = !v.hasMessages() and m.weight_plan.at(v.layer).kind != .global;
    const kc = convInput(s, cache, v, local_ungated, base, rows, scratch_stage, true);
    const vc = convInput(s, cache, v, local_ungated, base, rows, scratch_stage, false);
    if (m.prefill_conv_fast_on and rows > state.window_rows and cache.pending == null) {
        pfc.stageConv2d(&m.prefill_conv_fast.?, e, cache.history(v.cache_slot, 0), kc.projected, kc.taps, cache.history(v.cache_slot, 1), vc.projected, vc.taps, @intCast(rows), state.kv_width, 2);
        return;
    }
    stageConv(m, e, cache.history(v.cache_slot, 0), kc.projected, kc.taps, cache.history(v.cache_slot, 1), vc.projected, vc.taps, rows, state.kv_width, cache.pending == null, 2);
}

pub fn commitConvHistKv(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize) void {
    pfc.commitConvHist(&m.prefill_conv_fast.?, e, cache.history(v.cache_slot, 0), at(s.k_raw, base * state.kv_width * 2), cache.history(v.cache_slot, 1), at(s.v_raw, base * state.kv_width * 2), @intCast(rows), state.kv_width, 2);
}

pub fn convInputForAttention(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, cache: *state.Cache, v: *const layer_plan.Visit, base: usize, rows: usize, scratch_stage: bool, key: bool) void {
    const w = &m.weights.layers[v.layer];
    const c = convInput(s, cache, v, !v.hasMessages() and m.weight_plan.at(v.layer).kind != .global, base, rows, scratch_stage, key);
    switch (if (key) w.attn.k_conv else w.attn.v_conv) {
        .static => |weight| glue.convStatic(&m.glue, e, c.taps, r(weight), c.raw, @intCast(rows), state.kv_width),
        .dynamic => |d| glue.convDynamic(&m.glue, e, c.taps, c.normalized, r(d.static_w), r(d.projection), c.raw, @intCast(rows), state.kv_width),
    }
}
