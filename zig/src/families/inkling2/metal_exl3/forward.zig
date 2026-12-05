//! Mini's whole forward (48 visits at its three passes.
const std = @import("std");
const mtl = @import("metal");
const ap = @import("attention_plan.zig");
const glue = @import("glue.zig");
const state = @import("state.zig");
const model_file = @import("model.zig");
const layers = @import("forward_layers.zig");
const layer_plan = @import("../plan.zig");

const Model = model_file.Model;
pub const Ref = state.Ref;
pub const Segment = layers.Segment;
pub const Meta = layers.Meta;
pub const LogitMode = enum { logits, argmax, both };
pub const dense = layers.dense;
pub const commitHistories = layers.commitHistories;
pub const commitTreeHistories = layers.commitTreeHistories;
pub const commitTreeKv = layers.commitTreeKv;

/// Device-to-device token id copy run in CB1 before embedNorm (e.g. DFlash2 GPU-held drafts into scratch.ids).
pub const IdCopy = struct { src: mtl.Buffer, src_off: usize, dst_row: usize, count: usize };

/// Encoded BF16 image embeddings replacing placeholder tokens [row, row + rows) of one prefill chunk.
pub const ImageRows = @import("../metal/forward.zig").ImageRows;

pub const Options = struct {
    all: bool = false,
    ids: ?Ref = null,
    id_copies: []const IdCopy = &.{},
    meta: ?Ref = null,
    flight: ?*mtl.CommandBuffer = null,
    taps: ?state.Ref = null,
    tap_from: usize = 0,
    need_logits: bool = true,
    logits_mode: LogitMode = .logits,
    argmax_out: ?Ref = null,
    images: []const ImageRows = &.{},
};

pub const FinalPlan = struct { work_from: usize = 0, work_rows: usize, logits_rows: usize, logits_row: usize, capture_rows: usize };

/// Features normalize all rows; without full logits, only the last unembeds. taps=null preserves the original plan.
pub fn finalPlan(rows: usize, all: bool, taps: bool) FinalPlan {
    return finalPlanFrom(rows, all, taps, 0);
}

/// Tail-only final plan: normalizes and captures only rows [tap_from, rows) when taps are requested.
pub fn finalPlanFrom(rows: usize, all: bool, taps: bool, tap_from: usize) FinalPlan {
    std.debug.assert(rows > 0 and tap_from < rows);
    const wf: usize = if (all) 0 else if (taps) tap_from else rows - 1;
    const wr: usize = rows - wf;
    return .{
        .work_from = wf,
        .work_rows = wr,
        .logits_rows = if (all) rows else 1,
        .logits_row = if (all) 0 else wr - 1,
        .capture_rows = if (taps) wr else 0,
    };
}

fn commitFullHistories(m: *const Model, e: mtl.ComputeEncoder, s: *state.Scratch, segments: []const Segment) void {
    _ = s;
    for (segments) |seg| {
        if (seg.cache.pending != null and seg.tree == null) commitHistories(m, e, seg.cache, seg.rows);
    }
}

/// Image rows ride one segment's chunk, fit their buffer, and replace only placeholder tokens.
fn checkImages(m: *const Model, ids: []const u32, segments: usize, options: Options) !void {
    if (options.images.len == 0) return;
    if (segments != 1 or options.ids != null) return error.Inkling2ImageRows;
    for (options.images) |im| {
        const end = @as(usize, im.row) + im.rows;
        if (im.rows == 0 or end > ids.len or im.off + @as(usize, im.rows) * state.hidden * 2 > im.buf.length()) return error.Inkling2ImageRows;
        for (ids[im.row..end]) |id| if (id != m.config.image_token) return error.Inkling2ImageRows;
    }
}

pub fn run(m: *const Model, s: *state.Scratch, cache: *state.Cache, ids: []const u32, options: Options) !void {
    return runShared(m, s, &.{.{ .cache = cache, .rows = ids.len }}, ids, options);
}

pub fn runShared(m: *const Model, s: *state.Scratch, segments: []const Segment, ids: []const u32, options: Options) !void {
    const rows = ids.len;
    if (m.weight_plan.n_visits > s.visits) return error.Inkling2ScratchVisits;
    for (segments) |seg| if (seg.cache.visits != m.weight_plan.n_visits) return error.Inkling2CacheShape;
    if (rows == 0 or rows > s.rows or segments.len == 0 or segments.len > state.max_segments or (!options.all and segments.len != 1) or (options.all and rows > state.batch_rows)) return error.Inkling2RowsExceeded;
    if (options.meta != null and (segments.len != 1 or rows != 1)) return error.Inkling2Segments;
    try checkImages(m, ids, segments.len, options);
    const visits: []const layer_plan.Visit = m.weight_plan.visits[0..m.weight_plan.n_visits];
    var total: usize = 0;
    var base: usize = 0;
    var need_backup = false;
    var need_deferred_commit = false;
    var need_conv_clear = false;
    if (options.id_copies.len > 0) {
        if (options.ids != null) return error.Inkling2Segments;
        for (options.id_copies) |copy| if (copy.dst_row + copy.count > rows) return error.Inkling2RowsExceeded;
    }
    for (segments, 0..) |seg, si| {
        if (seg.rows == 0 or seg.rows > state.max_rows or seg.cache.len + seg.rows > seg.cache.capacity) return error.Inkling2ContextFull;
        if (seg.rows > state.window_rows and seg.cache.pending != null) return error.Inkling2CacheTransaction;
        if (segments.len > 1 and seg.rows > state.window_rows) return error.Inkling2RowsExceeded;
        if (seg.cache.needs_conv_clear) need_conv_clear = true;
        if (seg.cache.deferred_commit != null or seg.cache.deferred_tree != null) need_deferred_commit = true;
        if (seg.cache.pending) |pending| {
            if (pending != seg.rows) return error.Inkling2CacheTransaction;
            if (!seg.cache.conv_backed_up) need_backup = true;
        }
        total += seg.rows;
        if (options.meta == null) {
            const pos: [*]i32 = @ptrCast(@alignCast(s.pos.contents() + s.posOff()));
            const seg_of: [*]i32 = @ptrCast(@alignCast(s.seg_of.contents() + s.segOfOff()));
            const segs_ptr: [*]ap.Seg = @ptrCast(@alignCast(s.segs.contents() + s.segsOff()));
            if (seg.tree) |tr| {
                for (0..seg.rows) |i| pos[base + i] = @intCast(seg.cache.len + tr.depths[i]);
            } else for (0..seg.rows) |i| pos[base + i] = @intCast(seg.cache.len + i);
            @memset(seg_of[base .. base + seg.rows], @intCast(si % ap.max_slots));
            segs_ptr[si] = .{ .row0 = 0, .n = @intCast(seg.rows), .p0 = @intCast(seg.cache.len), .off = 0 };
        }
        base += seg.rows;
    }
    if (total != rows) return error.Inkling2Segments;
    if (options.meta) |mref| {
        const meta: *Meta = @ptrCast(@alignCast(mref.buf.contents() + mref.off));
        meta.seg = .{ .row0 = 0, .n = 1, .p0 = @intCast(segments[0].cache.len), .off = 0 };
        meta.pos = @intCast(segments[0].cache.len);
        meta.seg_of = 0;
    }
    if (options.ids == null) {
        for (ids) |id| if (id >= m.config.text.vocab) return error.Inkling2Token;
        const dst_ids: [*]u32 = @ptrCast(@alignCast(s.ids.contents() + s.idsOff()));
        @memcpy(dst_ids[0..rows], ids);
    }
    const use_fused_conv = segments.len > 1 or rows <= state.window_rows;
    if (use_fused_conv) layers.prepareConvTables(m, s, segments, options.meta);
    if (layers.hasTree(segments)) layers.populateTreeSegs(s, segments);
    const stage_split = m.stage_ms and (rows <= 16 or m.stage_ms_prefill);
    const decode_cut = decodeCut(m.split_cb, rows, m.stage_ms);
    const split_cuts = !stage_split and (usesCuts(rows) or (options.flight == null and decode_cut > 0));
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const unretained_cb = m.decode_cb_batch and !stage_split and (options.flight == null or usesCuts(rows));
    var cb = if (unretained_cb) m.queue.commandBufferUnretained() else m.commandBuffer();
    if (need_conv_clear) {
        const blit = cb.blit();
        for (segments) |seg| if (seg.cache.needs_conv_clear) {
            blit.fill(seg.cache.conv, 0, seg.cache.convBytes(), 0);
        };
        blit.end();
    }
    var e = cb.compute(.concurrent);
    var st: layers.Stages = .{ .queue = m.queue, .split = stage_split, .cb = cb, .e = e };
    if (use_fused_conv) layers.declareConvResources(e, s, segments);
    if (!stage_split) if (m.exl3) |*xs| {
        xs.declareWeightResources(e);
        st.weights_declared = true;
    };
    // Earlier parts of this forward, already committed: the GPU runs them while the host encodes the next.
    var parts: [cuts.len]mtl.CommandBuffer = undefined;
    var n_parts: usize = 0;
    var cb_committed = false;
    defer for (parts[0..n_parts]) |part| part.release();
    errdefer {
        if (!cb_committed) if (st.e) |enc| enc.end();
        if (cb_committed) cb.wait() else if (n_parts > 0) parts[n_parts - 1].wait();
    }
    if (need_deferred_commit) {
        for (segments) |seg| {
            if (seg.cache.deferred_commit) |accepted| commitHistories(m, e, seg.cache, accepted);
            if (seg.cache.deferred_tree) |dt| {
                commitTreeHistories(m, e, seg.cache, dt.conv_idx);
                if (dt.compact_kv) commitTreeKv(m, e, seg.cache, dt.base_pos, dt.path[0..dt.path_len]);
            }
        }
    }
    var did_id_copy = false;
    for (options.id_copies) |copy| if (copy.count > 0) {
        layers.runtime(m, e, .copy_u32, &.{ layers.at(copy.src, copy.src_off), layers.at(s.ids, s.idsOff() + copy.dst_row * 4) }, copy.count, 0);
        did_id_copy = true;
    };
    if (need_deferred_commit or did_id_copy) e.barrier();
    if (need_backup) {
        for (segments) |seg| if (seg.cache.pending != null and !seg.cache.conv_backed_up) {
            layers.runtime(m, e, .copy_u32, &.{ layers.at(seg.cache.conv, 0), layers.at(seg.cache.backup, 0) }, seg.cache.convBytes() / 4, 0);
        };
    }
    layers.embedNorm(m, e, options.ids orelse layers.at(s.ids, s.idsOff()), layers.at(s.p, 0), @intCast(rows));
    e.barrier();
    if (options.images.len > 0) {
        for (options.images) |im| layers.copyBf16(m, e, layers.at(im.buf, im.off), layers.at(s.p, im.row * state.hidden * 2), im.rows * state.hidden);
        e.barrier();
    }
    for (visits, 0..) |*v, vi| {
        const ms_before = if (st.split) st.sum() else 0;
        try layers.visit(m, &st, s, v, segments, rows, options.taps, options.tap_from, options.meta);
        if (st.split and vi < st.visit_ms.len) st.visit_ms[vi] = st.sum() - ms_before;
        if (split_cuts and n_parts < cuts.len and vi + 1 == (if (decode_cut > 0) decode_cut else cuts[n_parts])) {
            e.end();
            cb.commit();
            if (n_parts == 0) {
                for (segments) |seg| {
                    seg.cache.deferred_commit = null;
                    seg.cache.deferred_tree = null;
                    seg.cache.needs_conv_clear = false;
                    if (seg.cache.pending != null) seg.cache.conv_backed_up = true;
                }
            }
            parts[n_parts] = cb.retain();
            n_parts += 1;
            cb = if (unretained_cb) m.queue.commandBufferUnretained() else m.commandBuffer();
            e = cb.compute(.concurrent);
            st.cb = cb;
            st.e = e;
            if (use_fused_conv) layers.declareConvResources(e, s, segments);
            if (!stage_split) if (m.exl3) |*xs| {
                xs.declareWeightResources(e);
                st.weights_declared = true;
            };
        }
    }
    if (options.need_logits or options.taps != null or options.all) {
        const final = finalPlanFrom(rows, options.all, options.taps != null, options.tap_from);
        const blocks_ref = layers.at(s.blocks, final.work_from * state.block_slots * state.hidden * 2);
        const p_ref = layers.row(s.p, final.work_from, state.hidden * 2);
        if (m.fuse_ungated_norm) {
            const nw = layers.r(m.weights.norm);
            const out = layers.at(s.mlp_normed, 0);
            glue.arBf16NormReg(&m.glue, st.enc(), blocks_ref, p_ref, layers.r(m.weights.output_query), .{ nw, nw, nw }, .{ out, out, out }, m.weight_plan.final_sources, 1, @intCast(final.work_rows));
            e = st.enc();
            e.barrier();
        } else {
            layers.arMix(m, st.enc(), blocks_ref, p_ref, layers.r(m.weights.output_query), layers.at(s.mlp_ar, 0), m.weight_plan.final_sources, 1, @intCast(final.work_rows), true);
            e = st.enc();
            e.barrier();
            layers.norm(m, e, layers.at(s.mlp_ar, 0), m.weights.norm, layers.at(s.mlp_normed, 0), final.work_rows);
            e.barrier();
        }
        if (options.taps) |to| layers.captureTap(m, e, layers.at(s.mlp_normed, 0), to, final.capture_rows, 3);
        if (options.need_logits or options.all) {
            const logits = if (options.all) layers.at(s.logits_all, 0) else layers.at(segments[0].cache.logits, 0);
            const hidden_rows = layers.at(s.mlp_normed, final.logits_row * state.hidden * 2);
            if (m.weights.unembed_scale) |sc| {
                m.fp8.?.logits(
                    &m.glue,
                    e,
                    hidden_rows,
                    m.weights.unembed,
                    sc,
                    logits,
                    layers.at(s.argmax_vals, 0),
                    layers.at(s.argmax_part_ids, 0),
                    options.argmax_out orelse layers.at(s.argmax_ids, 0),
                    final.logits_rows,
                    m.config.text.unpadded_vocab,
                    options.logits_mode != .argmax,
                    options.logits_mode != .logits,
                );
            } else {
                switch (options.logits_mode) {
                    .logits => glue.logits(&m.glue, e, hidden_rows, layers.r(m.weights.unembed), logits, @intCast(final.logits_rows), m.config.text.unpadded_vocab),
                    .argmax, .both => glue.logitsArgmax(
                        &m.glue,
                        e,
                        hidden_rows,
                        layers.r(m.weights.unembed),
                        logits,
                        layers.at(s.argmax_vals, 0),
                        layers.at(s.argmax_part_ids, 0),
                        options.argmax_out orelse layers.at(s.argmax_ids, 0),
                        @intCast(final.logits_rows),
                        m.config.text.unpadded_vocab,
                        options.logits_mode == .both,
                    ),
                }
            }
        }
    }
    commitFullHistories(m, e, s, segments);
    st.e.?.end();
    st.cb.?.commit();
    cb_committed = true;
    if (n_parts == 0) for (segments) |seg| {
        seg.cache.deferred_commit = null;
        seg.cache.deferred_tree = null;
        seg.cache.needs_conv_clear = false;
        if (seg.cache.pending != null) seg.cache.conv_backed_up = true;
    };
    if (st.split) {
        st.cb.?.wait();
        if (st.cb.?.failure()) |msg| {
            std.log.err("inkling2_loop stage final: {s}", .{msg});
            return error.GpuFailed;
        }
        st.ms[@backingInt(layers.Stage.final)] += st.cb.?.gpuSeconds() * 1e3;
    }
    if (options.flight) |flight| {
        for (parts[0..n_parts]) |part| if (part.failure()) |msg| {
            std.log.err("inkling2_loop forward: {s}", .{msg});
            return error.GpuFailed;
        };
        flight.* = st.cb.?.retain();
        if (st.split) logStages(&st, rows, segments.len, visits.len);
        return;
    }
    if (!st.split) cb.wait();
    if (st.split) logStages(&st, rows, segments.len, visits.len);
    for (parts[0..n_parts]) |part| if (part.failure()) |msg| {
        std.log.err("inkling2_loop forward: {s}", .{msg});
        return error.GpuFailed;
    };
    if (cb.failure()) |msg| {
        std.log.err("inkling2_loop forward: {s}", .{msg});
        return error.GpuFailed;
    }
    if (m.tail_hash and rows > state.window_rows) {
        var gpu_ms: f64 = cb.gpuSeconds() * 1e3;
        for (parts[0..n_parts]) |part| gpu_ms += part.gpuSeconds() * 1e3;
        try tailHash(m, segments[0].cache, rows, gpu_ms);
    }
}

fn tailHash(m: *const Model, cache: *const state.Cache, rows: usize, gpu_ms: f64) !void {
    const conv_bytes = cache.convBytes();
    const tmp = try m.device.buffer(conv_bytes, mtl.ResourceOptions.shared);
    defer tmp.deinit();
    const cb = m.queue.commandBuffer();
    const b = cb.blit();
    b.copy(cache.conv, 0, tmp, 0, conv_bytes);
    b.end();
    cb.commit();
    cb.wait();
    const conv_h = std.hash.Wyhash.hash(0, tmp.contents()[0..conv_bytes]);
    const logits_h = std.hash.Wyhash.hash(0, cache.logits.contents()[0 .. state.vocabulary * 4]);
    std.log.info("tailhash rows={d} at={d} conv={x} logits={x} gpu_ms={d:.3}", .{ rows, cache.len, conv_h, logits_h, gpu_ms });
}

/// One stagems line per split pass: every stage's GPU ms and their sum.
fn logStages(st: *const layers.Stages, rows: usize, segs: usize, n_visits: usize) void {
    const total = st.sum();
    var buf: [1024]u8 = undefined;
    if (layers.stage_prof.visitLine(&buf, rows, st.visit_ms[0..@min(n_visits, st.visit_ms.len)], st.ms[@backingInt(layers.Stage.final)], total)) |text| std.log.info("{s}", .{text}) else |_| {}
    var experts: f64 = st.ms[layers.stage_prof.experts_stage];
    for (layers.stage_prof.x_first..layers.stage_prof.stage_count) |i| experts += st.ms[i];
    std.log.info("stagems rows={d} segs={d} prep={d:.3} proj={d:.3} attend={d:.3} attn_out={d:.3} residual={d:.3} gate_norm={d:.3} router={d:.3} experts={d:.3} x_group={d:.3} x_compact={d:.3} x_gate={d:.3} x_up={d:.3} x_swiglu={d:.3} x_down={d:.3} x_combine={d:.3} mlp_out={d:.3} final={d:.3} active={d} pairs={d} nounits={d} total={d:.3}", .{ rows, segs, st.ms[0], st.ms[1], st.ms[2], st.ms[3], st.ms[4], st.ms[5], st.ms[6], experts, st.ms[10], st.ms[11], st.ms[12], st.ms[13], st.ms[14], st.ms[15], st.ms[16], st.ms[8], st.ms[9], st.active, st.pairs, st.nounits, total });
}

/// Visits after which a forward's command buffer is committed and the next begun.
pub const cuts = [_]usize{ 2, 12, 24, 36 };

pub fn usesCuts(rows: usize) bool {
    return rows > state.batch_rows;
}

/// The visit count of a decode or verify pass's first command buffer; 0 keeps one buffer.
pub fn decodeCut(split_cb: u32, rows: usize, stage_ms: bool) usize {
    return if (split_cb > 0 and !usesCuts(rows) and !stage_ms) split_cb else 0;
}
