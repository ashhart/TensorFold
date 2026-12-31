// Sample-mode certified LM-head screening helpers extracted from backend.zig.
const std = @import("std");
const lanes = @import("lanes");
const kernels = @import("kernels.zig");
const forward = @import("forward.zig");
const head_screen = @import("head_screen.zig");
const helpers = @import("backend_helpers.zig");

fn materializeFullLogits(m: anytype, lr: u32) !void {
    const c = &m.model.c;
    const H = c.hidden;
    const lo = m.model.head.lm_head_lo;
    const hi = m.model.head.lm_head_hi;
    const h_ref = m.scratch.ref("h_final").at(@as(usize, m.scratch.rows - lr) * H * 2);
    const logits_ref = m.scratch.ref("logits");
    const da_lo: kernels.DenseArgs = .{ .K = H, .N = lo.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
    const da_hi: kernels.DenseArgs = .{ .K = H, .N = hi.rows(), .rows = lr, .x_stride = H, .y_stride = c.vocab };
    try m.k.dense(m.stream, h_ref, lo, logits_ref, true, da_lo);
    try m.k.dense(m.stream, h_ref, hi, logits_ref.at(@as(usize, lo.rows()) * 4), true, da_hi);
    try m.stream.synchronize();
}

pub fn runDecode1Sample(m: anytype, slot: u32, s: *lanes.Stream, pos: u64) !?u32 {
    const is_greedy = (s.sampling == null or s.sampling.?.temperature <= 0);
    const use_screen = !is_greedy and !m.model.head.lm_head_sharded and !m.sync.tp.active() and
        m.model.head.head_screen != null and head_screen.canScreenSample(s.sampling.?, false);
    if (!use_screen) return null;

    const r_rule = lanes.gpu_rule.rule(s.sampling.?);
    const hl = m.scratch.hs_layout;
    try m.scratch.hs_scratch.uploadAsync(hl.off_inv_t, std.mem.asBytes(&r_rule.inv_t), m.stream.handle);
    try m.scratch.hs_scratch.uploadAsync(hl.off_min_log, std.mem.asBytes(&r_rule.min_log), m.stream.handle);
    try m.graphs.runTargetDecode1Ex(m.model, m.k, &m.state, &m.scratch, m.stream, false, true, m.tapCtx(), m.sync.tp);
    if (m.taps) |*ts| try ts.recordOne(m.stream, slot, m.state.streams[slot].pos);
    if (m.use_mtp) try m.scratch.h_final.download(0, m.hLastBytes(slot));

    var fb_any: u32 = 1;
    var cnt: u32 = 0;
    try m.stream.synchronize();
    try m.scratch.hs_scratch.download(hl.off_fb_any, std.mem.asBytes(&fb_any));
    try m.scratch.hs_scratch.download(hl.off_sample_cnt, std.mem.asBytes(&cnt));
    m.state.advance(slot, 1, true, 1);

    if (fb_any == 0 and cnt > 0 and cnt <= head_screen.sample_cap) {
        var ids_buf: [head_screen.sample_cap]u32 = undefined;
        var vals_buf: [head_screen.sample_cap]f32 = undefined;
        try m.scratch.hs_scratch.download(hl.off_sample_ids, std.mem.sliceAsBytes(ids_buf[0..cnt]));
        try m.scratch.hs_scratch.download(hl.off_sample_vals, std.mem.sliceAsBytes(vals_buf[0..cnt]));
        var best_v: f32 = -std.math.inf(f32);
        var best_id: u32 = std.math.maxInt(u32);
        for (ids_buf[0..cnt], vals_buf[0..cnt]) |id, v| {
            if (v > best_v or (v == best_v and id < best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        const picked = try head_screen.sampleFromCompacted(m.a, ids_buf[0..cnt], vals_buf[0..cnt], s.sampling.?, @intCast(pos));
        // m.logits(slot) keeps the prior step's logits on screened steps; callers read it only after prefill.
        m.slots[slot].last_argmax = best_id;
        return picked;
    }

    try materializeFullLogits(m, 1);
    try m.scratch.logits.download(0, std.mem.sliceAsBytes(m.logits(slot)));
    const row_logits = m.logits(slot);
    var best_v: f32 = -std.math.inf(f32);
    var best_id: u32 = 0;
    for (row_logits, 0..) |v, idx| {
        if (v > best_v) {
            best_v = v;
            best_id = @intCast(idx);
        }
    }
    const picked = try helpers.drawToken(m.a, m.values, s, row_logits, best_id, pos, &.{});
    m.slots[slot].last_argmax = best_id;
    return picked;
}

pub fn runVerifySample(
    m: anytype,
    windows: anytype,
    out: anytype,
    segments: anytype,
    total: usize,
    any_needs_logits: bool,
    words: usize,
) !bool {
    var use_screen = any_needs_logits and !m.model.head.lm_head_sharded and !m.sync.tp.active() and
        m.model.head.head_screen != null and total <= head_screen.max_rows;
    if (!use_screen) return false;

    var hs_inv_t: [head_screen.max_rows]f32 = @splat(1.0);
    var hs_min_log: [head_screen.max_rows]f32 = @splat(0.0);
    for (windows, out, segments) |w, o, segment| {
        const rec = m.slots[segment.slot];
        const is_g = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
        for (0..o.sampled.len) |r| {
            const row = rec.first + r;
            const has_mask = (w.masks.len >= (r + 1) * words);
            if (is_g and !has_mask) {
                hs_inv_t[row] = 1.0;
                hs_min_log[row] = 0.0;
            } else if (!is_g and head_screen.canScreenSample(w.stream.sampling.?, has_mask)) {
                const rr = lanes.gpu_rule.rule(w.stream.sampling.?);
                hs_inv_t[row] = rr.inv_t;
                hs_min_log[row] = rr.min_log;
            } else {
                use_screen = false;
                break;
            }
        }
        if (!use_screen) break;
    }
    if (!use_screen) return false;

    const hl = m.scratch.hs_layout;
    try m.scratch.hs_scratch.uploadAsync(hl.off_inv_t, std.mem.sliceAsBytes(hs_inv_t[0..total]), m.stream.handle);
    try m.scratch.hs_scratch.uploadAsync(hl.off_min_log, std.mem.sliceAsBytes(hs_min_log[0..total]), m.stream.handle);
    if (windows.len == 1) {
        try m.graphs.runVerifySingleEx(m.model, m.k, &m.state, &m.scratch, m.stream, @intCast(total), false, true, m.tapCtx(), m.sync.tp);
    } else {
        try forward.encodeTarget(m.model, m.k, &m.state, &m.scratch, m.stream, .{
            .logits_rows = @intCast(total),
            .argmax_only = false,
            .sample_screen = true,
            .adaptive_topk = m.adaptive_topk,
            .taps = m.tapCtx(),
            .tp = m.sync.tp,
        });
    }
    if (m.use_mtp) {
        const H: usize = m.model.c.hidden;
        for (out, segments) |o, segment| {
            const sl = segment.slot;
            const rec = m.slots[sl];
            const dst_off = @as(usize, sl) * helpers.window * H * 2;
            const src_ptr = try m.scratch.h_final.at(rec.first * H * 2);
            try m.slot_verify_h.copyFrom(dst_off, src_ptr, o.sampled.len * H * 2, m.stream.handle);
        }
    }

    try m.stream.synchronize();
    var fb_any: u32 = 1;
    var cnts: [head_screen.max_rows]u32 = @splat(0);
    try m.scratch.hs_scratch.download(hl.off_fb_any, std.mem.asBytes(&fb_any));
    try m.scratch.hs_scratch.download(hl.off_sample_cnt, std.mem.sliceAsBytes(cnts[0..total]));
    var all_ok = (fb_any == 0);
    if (all_ok) {
        for (cnts[0..total]) |c| if (c == 0 or c > head_screen.sample_cap) {
            all_ok = false;
            break;
        };
    }
    if (!all_ok) try materializeFullLogits(m, @intCast(total));

    const vocab = m.model.c.vocab;
    var ids_buf: [head_screen.sample_cap]u32 = undefined;
    var vals_buf: [head_screen.sample_cap]f32 = undefined;
    for (windows, out, segments) |w, o, segment| {
        const sl = segment.slot;
        const rec = &m.slots[sl];
        if (m.taps) |*ts| ts.recordVerify(sl, rec.first, rec.start, @intCast(o.sampled.len));
        if (w.held > 0) @memcpy(o.drafts[0..w.held], rec.held[0..w.held]);
        if (w.tokens.len > 0) @memcpy(o.drafts[w.held..][0..w.tokens.len], w.tokens);

        const is_greedy = (w.stream.sampling == null or w.stream.sampling.?.temperature <= 0);
        for (o.sampled, 0..) |*sampled, r| {
            const row = rec.first + r;
            if (all_ok) {
                const cnt = cnts[row];
                const row_off = row * head_screen.sample_cap * 4;
                try m.scratch.hs_scratch.download(hl.off_sample_ids + row_off, std.mem.sliceAsBytes(ids_buf[0..cnt]));
                try m.scratch.hs_scratch.download(hl.off_sample_vals + row_off, std.mem.sliceAsBytes(vals_buf[0..cnt]));
                if (is_greedy) {
                    var bv: f32 = -std.math.inf(f32);
                    var bi: u32 = std.math.maxInt(u32);
                    for (ids_buf[0..cnt], vals_buf[0..cnt]) |id, v| {
                        if (v > bv or (v == bv and id < bi)) {
                            bv = v;
                            bi = id;
                        }
                    }
                    sampled.* = bi;
                } else {
                    sampled.* = try head_screen.sampleFromCompacted(m.a, ids_buf[0..cnt], vals_buf[0..cnt], w.stream.sampling.?, @intCast(w.positions[r]));
                }
            } else {
                try m.scratch.logits.download(row * vocab * 4, std.mem.sliceAsBytes(m.logits(sl)));
                sampled.* = try helpers.drawToken(m.a, m.values, w.stream, m.logits(sl), null, w.positions[r], &.{});
            }
        }
        helpers.windowPosition(&m.state, sl, rec.*, @intCast(o.sampled.len));
    }
    return true;
}
