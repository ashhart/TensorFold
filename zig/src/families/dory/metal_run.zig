//! Dory Metal forward graph encoder and synchronous test entry points.
const std = @import("std");
const mtl = @import("metal");
const schedule = @import("schedule.zig");
const model = @import("metal_model.zig");
const st = @import("metal_state.zig");
const rt = @import("metal_run_types.zig");
const exl3_ops = @import("metal_run_exl3.zig");
const head_ops = @import("metal_run_head.zig");
const sub_ops = @import("metal_run_sublayer.zig");

const Model = rt.Model;
const Enc = rt.Enc;
const DoryArgs = rt.DoryArgs;
const DoryKvCopyArgs = rt.DoryKvCopyArgs;
const DoryKvCopyPair = rt.DoryKvCopyPair;
const InlineTap = rt.InlineTap;
const tapIndexAt = rt.tapIndexAt;
const subSharedSuh = rt.subSharedSuh;
const nextSubSuh = rt.nextSubSuh;
const chunkThreads = rt.chunkThreads;
const max_batch_segs = rt.max_batch_segs;

pub const eps = rt.eps;
pub const B = rt.B;
pub const b = rt.b;
pub const bo = rt.bo;
pub const Segment = rt.Segment;
pub const SampleSpec = rt.SampleSpec;
pub const DrawSpec = rt.DrawSpec;
pub const Options = rt.Options;
pub const exl3NaxEligible = rt.exl3NaxEligible;
pub const exl3M3Eligible = rt.exl3M3Eligible;
pub const allFusedExl3 = rt.allFusedExl3;
pub const encodeSampleDraws = head_ops.encodeSampleDraws;
pub const encodeSampleFull = head_ops.encodeSampleFull;
pub const encodeEmbed = head_ops.encodeEmbed;
pub const encodeHeadLogits = head_ops.encodeHeadLogits;

/// Copy `[p0 .. p0 + rows)` across output caches from `r2` slots into isolated `r1` output slots.
pub fn encodeSyncR1Out(
    e: mtl.ComputeEncoder,
    m: *const Model,
    cache: *const st.Cache,
    p0: usize,
    rows: usize,
    concurrent: bool,
) void {
    if (rows == 0 or cache.r1_out_count == 0 or cache.r1_out_start == cache.out_start) return;
    const n = cache.r1_out_count;
    var pairs: [schedule.max_steps]DoryKvCopyPair = undefined;
    for (0..n) |oi| {
        const src_i = cache.out_start + oi;
        const dst_i = cache.r1_out_start + oi;
        pairs[oi] = .{
            .src_k_el = @intCast(cache.keys(src_i) / 2),
            .dst_k_el = @intCast(cache.keys(dst_i) / 2),
            .src_v_el = @intCast(cache.values(src_i) / 2),
            .dst_v_el = @intCast(cache.values(dst_i) / 2),
            .ring = @intCast(cache.ring(src_i)),
        };
    }
    e.setPipeline(m.pipe(.copy_r1_out_kv));
    e.setBuffer(cache.kv, 0, 0);
    e.setValue(DoryKvCopyArgs{
        .p0 = @intCast(p0),
        .rows = @intCast(rows),
        .kv_dim = @intCast(cache.kv_dim),
        .n_caches = @intCast(n),
    }, 1);
    e.setBytes(std.mem.sliceAsBytes(pairs[0..n]), 2);
    e.dispatchThreads(
        mtl.Size.of(cache.kv_dim, rows, n * 2),
        mtl.Size.of(@min(cache.kv_dim, 256), 1, 1),
    );
    if (concurrent) e.barrier();
}

/// Encode one Dory forward pass into `cb` (caller commits and waits).
pub fn encode(cb: mtl.CommandBuffer, m: *const Model, s: *st.Scratch, segments: []const Segment, opt: Options) !void {
    const c = m.config;
    const eff_loops = opt.loops_override orelse c.loops;
    if (eff_loops == 0 or eff_loops > c.loops) return error.BadLoops;
    const eff_sched = if (eff_loops == c.loops) m.sched else schedule.build(try c.withLoops(eff_loops));
    const eff_taps = opt.tap_steps_override orelse m.tap_steps[0..m.taps];
    const out_n = st.outputCacheCount(c);
    const eff_out_start = eff_sched.caches - out_n;

    var total_rows: usize = 0;
    for (segments) |seg| {
        if (seg.rows == 0 or seg.p0 + seg.rows > seg.cache.capacity) return error.BadDorySegment;
        if (opt.isolate_r1_out and out_n > 0 and c.loops > 1 and seg.cache.r1_out_start == seg.cache.out_start) {
            return error.MissingR1OutCache;
        }
        total_rows += seg.rows;
    }
    if (total_rows == 0 or total_rows > s.rows) return error.TooManyDoryRows;
    if (opt.seg_last_heads) {
        if (opt.heads != segments.len or opt.heads > s.rows) return error.TooManyDoryRows;
        if (opt.logits_dst == null and opt.heads > s.logits_rows) return error.TooManyDoryRows;
    } else if (opt.heads > 0 and (opt.head0 + opt.heads > total_rows or opt.heads > s.logits_rows)) {
        return error.TooManyDoryRows;
    }
    if (opt.start_loop > 0) {
        if (opt.start_loop != 1 or opt.start_loop >= eff_loops) return error.BadLoops;
    }

    const d = c.hidden;
    const f = c.factors();
    const conc = !allFusedExl3(m);
    const x: Enc = .{
        .e = cb.compute(if (conc) .concurrent else .serial),
        .m = m,
        .s = s,
        .force_decode_attn = opt.force_decode_attn,
        .concurrent = conc,
        .fast_m1 = (total_rows == 1),
    };
    defer x.e.end();

    if (segments.len > 1 and segments.len <= max_batch_segs) {
        var kv_ids: [max_batch_segs]mtl.objc.Id = undefined;
        for (segments, 0..) |seg, si| kv_ids[si] = seg.cache.kv.id;
        x.e.useResources(kv_ids[0..segments.len], mtl.ResourceUsage.read | mtl.ResourceUsage.write);
    }

    if (opt.isolate_r1_out) {
        var did_sync = false;
        for (segments) |seg| {
            const sync_end = if (seg.r1_sync_end > 0) @min(seg.r1_sync_end, seg.p0) else 0;
            if (seg.cache.r1_out_synced < sync_end) {
                encodeSyncR1Out(x.e, m, seg.cache, seg.cache.r1_out_synced, sync_end - seg.cache.r1_out_synced, false);
                seg.cache.r1_out_synced = sync_end;
                did_sync = true;
            }
        }
        if (did_sync) x.barrier();
    }

    var h = b(s.h);
    var h2 = b(s.h2);
    if (opt.start_loop > 0) {
        var row_off: usize = 0;
        for (segments) |seg| {
            const pi = seg.cache.r1_prefix_input orelse return error.MissingR1Prefix;
            const ps = seg.cache.r1_prefix_state orelse return error.MissingR1Prefix;
            if (seg.r1_prefix_off + seg.rows > st.window_rows) return error.TooManyDoryRows;
            sub_ops.copyBf16(x, bo(pi, seg.r1_prefix_off * d * 2), bo(s.input, row_off * d * 2), seg.rows, d);
            sub_ops.copyBf16(x, bo(ps, seg.r1_prefix_off * d * 2), bo(s.state, row_off * d * 2), seg.rows, d);
            if (opt.taps_dst) |td| {
                const pt = seg.cache.r1_prefix_taps orelse return error.MissingR1Prefix;
                for (eff_taps, 0..) |ts, ti| {
                    if (ts < c.input and ti < 5) {
                        sub_ops.tapBf16(
                            x,
                            bo(pt, (ti * st.window_rows + seg.r1_prefix_off) * d * 2),
                            bo(td.buf, td.off + row_off * eff_taps.len * d * 2),
                            seg.rows,
                            d,
                            eff_taps.len,
                            ti,
                        );
                    }
                }
            }
            row_off += seg.rows;
        }
    } else if (opt.embeds_src) |es| {
        if (opt.embeds_mask) |em| {
            head_ops.embed(x, opt.ids orelse b(s.ids), h, total_rows);
            x.barrier();
            sub_ops.spliceEmbedsBf16(x, es, em, h, total_rows, d);
        } else {
            sub_ops.copyBf16(x, es, h, total_rows, d);
        }
    } else {
        head_ops.embed(x, opt.ids orelse b(s.ids), h, total_rows);
    }
    if (c.head_dim == 256 and (m.exl3_nax != null or m.exl3_m3 != null)) {
        const half_dh = c.head_dim / 2;
        const plane_bytes = s.rows * c.head_dim * 4;
        if (segments.len > 1 and total_rows <= st.max_batch_rows) {
            var pos_rows: [st.max_batch_rows]u32 = undefined;
            var r_idx: usize = 0;
            for (segments) |seg| {
                for (0..seg.rows) |r| {
                    pos_rows[r_idx] = @intCast(seg.p0 + r);
                    r_idx += 1;
                }
            }
            x.e.setPipeline(m.pipe(.rope_tables_batch));
            x.e.setBuffer(m.inv[0], 0, 0);
            x.e.setBuffer(m.inv[1], 0, 1);
            x.e.setBytes(std.mem.sliceAsBytes(pos_rows[0..total_rows]), 2);
            x.e.setValue(DoryArgs{
                .rows = @intCast(total_rows),
                .width = @intCast(half_dh),
            }, 3);
            x.e.setBuffer(s.rope_cs, 0, 4);
            x.e.setBuffer(s.rope_cs, plane_bytes, 5);
            x.e.dispatchGroups(mtl.Size.of(total_rows, 2, 1), mtl.Size.of(half_dh, 1, 1));
        } else {
            var row_off: usize = 0;
            for (segments) |seg| {
                x.e.setPipeline(m.pipe(.rope_tables));
                x.e.setBuffer(m.inv[0], 0, 0);
                x.e.setBuffer(m.inv[1], 0, 1);
                x.e.setValue(DoryArgs{
                    .rows = @intCast(seg.rows),
                    .width = @intCast(half_dh),
                    .extra = @intCast(seg.p0),
                    .stride = @intCast(row_off),
                }, 2);
                x.e.setBuffer(s.rope_cs, 0, 3);
                x.e.setBuffer(s.rope_cs, plane_bytes, 4);
                x.e.dispatchGroups(mtl.Size.of(seg.rows, 2, 1), mtl.Size.of(half_dh, 1, 1));
                row_off += seg.rows;
            }
        }
    }
    x.barrier();

    const start_step: usize = if (opt.start_loop > 0) c.input + opt.start_loop * c.recurrent else 0;
    const fuse_loop = !opt.disable_loop_fusion and (m.exl3_nax != null or m.exl3_m3 != null) and s.exl3 != null and d <= 4096 and (d % 128 == 0);
    var pre_rotated = false;
    var skip_enter = false;
    const steps_slice = eff_sched.slice();
    for (steps_slice[start_step..], start_step..) |step, step_idx| {
        if (step.enter) {
            if (skip_enter) {
                skip_enter = false;
            } else if (step.loop == 0 and fuse_loop) {
                const enter_suh = subSharedSuh(m, step.sub);
                const rot_buf = s.exl3.?;
                const suh_buf = if (enter_suh) |sv| sv.buffer else rot_buf;
                const suh_off = if (enter_suh) |sv| sv.offset else 0;
                x.e.setPipeline(m.pipe(.enter0_l2_rot));
                x.e.setBuffer(h.buf, h.off, 0);
                x.e.setBuffer(s.input, 0, 1);
                x.e.setBuffer(s.state, 0, 2);
                x.e.setBuffer(suh_buf, suh_off, 3);
                x.e.setValue(DoryArgs{
                    .rows = @intCast(total_rows),
                    .width = @intCast(d),
                    .stride = @intFromBool(enter_suh != null),
                    .eps = eps,
                }, 4);
                x.e.setBuffer(rot_buf, 0, 5);
                x.e.dispatchGroups(mtl.Size.of(total_rows, 1, 1), mtl.Size.of(chunkThreads(d, 4096), 1, 1));
                x.barrier();
                pre_rotated = enter_suh != null;
            } else {
                pre_rotated = false;
                if (step.loop == 0) {
                    sub_ops.copyBf16(x, h, b(s.input), total_rows, d);
                    sub_ops.copyBf16(x, h, b(s.state), total_rows, d);
                    x.barrier();
                }
                sub_ops.l2Rows(x, b(s.state), b(s.input), h, total_rows, d);
                x.barrier();
            }
        }
        const nsu = nextSubSuh(m, &eff_sched, step_idx, step.leave);
        const cache_idx: usize = if (step.cache) |raw_ci| blk_ci: {
            if (step.sub >= c.input + c.recurrent) {
                const out_idx = raw_ci - eff_out_start;
                break :blk_ci if (opt.isolate_r1_out)
                    segments[0].cache.r1_out_start + out_idx
                else
                    segments[0].cache.out_start + out_idx;
            }
            break :blk_ci raw_ci;
        } else 0;
        const step_tap: ?InlineTap = if (fuse_loop and !step.leave and opt.taps_dst != null) blk_tp: {
            const ti = tapIndexAt(eff_taps, step_idx) orelse break :blk_tp null;
            break :blk_tp .{ .dst = opt.taps_dst.?, .n_taps = eff_taps.len, .tap_idx = ti };
        } else null;
        var tap_done = false;
        pre_rotated = switch (m.weights.subs[step.sub]) {
            .attn => |a| try sub_ops.attentionAndSlerp(x, segments, a, cache_idx, step.kind == .full, h, h2, total_rows, pre_rotated, nsu, f.alpha, step_tap, &tap_done),
            .mlp => |p| try sub_ops.mlpAndSlerp(x, p, h, h2, total_rows, pre_rotated, nsu, f.alpha, step_tap, &tap_done),
        };
        std.mem.swap(B, &h, &h2);
        if (step.leave) {
            const next_is_enter = step_idx + 1 < steps_slice.len and steps_slice[step_idx + 1].enter;
            const want_save = opt.save_r1_prefix and step.loop == 0;
            const leave_tap: ?InlineTap = if (fuse_loop and opt.taps_dst != null) blk_lt: {
                const ti = tapIndexAt(eff_taps, step_idx) orelse break :blk_lt null;
                break :blk_lt .{ .dst = opt.taps_dst.?, .n_taps = eff_taps.len, .tap_idx = ti };
            } else null;
            if (fuse_loop and next_is_enter and !want_save) {
                const leave_suh = subSharedSuh(m, steps_slice[step_idx + 1].sub);
                const rot_buf = s.exl3.?;
                const suh_buf = if (leave_suh) |sv| sv.buffer else rot_buf;
                const suh_off = if (leave_suh) |sv| sv.offset else 0;
                const tap_buf = if (leave_tap) |tp| tp.dst else h;
                const packed_tap: u32 = if (leave_tap) |tp| (@as(u32, @intCast(tp.n_taps)) << 8) | @as(u32, @intCast(tp.tap_idx)) else 0;
                x.e.setPipeline(m.pipe(.leave_enter_rot));
                x.e.setBuffer(h.buf, h.off, 0);
                x.e.setBuffer(s.input, 0, 1);
                x.e.setBuffer(s.state, 0, 2);
                x.e.setBuffer(suh_buf, suh_off, 3);
                x.e.setValue(DoryArgs{
                    .rows = @intCast(total_rows),
                    .width = @intCast(d),
                    .extra = packed_tap,
                    .stride = @intFromBool(leave_suh != null),
                    .eps = eps,
                }, 4);
                x.e.setBuffer(rot_buf, 0, 5);
                x.e.setBuffer(tap_buf.buf, tap_buf.off, 6);
                x.e.dispatchGroups(mtl.Size.of(total_rows, 1, 1), mtl.Size.of(chunkThreads(d, 4096), 1, 1));
                x.barrier();
                pre_rotated = leave_suh != null;
                skip_enter = true;
                if (leave_tap != null) tap_done = true;
            } else if (fuse_loop and !next_is_enter) {
                const leave_suh = if (step_idx + 1 < steps_slice.len) subSharedSuh(m, steps_slice[step_idx + 1].sub) else null;
                const rot_buf = s.exl3.?;
                const suh_buf = if (leave_suh) |sv| sv.buffer else rot_buf;
                const suh_off = if (leave_suh) |sv| sv.offset else 0;
                const tap_buf = if (leave_tap) |tp| tp.dst else h;
                const packed_tap: u32 = if (leave_tap) |tp| (@as(u32, @intCast(tp.n_taps)) << 8) | @as(u32, @intCast(tp.tap_idx)) else 0;
                x.e.setPipeline(m.pipe(.leave_l2_rot));
                x.e.setBuffer(h.buf, h.off, 0);
                x.e.setBuffer(s.state, 0, 1);
                x.e.setBuffer(suh_buf, suh_off, 2);
                x.e.setValue(DoryArgs{
                    .rows = @intCast(total_rows),
                    .width = @intCast(d),
                    .extra = packed_tap,
                    .stride = @intFromBool(leave_suh != null),
                    .eps = eps,
                }, 3);
                x.e.setBuffer(rot_buf, 0, 4);
                x.e.setBuffer(tap_buf.buf, tap_buf.off, 5);
                x.e.dispatchGroups(mtl.Size.of(total_rows, 1, 1), mtl.Size.of(chunkThreads(d, 4096), 1, 1));
                x.barrier();
                pre_rotated = leave_suh != null;
                if (leave_tap != null) tap_done = true;
                if (want_save) {
                    var row_off: usize = 0;
                    for (segments) |seg| {
                        if (seg.r1_prefix_off + seg.rows <= st.window_rows) {
                            if (seg.cache.r1_prefix_input) |pi| {
                                sub_ops.copyBf16(x, bo(s.input, row_off * d * 2), bo(pi, seg.r1_prefix_off * d * 2), seg.rows, d);
                            }
                            if (seg.cache.r1_prefix_state) |ps| {
                                sub_ops.copyBf16(x, bo(s.state, row_off * d * 2), bo(ps, seg.r1_prefix_off * d * 2), seg.rows, d);
                            }
                        }
                        row_off += seg.rows;
                    }
                    x.barrier();
                }
            } else {
                pre_rotated = false;
                sub_ops.l2Rows(x, h, null, b(s.state), total_rows, d);
                x.barrier();
                sub_ops.copyBf16(x, b(s.state), h, total_rows, d);
                if (want_save) {
                    var row_off: usize = 0;
                    for (segments) |seg| {
                        if (seg.r1_prefix_off + seg.rows <= st.window_rows) {
                            if (seg.cache.r1_prefix_input) |pi| {
                                sub_ops.copyBf16(x, bo(s.input, row_off * d * 2), bo(pi, seg.r1_prefix_off * d * 2), seg.rows, d);
                            }
                            if (seg.cache.r1_prefix_state) |ps| {
                                sub_ops.copyBf16(x, bo(s.state, row_off * d * 2), bo(ps, seg.r1_prefix_off * d * 2), seg.rows, d);
                            }
                        }
                        row_off += seg.rows;
                    }
                }
                x.barrier();
            }
        }
        if (opt.save_r1_prefix and step_idx < c.input) {
            for (eff_taps, 0..) |ts, ti| {
                if (ts == step_idx and ti < 5) {
                    var row_off: usize = 0;
                    for (segments) |seg| {
                        if (seg.cache.r1_prefix_taps) |pt| {
                            if (seg.r1_prefix_off + seg.rows <= st.window_rows) {
                                sub_ops.copyBf16(
                                    x,
                                    bo(h.buf, h.off + row_off * d * 2),
                                    bo(pt, (ti * st.window_rows + seg.r1_prefix_off) * d * 2),
                                    seg.rows,
                                    d,
                                );
                            }
                        }
                        row_off += seg.rows;
                    }
                    x.barrier();
                }
            }
        }
        if (opt.taps_dst) |td| if (!tap_done) {
            for (eff_taps, 0..) |ts, ti| {
                if (ts == step_idx) {
                    sub_ops.tapBf16(x, h, td, total_rows, d, eff_taps.len, ti);
                    x.barrier();
                }
            }
        };
    }

    if (opt.sync_r1_out) {
        var did_sync = false;
        for (segments) |seg| {
            if (seg.cache.r1_out_count > 0 and seg.cache.r1_out_start != seg.cache.out_start) {
                encodeSyncR1Out(x.e, m, seg.cache, seg.p0, seg.rows, false);
                if (seg.p0 <= seg.cache.r1_out_synced) {
                    seg.cache.r1_out_synced = @max(seg.cache.r1_out_synced, seg.p0 + seg.rows);
                }
                did_sync = true;
            }
        }
        if (did_sync and opt.heads > 0) x.barrier();
    }

    if (opt.heads == 0) return;
    const h_head = if (opt.seg_last_heads) blk_lh: {
        var roff: usize = 0;
        for (segments, 0..) |seg, si| {
            const src_row = roff + seg.rows - 1;
            sub_ops.copyBf16(x, bo(h.buf, h.off + src_row * d * 2), bo(h2.buf, h2.off + si * d * 2), 1, d);
            roff += seg.rows;
        }
        x.barrier();
        break :blk_lh h2;
    } else bo(h.buf, h.off + opt.head0 * d * 2);
    if (opt.sample) |spec| if (opt.skip_logits and opt.argmax_dst != null) {
        try encodeHeadLogits(
            x.e,
            m,
            h_head,
            b(s.raw_logits),
            null,
            null,
            opt.heads,
            conc,
            if (s.exl3) |eb| b(eb) else null,
            if (s.logits_ready) b(s.logits) else null,
        );
        encodeSampleFull(x.e, m, b(s.raw_logits), opt.argmax_dst.?, opt.heads, spec);
        return;
    };
    if (opt.sample_draws) |draws| {
        if (draws.len != opt.heads or opt.argmax_dst == null or m.sample == null) return error.TooManyDoryRows;
        const ld = opt.logits_dst orelse b(s.logits);
        try encodeHeadLogits(
            x.e,
            m,
            h_head,
            b(s.raw_logits),
            ld,
            null,
            opt.heads,
            conc,
            if (s.exl3) |eb| b(eb) else null,
            if (s.logits_ready) b(s.logits) else null,
        );
        x.barrier();
        encodeSampleDraws(&m.sample.?, m, x.e, s, ld, opt.argmax_dst.?, draws, @intCast(c.vocab));
        return;
    }
    try encodeHeadLogits(
        x.e,
        m,
        h_head,
        b(s.raw_logits),
        if (opt.skip_logits and opt.argmax_dst != null) null else (opt.logits_dst orelse b(s.logits)),
        opt.argmax_dst,
        opt.heads,
        conc,
        if (s.exl3) |eb| b(eb) else null,
        if (s.logits_ready) b(s.logits) else null,
    );
}

/// Synchronous single-stream forward for tests and CLI runs; writes FP32 logits into `out_logits`.
pub fn forward(
    m: *const Model,
    cache: *st.Cache,
    s: *st.Scratch,
    tokens: []const u32,
    p0: usize,
    all: bool,
    force_decode_attn: bool,
    out_logits: []f32,
) !void {
    if (tokens.len == 0 or tokens.len > s.rows) return error.TooManyDoryRows;
    const head0: usize = if (all) 0 else tokens.len - 1;
    const heads: usize = if (all) tokens.len else 1;
    if (out_logits.len != heads * m.config.vocab) return error.BadLogitsLength;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    _ = try s.ensureLogits(m.device, m.config, null);
    @memcpy(s.ids.slice(u32, tokens.len), tokens);

    const cb = m.queue.commandBuffer();
    try encode(cb, m, s, &.{.{ .cache = cache, .p0 = p0, .rows = tokens.len }}, .{
        .head0 = head0,
        .heads = heads,
        .force_decode_attn = force_decode_attn,
    });
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("dory forward failed: {s}", .{msg});
        return error.GpuFailed;
    }
    @memcpy(out_logits, s.logits.slice(f32, out_logits.len));
    cache.len = p0 + tokens.len;
}

/// Synchronous single-stream forward with precomputed BF16 embeddings.
pub fn forwardWithEmbeds(
    m: *const Model,
    cache: *st.Cache,
    s: *st.Scratch,
    tokens: []const u32,
    embeds_bf16: []const u16,
    mask: ?[]const u8,
    p0: usize,
    all: bool,
    force_decode_attn: bool,
    out_logits: []f32,
) !void {
    const d = m.config.hidden;
    if (tokens.len == 0 or tokens.len > s.rows) return error.TooManyDoryRows;
    if (embeds_bf16.len != tokens.len * d) return error.BadEmbedsLength;
    if (mask) |mk| if (mk.len != tokens.len) return error.BadEmbedsMaskLength;
    const head0: usize = if (all) 0 else tokens.len - 1;
    const heads: usize = if (all) tokens.len else 1;
    if (out_logits.len != heads * m.config.vocab) return error.BadLogitsLength;

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    @memcpy(s.ids.slice(u32, tokens.len), tokens);

    const emb_buf = try m.device.buffer(@max(embeds_bf16.len * 2, 16), mtl.ResourceOptions.shared);
    defer emb_buf.deinit();
    @memcpy(emb_buf.slice(u16, embeds_bf16.len), embeds_bf16);

    var mask_buf: ?mtl.Buffer = null;
    defer if (mask_buf) |mb| mb.deinit();
    if (mask) |mk| {
        const mb = try m.device.buffer(@max(mk.len, 16), mtl.ResourceOptions.shared);
        @memcpy(mb.slice(u8, mk.len), mk);
        mask_buf = mb;
    }

    const cb = m.queue.commandBuffer();
    try encode(cb, m, s, &.{.{ .cache = cache, .p0 = p0, .rows = tokens.len }}, .{
        .head0 = head0,
        .heads = heads,
        .embeds_src = b(emb_buf),
        .embeds_mask = if (mask_buf) |mb| b(mb) else null,
        .force_decode_attn = force_decode_attn,
    });
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("dory forwardWithEmbeds failed: {s}", .{msg});
        return error.GpuFailed;
    }
    @memcpy(out_logits, s.logits.slice(f32, out_logits.len));
    cache.len = p0 + tokens.len;
}
