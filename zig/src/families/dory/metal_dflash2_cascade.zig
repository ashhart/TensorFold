//! 2D 2DSD inner cascade (DFlash2 -> r1=1 -> r2 prefix reuse) for Dory Metal.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("metal_dflash2_config.zig");
const st = @import("metal_state.zig");
const fwd = @import("metal_run.zig");
const dp = @import("metal_dflash2_pipes.zig");
const ds = @import("metal_dflash2_state.zig");
const abs = @import("metal_dflash2_absorb.zig");
const blks = @import("metal_dflash2_blocks.zig");
const inter = @import("metal_dflash2_interleave.zig");
const parent = @import("metal_dflash2.zig");

const dr = lanes.drafter;
const Drafter = parent.Drafter;
const HoldBlock = ds.HoldBlock;
const blockWidth = ds.blockWidth;
const max_block = dp.max_block;
const b = fwd.b;
const bo = fwd.bo;
const sync = dp.sync;
const failed = dp.failed;

pub fn canCascade(d: *const Drafter, blocks: []const HoldBlock) bool {
    if (!d.cascade_enabled or d.target.config.loops < 2 or blocks.len == 0 or blocks.len > d.cascade_max_streams) return false;
    const tbe = d.target_be orelse return false;
    if (tbe.scratch.taps == null) return false;
    if (tbe.caches.count() > d.cascade_max_streams) return false;
    var max_depth: u32 = 0;
    for (blocks) |hb| {
        const s = hb.stream orelse return false;
        const cache = tbe.cacheFor(s) catch return false;
        if (cache.r1_out_count > 0 and cache.r1_out_start == cache.out_start) return false;
        // Shared rounds.
        if (cache.len < hb.anchor) return false;
        if (d.target.config.loops == 2 and d.cascade_r2_max_p0 > 0 and hb.anchor >= d.cascade_r2_max_p0) return false;
        if (hb.depth + 1 > st.window_rows or hb.anchor + hb.depth + 1 > cache.capacity) return false;
        if (hb.depth > max_depth) max_depth = hb.depth;
    }
    return max_depth >= d.cascade_min_depth;
}

/// 2D 2DSD inner cascade: accumulate up to `orig_depths[bi]` r1=1 verified tokens via `DFlash2 -> r1=1`, saving.
pub fn runCascade(d: *Drafter, blocks: []HoldBlock, orig_depths: []const u32, conc: bool) !void {
    const tbe = d.target_be orelse return;
    const tb = tbe.scratch.taps orelse return;
    try tbe.drainInFlight();

    const nb = blocks.len;
    const tap_bytes: usize = @as(usize, d.config.tap_count) * @as(usize, d.config.hidden) * 2;
    var caches: [dc.max_streams]*st.Cache = undefined;
    var saved_end: [dc.max_streams]u64 = undefined;
    var saved_from: [dc.max_streams]u64 = undefined;
    var base_p0: [dc.max_streams]usize = undefined;
    var drafts_buf: [dc.max_streams][max_block]u32 = undefined;
    var drafts_len: [dc.max_streams]usize = @splat(0);
    var exec_ids: [dc.max_streams][st.window_rows]u32 = undefined;
    var exec_len: [dc.max_streams]usize = @splat(0);
    var cur_tok: [dc.max_streams]u32 = undefined;
    var cur_draft: [dc.max_streams][max_block]u32 = undefined;
    var cur_draft_len: [dc.max_streams]usize = undefined;
    var done: [dc.max_streams]bool = @splat(false);
    var use_trim = false;
    var max_p0: usize = 0;
    for (blocks) |hb| max_p0 = @max(max_p0, @as(usize, @intCast(hb.anchor)));
    const eff_min_reuse: u32 = if (max_p0 >= 2048) d.cascade_min_reuse_long else d.cascade_min_reuse;
    const eff_early_stop: u32 = if (max_p0 >= 2048) d.cascade_early_stop_long else d.cascade_early_stop;

    for (0..nb) |bi| {
        const hb = blocks[bi];
        caches[bi] = try tbe.cacheFor(hb.stream.?);
        saved_end[bi] = hb.lane.end;
        saved_from[bi] = hb.lane.from;
        base_p0[bi] = @intCast(hb.anchor);
        cur_tok[bi] = hb.pending;
        const init_d: usize = hb.lane.held_len;
        @memcpy(cur_draft[bi][0..init_d], hb.lane.held[0..init_d]);
        cur_draft_len[bi] = init_d;
    }
    defer for (0..nb) |bi| {
        blocks[bi].lane.end = saved_end[bi];
        blocks[bi].lane.from = saved_from[bi];
    };

    var iter: u32 = 0;
    while (iter < d.cascade_max_inner) : (iter += 1) {
        var r1_segs: [dc.max_streams]fwd.Segment = undefined;
        var act_idx: [dc.max_streams]usize = undefined;
        var act_row_base: [dc.max_streams]usize = undefined;
        var act_p_start: [dc.max_streams]usize = undefined;
        var r1_ids: [st.batch_rows]u32 = undefined;
        var n_act: usize = 0;
        var total_r1: usize = 0;

        const max_r1 = @min(st.batch_rows, tbe.scratch.rows);
        for (0..nb) |bi| {
            if (done[bi]) continue;
            const max_exec: usize = @as(usize, orig_depths[bi]) + 1;
            if (exec_len[bi] >= max_exec or drafts_len[bi] >= orig_depths[bi]) {
                done[bi] = true;
                continue;
            }
            const rem_rows = max_exec - exec_len[bi];
            const nr = @min(rem_rows, 1 + cur_draft_len[bi]);
            if (total_r1 + nr > max_r1) break;
            const p_cur = base_p0[bi] + exec_len[bi];
            r1_segs[n_act] = .{
                .cache = caches[bi],
                .p0 = p_cur,
                .rows = nr,
                .r1_prefix_off = exec_len[bi],
                .r1_sync_end = if (iter == 0) base_p0[bi] else 0,
            };
            act_idx[n_act] = bi;
            act_row_base[n_act] = total_r1;
            act_p_start[n_act] = p_cur;
            r1_ids[total_r1] = cur_tok[bi];
            if (nr > 1) @memcpy(r1_ids[total_r1 + 1 ..][0 .. nr - 1], cur_draft[bi][0 .. nr - 1]);
            total_r1 += nr;
            n_act += 1;
        }
        if (n_act == 0) break;

        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            @memcpy(tbe.scratch.ids.slice(u32, total_r1), r1_ids[0..total_r1]);
            var rname: [28]u8 = undefined;
            d.target.queue.roundBegin(std.fmt.bufPrint(&rname, "dory_2dsd_r1_{d}", .{total_r1}) catch "dory_2dsd_r1");
            defer d.target.queue.roundEnd();
            const cb = d.target.queue.commandBuffer();
            try fwd.encode(cb, d.target, &tbe.scratch, r1_segs[0..n_act], .{
                .head0 = 0,
                .heads = total_r1,
                .argmax_dst = b(tbe.scratch.argmax_id),
                .taps_dst = b(tb),
                .tap_steps_override = d.config.r1_taps[0..d.config.tap_count],
                .loops_override = 1,
                .isolate_r1_out = true,
                .save_r1_prefix = d.cascade_reuse,
                .skip_logits = true,
            });
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| return failed(msg);
        }
        d.stat_r1_calls += 1;

        const picked = tbe.scratch.argmax_id.slice(u32, total_r1);
        var r1_absorbs: [dc.max_streams]dr.Absorb = undefined;
        var next_blocks: [dc.max_streams]HoldBlock = undefined;
        var next_bi: [dc.max_streams]usize = undefined;
        var valid_exec_act: [dc.max_streams]usize = undefined;
        var n_next: usize = 0;
        const last_iter = (iter + 1 == d.cascade_max_inner);

        for (0..n_act) |ai| {
            const bi = act_idx[ai];
            const nr = r1_segs[ai].rows;
            const rbase = act_row_base[ai];
            const target_d: usize = orig_depths[bi];
            const max_exec: usize = target_d + 1;

            var matched: usize = 0;
            while (matched < nr - 1) : (matched += 1) {
                const tok = picked[rbase + matched];
                if (tok >= d.config.vocab) return error.InvalidDoryToken;
                if (tok != cur_draft[bi][matched]) break;
            }
            const next_tok = picked[rbase + matched];
            if (next_tok >= d.config.vocab) return error.InvalidDoryToken;

            const valid_exec = matched + 1;
            valid_exec_act[ai] = valid_exec;
            exec_ids[bi][exec_len[bi]] = cur_tok[bi];
            if (matched > 0) @memcpy(exec_ids[bi][exec_len[bi] + 1 ..][0..matched], cur_draft[bi][0..matched]);
            exec_len[bi] += valid_exec;

            for (0..matched) |mi| {
                if (drafts_len[bi] < target_d) {
                    drafts_buf[bi][drafts_len[bi]] = cur_draft[bi][mi];
                    drafts_len[bi] += 1;
                }
            }
            if (drafts_len[bi] < target_d) {
                drafts_buf[bi][drafts_len[bi]] = next_tok;
                drafts_len[bi] += 1;
            }
            cur_tok[bi] = next_tok;

            if (drafts_len[bi] >= target_d or exec_len[bi] >= max_exec) {
                done[bi] = true;
            }
        }

        if (d.cascade_reuse and d.cascade_trim) {
            if (last_iter) {
                var all_ready = true;
                for (0..nb) |bi| {
                    if (exec_len[bi] < eff_min_reuse) {
                        all_ready = false;
                        break;
                    }
                }
                if (all_ready) {
                    use_trim = true;
                    break;
                }
            } else if (eff_early_stop > 0) {
                var all_early = true;
                for (0..nb) |bi| {
                    if (exec_len[bi] < eff_early_stop) {
                        all_early = false;
                        break;
                    }
                }
                if (all_early) {
                    use_trim = true;
                    break;
                }
            }
        }

        for (0..n_act) |ai| {
            const bi = act_idx[ai];
            if (done[bi]) continue;
            const target_d: usize = orig_depths[bi];
            const rbase = act_row_base[ai];
            const valid_exec = valid_exec_act[ai];
            const rem_drafts: u32 = @intCast(target_d - drafts_len[bi]);
            const next_d: u32 = if (last_iter) rem_drafts else @min(rem_drafts, d.cascade_k);
            r1_absorbs[n_next] = .{
                .stream = blocks[bi].stream.?,
                .features = .{
                    .buffer = @intFromPtr(tb.id),
                    .offset = rbase * tap_bytes,
                    .rows = @intCast(valid_exec),
                    .row_bytes = @intCast(tap_bytes),
                    .space = .device,
                    .dtype = .bf16,
                },
                .start = act_p_start[ai],
                .follow = &.{},
                .rows = null,
                .prompt = false,
                .propose = true,
            };
            next_blocks[n_next] = .{
                .stream = blocks[bi].stream,
                .lane = blocks[bi].lane,
                .pending = cur_tok[bi],
                .anchor = base_p0[bi] + exec_len[bi],
                .depth = next_d,
            };
            next_bi[n_next] = bi;
            n_next += 1;
        }

        if (n_next == 0) break;

        {
            const pool = mtl.objc.Pool.push();
            defer pool.pop();
            var rname: [28]u8 = undefined;
            d.target.queue.roundBegin(std.fmt.bufPrint(&rname, "dory_2dsd_df_{d}", .{n_next}) catch "dory_2dsd_df");
            defer d.target.queue.roundEnd();
            const cb = d.target.queue.commandBuffer();
            if (try inter.prepareAbsorbBatch(d, r1_absorbs[0..n_next])) |ab| {
                if (ab.n_segs > 0) {
                    const e = cb.compute(.concurrent);
                    var ended = false;
                    defer if (!ended) e.end();
                    try inter.encodeInterleavedAbsorbBlocks(d, e, &ab, next_blocks[0..n_next]);
                    e.end();
                    ended = true;
                } else {
                    const e = cb.compute(if (conc) .concurrent else .serial);
                    var ended = false;
                    defer if (!ended) e.end();
                    try blks.encodeBlocks(d, e, conc, next_blocks[0..n_next]);
                    e.end();
                    ended = true;
                }
            } else {
                const e = cb.compute(if (conc) .concurrent else .serial);
                var ended = false;
                defer if (!ended) e.end();
                const did_absorb = try abs.encodeAbsorbs(d, e, conc, r1_absorbs[0..n_next]);
                if (did_absorb) sync(e, conc);
                try blks.encodeBlocks(d, e, conc, next_blocks[0..n_next]);
                e.end();
                ended = true;
            }
            cb.commit();
            cb.wait();
            if (cb.failure()) |msg| return failed(msg);
        }
        d.stat_df_calls += 1;

        const slots_per_blk: usize = blockWidth(&d.config, next_blocks[0..n_next]) - 1;
        const seq = d.s.seq.slice(u32, n_next * slots_per_blk);
        for (0..n_next) |ni| {
            const bi = next_bi[ni];
            const nd: usize = next_blocks[ni].depth;
            const src = seq[ni * slots_per_blk ..][0..nd];
            for (src) |tok| {
                if (tok >= d.config.vocab) return error.DraftNonfinite;
            }
            if (last_iter) {
                const target_d: usize = orig_depths[bi];
                for (src) |tok| {
                    if (drafts_len[bi] < target_d) {
                        drafts_buf[bi][drafts_len[bi]] = tok;
                        drafts_len[bi] += 1;
                    }
                }
            } else {
                @memcpy(cur_draft[bi][0..nd], src);
                cur_draft_len[bi] = nd;
            }
        }
    }

    if (!use_trim and d.cascade_reuse and d.cascade_trim) {
        var all_done_ready = true;
        for (0..nb) |bi| {
            if (!done[bi] or exec_len[bi] < eff_min_reuse) {
                all_done_ready = false;
                break;
            }
        }
        if (all_done_ready) use_trim = true;
    }

    for (0..nb) |bi| {
        const target_d: usize = orig_depths[bi];
        if (use_trim and exec_len[bi] >= 1) {
            const held_n: usize = @min(exec_len[bi] - 1, target_d);
            if (held_n > 0) @memcpy(blocks[bi].lane.held[0..held_n], exec_ids[bi][1..][0..held_n]);
            blocks[bi].lane.held_len = @intCast(held_n);
        } else {
            while (drafts_len[bi] < target_d) {
                drafts_buf[bi][drafts_len[bi]] = cur_tok[bi];
                drafts_len[bi] += 1;
            }
            @memcpy(blocks[bi].lane.held[0..target_d], drafts_buf[bi][0..target_d]);
            blocks[bi].lane.held_len = orig_depths[bi];
        }
        caches[bi].r1_p0 = base_p0[bi];
        caches[bi].r1_len = exec_len[bi];
        if (exec_len[bi] > 0) @memcpy(caches[bi].r1_ids[0..exec_len[bi]], exec_ids[bi][0..exec_len[bi]]);
        d.stat_rounds += 1;
        d.stat_req_depth += orig_depths[bi];
        d.stat_r1_acc += exec_len[bi];
        if (exec_len[bi] == orig_depths[bi] + 1) d.stat_r1_full_exec += 1;
    }
    if (d.stats_enabled and d.stat_rounds % 20 == 0) {
        const rf: f64 = @floatFromInt(d.stat_rounds);
        std.log.info("dory 2DSD cascade stats: rounds={d} avg_req_depth={d:.2} avg_r1_exec={d:.2} full_exec={d}/{d} r1_calls/rd={d:.2} extra_df/rd={d:.2}", .{
            d.stat_rounds,
            @as(f64, @floatFromInt(d.stat_req_depth)) / rf,
            @as(f64, @floatFromInt(d.stat_r1_acc)) / rf,
            d.stat_r1_full_exec,
            d.stat_rounds,
            @as(f64, @floatFromInt(d.stat_r1_calls)) / rf,
            @as(f64, @floatFromInt(d.stat_df_calls)) / rf,
        });
    }
}
