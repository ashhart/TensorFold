//! Tally processing, commit synchronization, and teardown for CUDA SiOQ-DynaMoE.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const tp = @import("tp");
const env = @import("sys").environment;
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const dk = @import("dsv41_kernels");
const Config = @import("config.zig").Config;
const engram_rows = @import("engram_rows_linux.zig");
const main_mod = @import("sioq_dynamoe_cuda.zig");
const DynaMoE = main_mod.DynaMoE;
const types = @import("sioq_dynamoe_cuda_types.zig");
const cfg = @import("sioq_dynamoe_cuda_cfg.zig");
const upload = @import("sioq_dynamoe_cuda_upload.zig");
const c_io = types.c_io;
const linux_fadv = types.linux_fadv;
const O_RDONLY = types.O_RDONLY;
const SIOQ_ROT_NONE = types.SIOQ_ROT_NONE;
const STREAM_CHUNK = types.STREAM_CHUNK;
const HOST_ALLOC_PORTABLE = types.HOST_ALLOC_PORTABLE;
const CU_EVENT_DISABLE_TIMING = types.CU_EVENT_DISABLE_TIMING;
const MAX_LAYERS = types.MAX_LAYERS;
const STAGING_SLOTS = types.STAGING_SLOTS;
const MAX_WORKERS = types.MAX_WORKERS;
const MIN_LAYER_FLOOR = types.MIN_LAYER_FLOOR;
const GRACE_STEPS = types.GRACE_STEPS;
const Q_CAP = types.Q_CAP;
const Q_MASK = types.Q_MASK;
const INVALID_SLOT = types.INVALID_SLOT;
const OFF_W1P = types.OFF_W1P;
const OFF_W1S = types.OFF_W1S;
const OFF_W3P = types.OFF_W3P;
const OFF_W3S = types.OFF_W3S;
const OFF_W2P = types.OFF_W2P;
const OFF_W2S = types.OFF_W2S;
const OFF_W2S_REL = types.OFF_W2S_REL;
const SLOT_BYTES = types.SLOT_BYTES;
const Mode = types.Mode;
const CommitMode = types.CommitMode;
const LayerCold = types.LayerCold;
const DescEntry = types.DescEntry;
const HiLayerFile = types.HiLayerFile;
const PoolSlot = types.PoolSlot;
const StagingEntry = types.StagingEntry;
const SwapJob = types.SwapJob;
const SpinLock = types.SpinLock;
const HotExpertPtrs = dk.release.sioq.HotExpertPtrs;
const CptExpertMeta = dk.release.sioq.CptExpertMeta;
const CPT_EXPERT_ELIDED_OFF = dk.release.sioq.CPT_EXPERT_ELIDED_OFF;
const DispatchArgs = upload.DispatchArgs;
const PreElidePlan = upload.PreElidePlan;
const quiet = builtin.is_test;

pub fn discardTally(dm: *DynaMoE, stream: cuda.Stream) void {
    if (!dm.has_hi or dm.hot_pool == null or dm.d_tally == null) return;
    const tally_bytes = @as(usize, dm.num_layers) * dm.ep_len * @sizeOf(u32);
    _ = dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle);
}

/// Called between forward steps (outside CUDA graph capture): commits completed swaps and schedules promotions.
pub fn stepAndCommit(dm: *DynaMoE, stream: cuda.Stream, is_prefill: bool) void {
    if (!dm.has_hi or dm.hot_pool == null or dm.d_tally == null) return;
    const can_adapt = (dm.mode == .adaptive and !dm.freeze);
    if (!can_adapt and !dm.stats_verbose) return;

    // 1. Commit completed background DMA staging jobs
    if (dm.mode == .adaptive) dm.commitDoneJobs(stream);

    // P14 (exllamav3 #764): gate prefill bursts out of decode promotion tallies unless opt-in prefill_tally is
    const n_total = @as(usize, dm.num_layers) * dm.ep_len;
    const tally_bytes = n_total * @sizeOf(u32);
    if (is_prefill and !dm.prefill_tally) {
        _ = dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle);
        return;
    }

    dm.steps_accum +|= 1;
    if (is_prefill) dm.accum_any_prefill = true;

    // 2. Sample GPU routing tally (~60 KiB async D2H)
    if (!dm.async_tally) {
        if (dm.d.api.cuMemcpyDtoHAsync_v2(dm.h_tally[0].ptr, dm.d_tally.?.ptr, tally_bytes, stream.handle) != cuda.abi.success) return;
        if (dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle) != cuda.abi.success) {
            _ = dm.d.api.cuStreamSynchronize(stream.handle);
            return;
        }
        if (dm.d.api.cuStreamSynchronize(stream.handle) != cuda.abi.success) return;
        const steps = dm.steps_accum;
        const sample_prefill = dm.accum_any_prefill;
        dm.steps_accum = 0;
        dm.accum_any_prefill = false;
        dm.processTallySample(stream, dm.h_tally[0], sample_prefill, steps, can_adapt);
        return;
    }

    // TF_DSV41_DYNAMOE_ASYNC_TALLY=1: 1-step-lagged double-buffered async tally with non-blocking cuEventQuery.
    const cur: usize = dm.tally_cur;
    const prev: usize = dm.tally_cur ^ 1;
    const need_prefill_sync = is_prefill and dm.commit_mode == .prefill_sync;
    const ev_cur = dm.tally_ev[cur] orelse return;

    if (dm.tally_pending[cur]) {
        const ready = if (need_prefill_sync)
            dm.d.api.cuEventSynchronize(ev_cur) == cuda.abi.success
        else
            dm.d.api.cuEventQuery(ev_cur) == cuda.abi.success;
        if (!ready) return; // Both host buffers still in flight; leave d_tally & steps_accum accumulating cleanly.
        dm.tally_pending[cur] = false;
        dm.processTallySample(stream, dm.h_tally[cur], dm.tally_is_prefill[cur], dm.tally_steps[cur], can_adapt);
    }

    if (dm.d.api.cuMemcpyDtoHAsync_v2(dm.h_tally[cur].ptr, dm.d_tally.?.ptr, tally_bytes, stream.handle) != cuda.abi.success) return;
    // Mark cur in-flight immediately after cuMemcpyDtoHAsync_v2 succeeds so no untracked DMA can remain.
    dm.tally_pending[cur] = true;
    dm.tally_is_prefill[cur] = dm.accum_any_prefill;
    dm.tally_steps[cur] = dm.steps_accum;
    dm.steps_accum = 0;
    dm.accum_any_prefill = false;

    if (dm.d.api.cuMemsetD8Async(dm.d_tally.?.ptr, 0, tally_bytes, stream.handle) != cuda.abi.success) {
        // D2H into h_tally[cur] is already queued; drain synchronously so no untracked DMA remains in flight.
        _ = dm.d.api.cuStreamSynchronize(stream.handle);
        dm.tally_pending[cur] = false;
        return;
    }
    if (dm.d.api.cuEventRecord(ev_cur, stream.handle) != cuda.abi.success) {
        // D2H + memset are already queued; drain synchronously before returning so h_tally[cur] is not left untracked.
        _ = dm.d.api.cuStreamSynchronize(stream.handle);
        dm.tally_pending[cur] = false;
        return;
    }
    dm.tally_cur ^= 1;

    if (need_prefill_sync) {
        // Sync ev_cur FIRST, then drain prev BEFORE cur so chronological EWMA / hit_streak order is never inverted.
        if (dm.d.api.cuEventSynchronize(ev_cur) == cuda.abi.success) {
            if (dm.tally_pending[prev]) {
                if (dm.tally_ev[prev]) |ev_prev| {
                    _ = dm.d.api.cuEventSynchronize(ev_prev);
                }
                dm.tally_pending[prev] = false;
                dm.processTallySample(stream, dm.h_tally[prev], dm.tally_is_prefill[prev], dm.tally_steps[prev], can_adapt);
            }
            if (dm.tally_pending[cur]) {
                dm.tally_pending[cur] = false;
                dm.processTallySample(stream, dm.h_tally[cur], dm.tally_is_prefill[cur], dm.tally_steps[cur], can_adapt);
            }
        }
        return;
    }

    if (dm.tally_pending[prev]) {
        if (dm.tally_ev[prev]) |ev_prev| {
            if (dm.d.api.cuEventQuery(ev_prev) == cuda.abi.success) {
                dm.tally_pending[prev] = false;
                dm.processTallySample(stream, dm.h_tally[prev], dm.tally_is_prefill[prev], dm.tally_steps[prev], can_adapt);
            }
        }
    }
}

pub fn processTallySample(dm: *DynaMoE, stream: cuda.Stream, sample: []const u32, is_prefill: bool, steps_in_sample: u32, can_adapt: bool) void {
    const span: u32 = @max(steps_in_sample, 1);
    dm.step += span;

    var step_routed: u64 = 0;
    for (sample) |cnt| step_routed += cnt;
    const denom_tok: u64 = @max(@as(u64, 1), @as(u64, dm.num_layers) * dm.topk * span);
    const est_chunk_tokens: u64 = (step_routed * dm.world) / denom_tok;
    const burst_thresh: u32 = @intCast(@max(@as(u64, 8), est_chunk_tokens / 64));

    const now_ns: u64 = if (dm.lru_cfg.step_clock_only) 0 else lru.monotonicNs();
    const decay: f32 = if (span == 1) 0.96 else std.math.pow(f32, 0.96, @floatFromInt(span));
    const inv_span: f32 = 1.0 / @as(f32, @floatFromInt(span));
    const Cand = struct { layer: u16, local_slot: u16, score: f32 };
    var top_cands: [64]Cand = undefined;
    const step_prom_cap: usize = if (is_prefill) @min(dm.max_prom_per_step, 8) else dm.max_prom_per_step;
    const max_cands = @min(top_cands.len, step_prom_cap);
    var n_cands: usize = 0;

    for (0..dm.num_layers) |li| {
        const base = li * dm.ep_len;
        const psi = dm.layer_psi[li];
        for (0..dm.ep_len) |loc| {
            const idx = base + loc;
            const cnt = sample[idx];
            const cnt_per_step: f32 = @as(f32, @floatFromInt(cnt)) * inv_span;
            const damped: f32 = if (cnt == 0)
                0.0
            else if (is_prefill and cnt_per_step > 4.0)
                2.0 + @sqrt(cnt_per_step)
            else
                cnt_per_step;
            dm.ewma[idx] = dm.ewma[idx] * decay + damped;

            if (cnt > 0) {
                dm.total_routed += cnt;
                dm.layer_routed[li] += cnt;
                if (dm.step <= 64) {
                    dm.first64_routed += cnt;
                    dm.first64_layer_routed[li] += cnt;
                }
                const slot = dm.expert_to_slot[idx];
                if (slot != INVALID_SLOT) {
                    dm.total_hits += cnt;
                    dm.layer_hits[li] += cnt;
                    if (dm.step <= 64) {
                        dm.first64_hits += cnt;
                        dm.first64_layer_hits[li] += cnt;
                    }
                    dm.slots[slot].last_touch_step = dm.step;
                    dm.slots[slot].last_touch_ns = now_ns;
                    dm.hit_streak[idx] = 0;
                } else if (can_adapt and !dm.inflight[idx]) {
                    dm.hit_streak[idx] +|= 1;
                    const prefill_burst = is_prefill and dm.prefill_tally and (cnt / span) >= burst_thresh;
                    if (dm.hit_streak[idx] >= 2 or prefill_burst) {
                        const sc = dm.ewma[idx] * psi * dm.sens_score[idx];
                        if (n_cands < max_cands) {
                            top_cands[n_cands] = .{ .layer = @intCast(li), .local_slot = @intCast(loc), .score = sc };
                            n_cands += 1;
                        } else {
                            var min_i: usize = 0;
                            for (1..max_cands) |ci| if (top_cands[ci].score < top_cands[min_i].score) {
                                min_i = ci;
                            };
                            if (sc > top_cands[min_i].score) {
                                top_cands[min_i] = .{ .layer = @intCast(li), .local_slot = @intCast(loc), .score = sc };
                            }
                        }
                    }
                }
            }
        }
    }

    if (!dm.logged_step64 and dm.step >= 64 and dm.first64_routed > 0) {
        dm.logged_step64 = true;
        dm.logHitStats("first64", dm.first64_hits, dm.first64_routed, &dm.first64_layer_hits, &dm.first64_layer_routed);
    } else if (dm.stats_verbose and (dm.step & 255) == 0 and dm.total_routed > 0) {
        dm.logHitStats("steady", dm.total_hits, dm.total_routed, &dm.layer_hits, &dm.layer_routed);
    }

    if (!can_adapt) return;

    if (dm.proto_bank) |*pb| {
        if (dm.has_prompt_sketch and (is_prefill or (dm.step & 31) == 0)) {
            _ = pb.updateFromScores(&dm.last_prompt_sketch, dm.ewma, dm.ewma, null, now_ns);
        }
    }

    // 3. Schedule cold->hot promotions strictly inside the non-pinned adaptive ring (30% by default)
    var scheduled: usize = 0;
    for (top_cands[0..n_cands]) |cand| {
        if (scheduled >= step_prom_cap or dm.freeStagingCount() == 0) break;
        var victim: u32 = INVALID_SLOT;
        var victim_score: f32 = std.math.inf(f32);
        var victim_stale: bool = false;
        for (0..dm.total_slots) |si| {
            const s = dm.slots[si];
            if (!s.in_use or s.pinned or s.kind != dm.slab_layout.staging_kind or s.pin_until_step > dm.step or s.last_touch_step == dm.step) continue;
            if (dm.layer_hot_count[s.layer] <= MIN_LAYER_FLOOR) continue;
            const vidx = @as(usize, s.layer) * dm.ep_len + s.local_slot;
            const idle_steps = dm.step -| s.last_touch_step;
            const idle_ns = now_ns -| s.last_touch_ns;
            const stale = lru.isStale(idle_steps, idle_ns, dm.lru_cfg);
            const mult = lru.staleMult(idle_steps, idle_ns, dm.lru_cfg);
            const sc = dm.ewma[vidx] * dm.layer_psi[s.layer] * dm.sens_score[vidx] * mult;
            if (sc < victim_score) {
                victim_score = sc;
                victim = @intCast(si);
                victim_stale = stale;
            }
        }
        if (victim == INVALID_SLOT) break;
        if (!victim_stale and cand.score <= victim_score * 1.50) continue;
        if (victim_stale) dm.soft_lru_evictions += 1;

        const st_ent = dm.popFreeStaging();
        dm.slots[victim].pin_until_step = dm.step + GRACE_STEPS;
        dm.inflight[@as(usize, cand.layer) * dm.ep_len + cand.local_slot] = true;

        dm.q_lock.lock();
        if (((dm.req_tail -% dm.req_head) < Q_CAP)) {
            dm.req_q[dm.req_tail & Q_MASK] = .{
                .layer = cand.layer,
                .local_slot = cand.local_slot,
                .staging_slot = st_ent.slot,
                .victim_slot = victim,
                .kind = dm.slab_layout.staging_kind,
                .wait_ev = st_ent.wait_ev,
            };
            dm.req_tail += 1;
            scheduled += 1;
        } else {
            dm.inflight[@as(usize, cand.layer) * dm.ep_len + cand.local_slot] = false;
            dm.pushFrontFreeStaging(st_ent);
        }
        dm.q_lock.unlock();
    }

    // COMMIT=prefill_sync: drain prefill burst synchronously before decode token 0
    if (is_prefill and dm.commit_mode == .prefill_sync and scheduled > 0) {
        var waited: usize = 0;
        while (waited < 4000) : (waited += 1) {
            dm.commitDoneJobs(stream);
            dm.q_lock.lock();
            const empty = (dm.req_head == dm.req_tail) and (dm.done_head == dm.done_tail);
            dm.q_lock.unlock();
            if (empty) {
                var any_inflight = false;
                for (dm.inflight) |inf| if (inf) {
                    any_inflight = true;
                    break;
                };
                if (!any_inflight) break;
            }
            _ = c_io.usleep(250);
        }
        dm.commitDoneJobs(stream);
        _ = dm.d.api.cuStreamSynchronize(stream.handle);
    }
}

pub fn logHitStats(
    dm: *const DynaMoE,
    tag: []const u8,
    hits: u64,
    routed: u64,
    l_hits: *const [MAX_LAYERS]u64,
    l_routed: *const [MAX_LAYERS]u64,
) void {
    if (routed == 0) return;
    const pct = 100.0 * @as(f64, @floatFromInt(hits)) / @as(f64, @floatFromInt(routed));
    var min_p: f64 = 100.0;
    var max_p: f64 = 0.0;
    var min_l: u32 = 0;
    var max_l: u32 = 0;
    for (0..dm.num_layers) |li| {
        if (l_routed[li] == 0) continue;
        const lp = 100.0 * @as(f64, @floatFromInt(l_hits[li])) / @as(f64, @floatFromInt(l_routed[li]));
        if (lp < min_p) {
            min_p = lp;
            min_l = @intCast(li);
        }
        if (lp > max_p) {
            max_p = lp;
            max_l = @intCast(li);
        }
    }
    std.log.info(
        "dsv41 cuda sioq-dynamoe [{s}] step={d} hot_hit={d:.1}% ({d}/{d}) per_layer=[L{d}:{d:.1}%..L{d}:{d:.1}%] prom={d} evict={d} soft_lru={d} err={d}",
        .{ tag, dm.step, pct, hits, routed, min_l, min_p, max_l, max_p, dm.promotions, dm.evictions, dm.soft_lru_evictions, dm.pread_errors },
    );
}

pub fn deinit(dm: *DynaMoE) void {
    dm.stop_flag.store(true, .release);
    for (&dm.workers) |*w| {
        if (w.*) |t| {
            t.join();
            w.* = null;
        }
    }
    if (dm.first64_routed > 0 and !dm.logged_step64) {
        dm.logHitStats("first64", dm.first64_hits, dm.first64_routed, &dm.first64_layer_hits, &dm.first64_layer_routed);
    }
    if (dm.total_routed > 0) {
        dm.logHitStats("summary", dm.total_hits, dm.total_routed, &dm.layer_hits, &dm.layer_routed);
    }
    for (&dm.ev_pool) |*ev| {
        if (ev.*) |e| {
            _ = dm.d.api.cuEventDestroy_v2(e);
            ev.* = null;
        }
    }
    for (&dm.copy_streams) |*cs| {
        if (cs.*) |*s| {
            s.deinit();
            cs.* = null;
        }
    }
    for (&dm.bounce_raws) |*br| {
        if (br.*) |p| {
            _ = dm.d.api.cuMemFreeHost(p);
            br.* = null;
        }
    }
    for (0..2) |bi| {
        if (dm.tally_pending[bi]) {
            if (dm.tally_ev[bi]) |ev| _ = dm.d.api.cuEventSynchronize(ev);
            dm.tally_pending[bi] = false;
        }
        if (dm.tally_ev[bi]) |ev| {
            _ = dm.d.api.cuEventDestroy_v2(ev);
            dm.tally_ev[bi] = null;
        }
        if (dm.h_tally_raw[bi]) |p| {
            _ = dm.d.api.cuMemFreeHost(p);
            dm.h_tally_raw[bi] = null;
        }
    }
    if (dm.h_hot_tables_raw != null) _ = dm.d.api.cuMemFreeHost(dm.h_hot_tables_raw);
    if (dm.d_tally) |*dt| dt.free();
    for (&dm.d_hot_tables) |*t| if (t.*) |*b| b.free();
    if (dm.hot_pool) |*hp| hp.free();
    for (&dm.hi_files) |*hf| if (hf.fd >= 0) {
        _ = c_io.close(hf.fd);
        hf.fd = -1;
    };
    if (dm.proto_bank) |*pb| pb.deinit();
    if (dm.slots.len > 0) dm.gpa.free(dm.slots);
    if (dm.expert_to_slot.len > 0) dm.gpa.free(dm.expert_to_slot);
    if (dm.sens_score.len > 0) dm.gpa.free(dm.sens_score);
    if (dm.ewma.len > 0) dm.gpa.free(dm.ewma);
    if (dm.hit_streak.len > 0) dm.gpa.free(dm.hit_streak);
    if (dm.inflight.len > 0) dm.gpa.free(dm.inflight);
    for (dm.mtp_layers) |*l| l.buf.free();
    if (dm.mtp_layers.len > 0) dm.gpa.free(dm.mtp_layers);
    for (dm.layers) |*l| l.buf.free();
    dm.gpa.free(dm.layers);
    dm.gpa.destroy(dm);
}
