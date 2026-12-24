//! Tally commit, residency updates, and teardown for Metal SiOQ-DynaMoE.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ks = @import("kernel_sources");
const env = @import("sys").environment;
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const host = @import("dsv41");
const sioq_math = host.sioq_v098_math;
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");
const e8m0_lut = @import("e8m0_lut.zig");
const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

const main_mod = @import("sioq_dynamoe.zig");
const DynaMoE = main_mod.DynaMoE;
const meta = @import("sioq_dynamoe_meta.zig");
const cfg = @import("sioq_dynamoe_cfg.zig");
const posix_c = meta.posix_c;
const O_RDONLY = meta.O_RDONLY;
const O_WRONLY_CREAT_TRUNC = meta.O_WRONLY_CREAT_TRUNC;
const F_NOCACHE = meta.F_NOCACHE;
const SEEK_END = meta.SEEK_END;
const SIOQ_ROT_NONE = meta.SIOQ_ROT_NONE;
const SIOQ_ROT_H128 = meta.SIOQ_ROT_H128;
const MAX_LAYERS = meta.MAX_LAYERS;
const MAX_EXPERTS = meta.MAX_EXPERTS;
const STAGING_SLOTS = meta.STAGING_SLOTS;
const MIN_LAYER_FLOOR = meta.MIN_LAYER_FLOOR;
const GRACE_STEPS = meta.GRACE_STEPS;
const Q_CAP = meta.Q_CAP;
const Q_MASK = meta.Q_MASK;
const OFF_W1P = meta.OFF_W1P;
const OFF_W1S = meta.OFF_W1S;
const OFF_W3P = meta.OFF_W3P;
const OFF_W3S = meta.OFF_W3S;
const OFF_W2P = meta.OFF_W2P;
const OFF_W2S = meta.OFF_W2S;
const OFF_W2S_REL = meta.OFF_W2S_REL;
const SLOT_BYTES = meta.SLOT_BYTES;
const Mode = meta.Mode;
const CommitMode = meta.CommitMode;
const MixedExpertMeta = meta.MixedExpertMeta;
const TensorView = meta.TensorView;
const LayerViews = meta.LayerViews;
const FwhtArgs = meta.FwhtArgs;
const UpArgs = meta.UpArgs;
const DownArgs = meta.DownArgs;
const TallyArgs = meta.TallyArgs;
const CombInvFwhtArgs = meta.CombInvFwhtArgs;
const InvFwhtYrArgs = meta.InvFwhtYrArgs;
const SpinLock = meta.SpinLock;
const ColdShard = meta.ColdShard;
const HiLayerFile = meta.HiLayerFile;
const PoolSlot = meta.PoolSlot;
const SwapJob = meta.SwapJob;
const INVALID_SLOT = meta.INVALID_SLOT;

pub fn commitDoneJobs(dm: *DynaMoE, model_layers: []const weights_mod.Layer) void {
    while (true) {
        var job: SwapJob = undefined;
        var has = false;
        dm.q_lock.lock();
        if (dm.done_head != dm.done_tail) {
            job = dm.done_q[dm.done_head & Q_MASK];
            dm.done_head += 1;
            has = true;
        }
        dm.q_lock.unlock();
        if (!has) break;

        const idx = @as(usize, job.layer) * dm.num_experts + job.expert;
        dm.inflight[idx] = false;

        if (!job.ok) {
            dm.pread_errors += 1;
            if (dm.free_staging_len < STAGING_SLOTS) {
                dm.free_staging[dm.free_staging_len] = job.staging_slot;
                dm.free_staging_len += 1;
            }
            continue;
        }

        // Check INVALID_SLOT BEFORE evicting victim_slot so duplicate completions never leak a slot.
        if (dm.expert_to_slot[idx] != INVALID_SLOT) {
            if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
                dm.slots[job.victim_slot].pin_until_step = dm.step;
            }
            if (dm.free_staging_len < STAGING_SLOTS) {
                dm.free_staging[dm.free_staging_len] = job.staging_slot;
                dm.free_staging_len += 1;
            }
            continue;
        }

        // Demote victim slot (if any) back to cold POP25 and recycle its slot as staging
        if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
            const vs = dm.slots[job.victim_slot];
            const vidx = @as(usize, vs.layer) * dm.num_experts + vs.expert;
            if (dm.expert_to_slot[vidx] == job.victim_slot) {
                dm.expert_to_slot[vidx] = INVALID_SLOT;
                if (dm.layer_hot_count[vs.layer] > 0) dm.layer_hot_count[vs.layer] -= 1;
                const vtbl = model_layers[vs.layer].table.slice(ExpertPtrs, dm.num_experts);
                vtbl[vs.expert] = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 };
                dm.evictions += 1;
            }
            dm.slots[job.victim_slot].in_use = false;
            if (dm.free_staging_len < STAGING_SLOTS) {
                dm.free_staging[dm.free_staging_len] = job.victim_slot;
                dm.free_staging_len += 1;
            }
        }

        // Promote new expert in `job.staging_slot` -> live active hot slot
        dm.slots[job.staging_slot] = .{
            .in_use = true,
            .pinned = false,
            .kind = job.kind,
            .layer = job.layer,
            .expert = job.expert,
            .last_touch_step = dm.step,
            .last_touch_ns = if (dm.lru_cfg.step_clock_only) 0 else lru.monotonicNs(),
            .pin_until_step = dm.step + GRACE_STEPS,
        };
        dm.expert_to_slot[idx] = job.staging_slot;
        dm.layer_hot_count[job.layer] += 1;
        const ntbl = model_layers[job.layer].table.slice(ExpertPtrs, dm.num_experts);
        ntbl[job.expert] = if (job.has_ptrs) job.ptrs else meta.slotPtrsFor(dm.hot_pool_gpu_addr, dm.slab_layout, job.staging_slot, job.kind, dm.use_e8m0_lut);
        dm.promotions += 1;
    }
}

/// Called strictly AFTER `cb.wait()` (zero GPU in-flight access to `model_layers[L].table`). Commits completed async
pub fn stepAndCommit(dm: *DynaMoE, model_layers: []const weights_mod.Layer, is_prefill: bool) void {
    const can_adapt = (dm.has_hi and dm.mode == .adaptive and dm.hot_pool != null and !dm.freeze);
    const want_stats = (dm.has_hi and dm.stats_verbose) or dm.dump_tally_path != null;
    if (!can_adapt and !want_stats) return;

    // 1. Always commit completed background pread jobs into live GPU ExpertPtrs tables
    if (dm.has_hi and dm.mode == .adaptive and dm.hot_pool != null) {
        dm.commitDoneJobs(model_layers);
    }

    // P14 (exllamav3 #764 / ds41-gufo E105): isolate prefill bursts from decode EWMA/streak/eviction tallies by
    const n_total: usize = @as(usize, dm.num_layers) * dm.num_experts;
    const tally: []u32 = @alignCast(std.mem.bytesAsSlice(u32, dm.tally_buf.contents()[0 .. n_total * 4]));
    if (is_prefill and !dm.prefill_promote) {
        if (dm.dump_tally_path != null and dm.expert_routed_total.len > 0) {
            for (0..n_total) |idx| {
                dm.expert_routed_total[idx] += tally[idx];
                tally[idx] = 0;
            }
        } else {
            @memset(tally, 0);
        }
        return;
    }

    dm.step += 1;

    // 2. Read & reset GPU routing tally, update EWMA + step-clock Soft-LRU touch, pick cold candidates
    const now_ns: u64 = if (dm.lru_cfg.step_clock_only) 0 else lru.monotonicNs();
    const decay: f32 = 0.96;

    var step_routed: u64 = 0;
    for (tally) |cnt| step_routed += cnt;
    const denom_tok: u64 = @max(@as(u64, 1), @as(u64, dm.num_layers) * dm.topk);
    const est_chunk_tokens: u64 = step_routed / denom_tok;
    const burst_thresh: u32 = @intCast(@max(@as(u64, 8), est_chunk_tokens / 64));

    const Cand = struct { layer: u16, expert: u16, score: f32 };
    var top_cands: [64]Cand = undefined;
    const step_prom_cap: usize = if (is_prefill) @min(dm.max_prom_per_step, 8) else dm.max_prom_per_step;
    const max_cands = @min(top_cands.len, step_prom_cap);
    var n_cands: usize = 0;

    for (0..dm.num_layers) |li| {
        const base = li * dm.num_experts;
        const psi = dm.layer_psi[li];
        for (0..dm.num_experts) |ei| {
            const idx = base + ei;
            const cnt = tally[idx];
            tally[idx] = 0;
            if (dm.expert_routed_total.len > 0) dm.expert_routed_total[idx] += cnt;
            if (dm.ewma.len > 0) {
                const damped: f32 = if (cnt == 0)
                    0.0
                else if (is_prefill and cnt > 4)
                    2.0 + @sqrt(@as(f32, @floatFromInt(cnt)))
                else
                    @as(f32, @floatFromInt(cnt));
                dm.ewma[idx] = dm.ewma[idx] * decay + damped;
            }

            if (cnt > 0) {
                dm.total_routed += cnt;
                dm.layer_routed[li] += cnt;
                if (dm.step <= 64) {
                    dm.first64_routed += cnt;
                    dm.first64_layer_routed[li] += cnt;
                }
                const slot = if (dm.expert_to_slot.len > 0) dm.expert_to_slot[idx] else INVALID_SLOT;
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
                    const prefill_burst = is_prefill and cnt >= burst_thresh;
                    // 2-hit filter suppresses 1-off decode noise; prefill burst bypasses only for high-tally experts
                    if (dm.hit_streak[idx] >= 2 or prefill_burst) {
                        const sc = dm.ewma[idx] * psi * dm.sens_score[idx];
                        if (n_cands < max_cands) {
                            top_cands[n_cands] = .{ .layer = @intCast(li), .expert = @intCast(ei), .score = sc };
                            n_cands += 1;
                        } else {
                            var min_i: usize = 0;
                            for (1..max_cands) |ci| if (top_cands[ci].score < top_cands[min_i].score) {
                                min_i = ci;
                            };
                            if (sc > top_cands[min_i].score) {
                                top_cands[min_i] = .{ .layer = @intCast(li), .expert = @intCast(ei), .score = sc };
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

    // Update SIQPROF2 domain prototype bank with live EWMA distribution
    if (dm.proto_bank) |*pb| {
        if (dm.has_prompt_sketch and (is_prefill or (dm.step & 31) == 0)) {
            _ = pb.updateFromScores(&dm.last_prompt_sketch, dm.ewma, dm.ewma, null, now_ns);
        }
    }

    // 3. Schedule promotions strictly inside non-pinned adaptive ring (30% by default) with 1.5x hysteresis &
    var scheduled: usize = 0;
    for (top_cands[0..n_cands]) |cand| {
        if (scheduled >= step_prom_cap or dm.free_staging_len == 0) break;
        var best_victim: u32 = INVALID_SLOT;
        var best_vscore: f32 = std.math.inf(f32);
        var best_stale: bool = false;
        for (0..dm.total_slots) |si| {
            const s = dm.slots[si];
            if (!s.in_use or s.pinned or s.kind != dm.slab_layout.staging_kind or dm.step < s.pin_until_step or s.last_touch_step == dm.step) continue;
            if (dm.layer_hot_count[s.layer] <= MIN_LAYER_FLOOR) continue;
            const vidx = @as(usize, s.layer) * dm.num_experts + s.expert;
            const idle_steps = dm.step -| s.last_touch_step;
            const idle_ns = now_ns -| s.last_touch_ns;
            const stale = lru.isStale(idle_steps, idle_ns, dm.lru_cfg);
            const mult = lru.staleMult(idle_steps, idle_ns, dm.lru_cfg);
            const vsc = dm.ewma[vidx] * dm.layer_psi[s.layer] * dm.sens_score[vidx] * mult;
            if (vsc < best_vscore) {
                best_vscore = vsc;
                best_victim = @intCast(si);
                best_stale = stale;
            }
        }
        if (best_victim == INVALID_SLOT) break;
        if (!best_stale and cand.score < best_vscore * 1.5) continue;
        if (best_stale) dm.soft_lru_evictions += 1;

        const st_slot = dm.free_staging[dm.free_staging_len - 1];
        dm.free_staging_len -= 1;
        const cidx = @as(usize, cand.layer) * dm.num_experts + cand.expert;
        dm.inflight[cidx] = true;
        dm.slots[best_victim].pin_until_step = dm.step + GRACE_STEPS;

        dm.q_lock.lock();
        if (((dm.req_tail -% dm.req_head) < Q_CAP)) {
            dm.req_q[dm.req_tail & Q_MASK] = .{
                .layer = cand.layer,
                .expert = cand.expert,
                .staging_slot = st_slot,
                .victim_slot = best_victim,
                .kind = dm.slab_layout.staging_kind,
            };
            dm.req_tail += 1;
            scheduled += 1;
        } else {
            dm.inflight[cidx] = false;
            dm.free_staging[dm.free_staging_len] = st_slot;
            dm.free_staging_len += 1;
        }
        dm.q_lock.unlock();
    }

    // COMMIT=prefill_sync: drain prefill burst synchronously before decode token 0
    if (is_prefill and dm.commit_mode == .prefill_sync and scheduled > 0) {
        var waited: usize = 0;
        while (waited < 4000) : (waited += 1) {
            dm.commitDoneJobs(model_layers);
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
            _ = posix_c.usleep(250);
        }
        dm.commitDoneJobs(model_layers);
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
        "dsv41 metal sioq-dynamoe [{s}] step={d} hot_hit={d:.1}% ({d}/{d}) per_layer=[L{d}:{d:.1}%..L{d}:{d:.1}%] prom={d} evict={d} soft_lru={d} proto_hits={d} proto_preloads={d} err={d}",
        .{ tag, dm.step, pct, hits, routed, min_l, min_p, max_l, max_p, dm.promotions, dm.evictions, dm.soft_lru_evictions, dm.proto_switch_hits, dm.proto_preloads, dm.pread_errors },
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
    if (dm.dump_tally_path) |dp| {
        if (dm.expert_routed_total.len > 0) {
            const fd = posix_c.open(dp.ptr, O_WRONLY_CREAT_TRUNC, @as(c_uint, 0o644));
            if (fd >= 0) {
                const raw = std.mem.sliceAsBytes(dm.expert_routed_total);
                var off: usize = 0;
                while (off < raw.len) {
                    const nw = posix_c.write(fd, raw.ptr + off, raw.len - off);
                    if (nw <= 0) break;
                    off += @intCast(nw);
                }
                _ = posix_c.close(fd);
                std.log.info("dsv41 metal sioq-dynamoe: dumped {d} bytes router tallies to {s}", .{ off, dp });
            }
        }
        dm.a.free(dp);
        dm.dump_tally_path = null;
    }
    if (dm.expert_routed_total.len > 0) dm.a.free(dm.expert_routed_total);
    if (dm.proto_bank) |*pb| pb.deinit();
    for (&dm.hi_files) |*hf| {
        if (hf.fd >= 0) {
            _ = posix_c.close(hf.fd);
            hf.fd = -1;
        }
    }
    if (dm.hot_pool) |hp| hp.deinit();
    for (dm.overflow_scale_bufs.items) |ob| ob.deinit();
    dm.overflow_scale_bufs.deinit(dm.a);
    if (dm.slots.len > 0) dm.a.free(dm.slots);
    if (dm.expert_to_slot.len > 0) dm.a.free(dm.expert_to_slot);
    if (dm.sens_score.len > 0) dm.a.free(dm.sens_score);
    if (dm.ewma.len > 0) dm.a.free(dm.ewma);
    if (dm.hit_streak.len > 0) dm.a.free(dm.hit_streak);
    if (dm.inflight.len > 0) dm.a.free(dm.inflight);
    dm.p_tally.deinit();
    if (dm.p_down_dec_s32_f16) |p| p.deinit();
    if (dm.p_down_dec_s32) |p| p.deinit();
    if (dm.p_down_nax_h64) |p| p.deinit();
    if (dm.p_down_nax128_i8) |p| p.deinit();
    if (dm.p_down_nax64) |p| p.deinit();
    if (dm.p_down_nax) |p| p.deinit();
    dm.p_down_mma.deinit();
    dm.p_down.deinit();
    if (dm.p_up_dec_s32_f16) |p| p.deinit();
    if (dm.p_up_dec_s32) |p| p.deinit();
    if (dm.p_up_nax_bf64) |p| p.deinit();
    if (dm.p_up_nax128_i8) |p| p.deinit();
    if (dm.p_up_nax64) |p| p.deinit();
    if (dm.p_up_nax) |p| p.deinit();
    dm.p_up_mma.deinit();
    dm.p_up.deinit();
    if (dm.p_cpt_tiles) |p| p.deinit();
    dm.p_combine_inv_fwht.deinit();
    dm.p_inv_fwht_yr.deinit();
    dm.p_fwht_x.deinit();
    dm.tally_buf.deinit();
    for (dm.retired_scratch.items) |b| b.deinit();
    dm.retired_scratch.deinit(dm.a);
    dm.iota_buf.deinit();
    dm.cpt_tiles.deinit();
    dm.act_rot.deinit();
    dm.x_rot.deinit();
    dm.cpt_lut12_i8.deinit();
    dm.cpt_lut12_fp8.deinit();
    dm.cpt_lut12.deinit();
    dm.mixed_meta_buf.deinit();
    dm.signs_buf.deinit();
    dm.a.free(dm.layers);
    for (dm.cold_shards) |s| {
        s.buf.deinit();
        s.file.deinit();
    }
    dm.a.free(dm.cold_shards);
    dm.a.destroy(dm);
}
