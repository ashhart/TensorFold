//! Background promotion worker, dispatch, and staging ring for CUDA SiOQ-DynaMoE.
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

pub fn loadSensitivity(dm: *DynaMoE, dir: []const u8) void {
    dm.has_sensitivity = upload.loadSensitivityArrays(
        dm.gpa,
        dir,
        dm.num_layers,
        dm.num_experts,
        dm.ep_lo,
        dm.ep_len,
        &dm.layer_psi,
        dm.sens_score,
    );
}

pub fn prewarmPool(
    dm: *DynaMoE,
    stage: []u8,
    pre_picks_opt: ?[]const lru.PrewarmPick,
    elided_w2_mask_opt: ?[]const bool,
) !void {
    const pool_ptr = dm.hot_pool.?.ptr;
    var owned_picks: ?[]lru.PrewarmPick = null;
    defer if (owned_picks) |op| dm.gpa.free(op);
    const picks: []const lru.PrewarmPick = if (pre_picks_opt) |pp| pp else blk: {
        const p = try lru.selectGlobalPrewarm(
            dm.gpa,
            dm.num_layers,
            dm.ep_len,
            dm.active_slots,
            MIN_LAYER_FLOOR,
            dm.layer_psi[0..dm.num_layers],
            dm.sens_score,
            dm.pin_pct,
        );
        owned_picks = p;
        break :blk p;
    };

    var next_slot: u32 = 0;
    var n_pinned: u32 = 0;
    for (picks) |pk| {
        if (next_slot >= dm.active_slots) break;
        const kind = dm.slab_layout.slotKind(next_slot);
        const li: usize = pk.layer;
        const loc: usize = pk.local_slot;
        const hf = dm.hi_files[li];
        const global_e = dm.ep_lo + pk.local_slot;
        const foff = hf.payload_offset + @as(u64, global_e) * hf.expert_stride +
            (if (kind == .down) @as(u64, OFF_W2P) else 0);
        const copy_bytes: u64 = if (kind == .down) lru.SLAB_BYTES else SLOT_BYTES;
        const dst_gpu = pool_ptr + @as(u64, dm.slab_layout.slotByteOffset(next_slot));
        upload.uploadSliceFromFd(dm.d, hf.fd, foff, dst_gpu, copy_bytes, stage) catch |err| {
            dm.pread_errors += 1;
            if (elided_w2_mask_opt) |em| {
                if (em[li * dm.ep_len + loc]) return err; // fail-closed: cannot skip an elided slot!
            }
            continue;
        };
        const is_pinned = pk.pinned or (kind != dm.slab_layout.staging_kind);
        dm.slots[next_slot] = .{
            .in_use = true,
            .pinned = is_pinned,
            .kind = kind,
            .layer = pk.layer,
            .local_slot = pk.local_slot,
            .last_touch_step = 0,
            .pin_until_step = GRACE_STEPS,
        };
        dm.expert_to_slot[li * dm.ep_len + loc] = next_slot;
        dm.layer_hot_count[li] += 1;
        if (is_pinned) n_pinned += 1;
        const tbl = dm.h_hot_tables[li * dm.ep_len ..][0..dm.ep_len];
        tbl[loc] = types.slotPtrsFor(pool_ptr, dm.slab_layout, next_slot, kind);
        next_slot += 1;
    }
    if (elided_w2_mask_opt) |em| {
        if (dm.mode != .pinned) return error.ElideRequiresPinnedMode;
        for (em, 0..) |is_elided, idx| {
            if (is_elided and dm.h_hot_tables[idx].w2p == 0) return error.ElidedSlotNotPinned;
        }
    }
    dm.pinned_slots = n_pinned;
    for (0..dm.num_layers) |li| {
        const tbl = dm.h_hot_tables[li * dm.ep_len ..][0..dm.ep_len];
        try dm.d_hot_tables[li].?.upload(0, std.mem.sliceAsBytes(tbl));
        // P11 (voltasm #42): evict SIOQHI01 hot companion header/prewarm pages from Linux VFS page cache.
        if (dm.hi_files[li].fd >= 0) linux_fadv.drop(dm.hi_files[li].fd, 0, 0);
    }
    if (!quiet) {
        var min_c: u32 = std.math.maxInt(u32);
        var max_c: u32 = 0;
        var sum_c: u32 = 0;
        for (0..dm.num_layers) |li| {
            const c = dm.layer_hot_count[li];
            min_c = @min(min_c, c);
            max_c = @max(max_c, c);
            sum_c += c;
        }
        std.log.info(
            "dsv41 cuda sioq-dynamoe prewarm: {d}/{d} active slots filled ({d} pinned {d}%, {d} adaptive, per_layer={d}..{d}, siqsens={s})",
            .{ sum_c, dm.active_slots, n_pinned, dm.pin_pct, sum_c -| n_pinned, min_c, max_c, if (dm.has_sensitivity) "loaded" else "uniform" },
        );
    }
}

pub fn workerMain(dm: *DynaMoE, worker_idx: usize) void {
    _ = dm.d.api.cuCtxSetCurrent(dm.cuda_ctx);
    const bounce: [*]u8 = @ptrCast(dm.bounce_raws[worker_idx].?);
    const pool_ptr = dm.hot_pool.?.ptr;
    const cs = dm.copy_streams[worker_idx].?;

    while (!dm.stop_flag.load(.acquire)) {
        var job: SwapJob = undefined;
        var got = false;
        dm.q_lock.lock();
        if (dm.req_head != dm.req_tail) {
            job = dm.req_q[dm.req_head & Q_MASK];
            dm.req_head += 1;
            got = true;
        }
        dm.q_lock.unlock();

        if (!got) {
            _ = c_io.usleep(250);
            continue;
        }

        const hf = dm.hi_files[job.layer];
        const global_e: u64 = dm.ep_lo + job.local_slot;
        const is_down = (job.kind == .down);
        const copy_bytes: usize = if (is_down) lru.SLAB_BYTES else SLOT_BYTES;
        const foff = hf.payload_offset + global_e * hf.expert_stride + (if (is_down) @as(u64, OFF_W2P) else 0);
        const ok_read = blk: {
            // 256 KiB chunked pread yielding to active Engram NVMe reads (prevents NVMe queue head-of-line stalls)
            const CHUNK_BYTES: usize = 256 * 1024;
            var off_c: usize = 0;
            while (off_c < copy_bytes) {
                var spins: u32 = 0;
                while (engram_rows.engram_io_busy.load(.acquire) > 0 and spins < 50) : (spins += 1) {
                    _ = c_io.usleep(100);
                }
                const n_c = @min(CHUNK_BYTES, copy_bytes - off_c);
                types.preadExact(hf.fd, bounce[off_c .. off_c + n_c], foff + off_c) catch break :blk false;
                linux_fadv.drop(hf.fd, foff + off_c, n_c);
                off_c += n_c;
            }
            // Wait for compute stream to finish zeroing evicted hot_table entry before overwriting recycled slot
            if (job.wait_ev) |ev| {
                if (dm.d.api.cuStreamWaitEvent(cs.handle, ev, 0) != cuda.abi.success)
                    break :blk false;
            }
            const dst_gpu = pool_ptr + @as(u64, dm.slab_layout.slotByteOffset(job.staging_slot));
            if (dm.d.api.cuMemcpyHtoDAsync_v2(dst_gpu, bounce, copy_bytes, cs.handle) != cuda.abi.success)
                break :blk false;
            if (dm.d.api.cuStreamSynchronize(cs.handle) != cuda.abi.success)
                break :blk false;
            break :blk true;
        };
        job.ok = ok_read;

        dm.q_lock.lock();
        dm.done_q[dm.done_tail & Q_MASK] = job;
        dm.done_tail += 1;
        dm.q_lock.unlock();
    }
}

/// Issue cold CPT-I8 + optional hot MXFP4 routed expert kernels for layer `a.layer` (CUDA-graph safe!).
pub fn dispatch(dm: *const DynaMoE, ops: dk.release.sioq.Ops, a: DispatchArgs) !void {
    const is_mtp = a.layer >= dm.num_layers;
    const lv: *const LayerCold = if (is_mtp) blk: {
        const mi = a.layer - dm.num_layers;
        if (mi >= dm.mtp_layers.len) return error.LayerOutOfBounds;
        break :blk &dm.mtp_layers[mi];
    } else &dm.layers[a.layer];
    const eff_ep_len: u32 = if (is_mtp) dm.mtp_ep_len else dm.ep_len;
    const eff_topk: u32 = if (is_mtp) dm.mtp_topk else dm.topk;
    const max_active: u32 = @min(eff_ep_len, a.n_rows * eff_topk);
    const hot_ptr: u64 = if (!is_mtp and dm.has_hi and dm.mode != .off) dm.d_hot_tables[a.layer].?.ptr else 0;

    // P14 (exllamav3 #764): gate bulk prefill chunks (n_rows > 32) out of decode promotion tallies by default.
    if (!is_mtp and dm.has_hi and (dm.mode == .adaptive or dm.stats_verbose) and (a.n_rows <= 32 or dm.prefill_tally)) {
        if (dm.d_tally) |dt| {
            try ops.tally(.{
                .offs = a.offs,
                .active = a.active,
                .nactive = a.nactive,
                .tally = dt.ptr,
                .layer = a.layer,
                .nslots = dm.ep_len,
            });
        }
    }

    const all_cpt_fp8_12 = (lv.cb_w1 == 2 and lv.cb_w3 == 2 and lv.cb_w2 == 2 and
        lv.state_bits_w1 == 12 and lv.state_bits_w3 == 12 and lv.state_bits_w2 == 12);

    // Cold CPT-I8 / CPT-FP8 CurveTQ (skips slots with hot_table[slot].w1p != nullptr)
    try ops.cptGateUp(.{
        .w1 = lv.w1_data,
        .s1 = lv.w1_scale,
        .w3 = lv.w3_data,
        .s3 = lv.w3_scale,
        .x = a.x_bf16,
        .wts = a.wts,
        .pair_tok = a.pair_tok,
        .offs = a.offs,
        .active = a.active,
        .nactive = a.nactive,
        .hot_table = hot_ptr,
        .act_out = a.act_cold,
        .per_expert_data_w1 = lv.per_expert_data_w1,
        .per_expert_data_w3 = lv.per_expert_data_w3,
        .per_expert_scale_w1 = lv.per_expert_scale_w1,
        .per_expert_scale_w3 = lv.per_expert_scale_w3,
        .hidden = dm.hidden,
        .inter = dm.inter,
        .nslots = eff_ep_len,
        .topk = eff_topk,
        .rate_q4_w1 = lv.rate_q4_w1,
        .rate_q4_w3 = lv.rate_q4_w3,
        .state_bits_w1 = lv.state_bits_w1,
        .state_bits_w3 = lv.state_bits_w3,
        .cb_w1 = lv.cb_w1,
        .cb_w3 = lv.cb_w3,
        .limit = dm.swiglu_limit,
        .scale_modes_packed = (lv.scale_mode_w1 & 0xFFFF) | ((lv.scale_mode_w3 & 0xFFFF) << 16),
        .hq_codes = if (hot_ptr != 0 or all_cpt_fp8_12) a.hq_codes else 0,
        .hq_scales = if (hot_ptr != 0 or all_cpt_fp8_12) a.hq_scales else 0,
        .meta_w1 = lv.meta_w1,
        .meta_w3 = lv.meta_w3,
        .xq_codes = if (all_cpt_fp8_12) a.xq_codes else 0,
        .xq_scales = if (all_cpt_fp8_12) a.xq_scales else 0,
    }, max_active, a.n_rows);

    try ops.cptDown(.{
        .w2 = lv.w2_data,
        .s2 = lv.w2_scale,
        .act = a.act_cold,
        .offs = a.offs,
        .active = a.active,
        .nactive = a.nactive,
        .hot_table = hot_ptr,
        .part = a.part_bf16,
        .per_expert_data = lv.per_expert_data_w2,
        .per_expert_scale = lv.per_expert_scale_w2,
        .hidden = dm.hidden,
        .inter = dm.inter,
        .nslots = eff_ep_len,
        .rate_q4 = lv.rate_q4_w2,
        .state_bits = lv.state_bits_w2,
        .cb = lv.cb_w2,
        .scale_mode = lv.scale_mode_w2,
        .meta_w2 = lv.meta_w2,
        .act_q_codes = if (all_cpt_fp8_12) a.hq_codes else 0,
        .act_q_scales = if (all_cpt_fp8_12) a.hq_scales else 0,
    }, max_active, a.n_rows, eff_topk);

    // Hot lossless MXFP4 via sm_121a hardware MMA (only when companion is resident)
    if (hot_ptr != 0) {
        try ops.hotGateUp(.{
            .x = a.xq_codes,
            .x_ld = @intCast(dm.hidden),
            .xs = a.xq_scales,
            .xs_ld = @intCast(dm.hidden / 32),
            .hot_table = hot_ptr,
            .wts = a.wts,
            .pair_tok = a.pair_tok,
            .offs = a.offs,
            .active = a.active,
            .nactive = a.nactive,
            .codes = a.hq_codes,
            .scales = a.hq_scales,
            .n = @intCast(dm.inter),
            .k = @intCast(dm.hidden),
            .topk = @intCast(dm.topk),
            .nslots = @intCast(dm.ep_len),
        }, max_active, a.n_rows);

        try ops.hotDown(.{
            .x = a.hq_codes,
            .xs = a.hq_scales,
            .hot_table = hot_ptr,
            .offs = a.offs,
            .active = a.active,
            .nactive = a.nactive,
            .part = a.part_bf16,
            .n = @intCast(dm.hidden),
            .k = @intCast(dm.inter),
            .nslots = @intCast(dm.ep_len),
        }, max_active, a.n_rows, dm.topk);
    }
}

pub fn freeStagingCount(dm: *const DynaMoE) u32 {
    return dm.free_staging_tail -% dm.free_staging_head;
}

pub fn pushFreeStaging(dm: *DynaMoE, ent: StagingEntry) void {
    if (dm.freeStagingCount() < STAGING_SLOTS) {
        dm.free_staging[dm.free_staging_tail & (STAGING_SLOTS - 1)] = ent;
        dm.free_staging_tail +%= 1;
    }
}

pub fn popFreeStaging(dm: *DynaMoE) StagingEntry {
    const ent = dm.free_staging[dm.free_staging_head & (STAGING_SLOTS - 1)];
    dm.free_staging_head +%= 1;
    return ent;
}

pub fn pushFrontFreeStaging(dm: *DynaMoE, ent: StagingEntry) void {
    if (dm.freeStagingCount() < STAGING_SLOTS) {
        dm.free_staging_head -%= 1;
        dm.free_staging[dm.free_staging_head & (STAGING_SLOTS - 1)] = ent;
    }
}

pub fn commitDoneJobs(dm: *DynaMoE, stream: cuda.Stream) void {
    const pool_ptr = dm.hot_pool.?.ptr;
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

        const idx = @as(usize, job.layer) * dm.ep_len + job.local_slot;
        dm.inflight[idx] = false;

        if (!job.ok) {
            dm.pread_errors += 1;
            dm.pushFreeStaging(.{ .slot = job.staging_slot, .wait_ev = null });
            continue;
        }

        // Check INVALID_SLOT BEFORE evicting victim_slot so duplicate completions never leak a slot.
        if (dm.expert_to_slot[idx] != INVALID_SLOT) {
            if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
                dm.slots[job.victim_slot].pin_until_step = dm.step;
            }
            dm.pushFreeStaging(.{ .slot = job.staging_slot, .wait_ev = null });
            continue;
        }

        if (job.victim_slot != INVALID_SLOT and dm.slots[job.victim_slot].in_use) {
            const vs = dm.slots[job.victim_slot];
            const vidx = @as(usize, vs.layer) * dm.ep_len + vs.local_slot;
            var ev_rec: ?cuda.abi.Event = null;
            if (dm.expert_to_slot[vidx] == job.victim_slot) {
                dm.expert_to_slot[vidx] = INVALID_SLOT;
                if (dm.layer_hot_count[vs.layer] > 0) dm.layer_hot_count[vs.layer] -= 1;
                const vtbl = dm.h_hot_tables[@as(usize, vs.layer) * dm.ep_len ..][0..dm.ep_len];
                vtbl[vs.local_slot] = .{};
                const off_b = @as(u64, vs.local_slot) * @sizeOf(HotExpertPtrs);
                _ = dm.d.api.cuMemcpyHtoDAsync_v2(dm.d_hot_tables[vs.layer].?.ptr + off_b, &vtbl[vs.local_slot], @sizeOf(HotExpertPtrs), stream.handle);
                if (dm.ev_pool[dm.ev_cursor & Q_MASK]) |ev| {
                    dm.ev_cursor +%= 1;
                    if (dm.d.api.cuEventRecord(ev, stream.handle) == cuda.abi.success) {
                        ev_rec = ev;
                    }
                }
                dm.evictions += 1;
            }
            dm.slots[job.victim_slot].in_use = false;
            dm.pushFreeStaging(.{ .slot = job.victim_slot, .wait_ev = ev_rec });
        }

        dm.slots[job.staging_slot] = .{
            .in_use = true,
            .pinned = false,
            .kind = job.kind,
            .layer = job.layer,
            .local_slot = job.local_slot,
            .last_touch_step = dm.step,
            .last_touch_ns = if (dm.lru_cfg.step_clock_only) 0 else lru.monotonicNs(),
            .pin_until_step = dm.step + GRACE_STEPS,
        };
        dm.expert_to_slot[idx] = job.staging_slot;
        dm.layer_hot_count[job.layer] += 1;
        const ntbl = dm.h_hot_tables[@as(usize, job.layer) * dm.ep_len ..][0..dm.ep_len];
        ntbl[job.local_slot] = types.slotPtrsFor(pool_ptr, dm.slab_layout, job.staging_slot, job.kind);
        const off_b = @as(u64, job.local_slot) * @sizeOf(HotExpertPtrs);
        _ = dm.d.api.cuMemcpyHtoDAsync_v2(dm.d_hot_tables[job.layer].?.ptr + off_b, &ntbl[job.local_slot], @sizeOf(HotExpertPtrs), stream.handle);
        dm.promotions += 1;
    }
}
