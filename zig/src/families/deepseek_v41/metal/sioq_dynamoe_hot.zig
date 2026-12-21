//! SIOQHI01 hot companion loader, sensitivity reader, and prewarm for Metal SiOQ-DynaMoE.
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

pub fn initHotCompanion(dm: *DynaMoE, dir: []const u8, model_layers: []weights_mod.Layer) !void {
    const hot_gib = try cfg.parseHotGibEnv(dm.device, dm.cold_total_bytes, &dm.ws_gib_at_boot);
    dm.chosen_hot_gib = hot_gib;
    if (hot_gib == 0) {
        dm.mode = .off;
        return;
    }
    // Probe hot_mxfp4/layer_00.sioqhi
    const p0 = try std.fmt.allocPrintSentinel(dm.a, "{s}/hot_mxfp4/layer_00.sioqhi", .{dir}, 0);
    defer dm.a.free(p0);
    const fd0 = posix_c.open(p0, O_RDONLY);
    if (fd0 < 0) {
        dm.mode = .off;
        return;
    }
    _ = posix_c.close(fd0);

    // Open and strictly validate every layer's SIOQHI01 companion with F_NOCACHE
    for (0..dm.num_layers) |li| {
        const lp = try std.fmt.allocPrintSentinel(dm.a, "{s}/hot_mxfp4/layer_{d:0>2}.sioqhi", .{ dir, li }, 0);
        defer dm.a.free(lp);
        const fd = posix_c.open(lp, O_RDONLY);
        if (fd < 0) return error.MissingHotCompanion;
        _ = posix_c.fcntl(fd, F_NOCACHE, @as(c_int, 1));
        const hdr = meta.validateHiHeaderFd(fd, dm.cold_weights_sha256, dm.cold_source_sha256) catch |err| {
            _ = posix_c.close(fd);
            return err;
        };
        if (hdr.hot_tier != @backingInt(sioq.Tier.mxfp4) or
            hdr.companion_kind != @backingInt(sioq_hi.HiCompanionKind.full_replace) or
            hdr.expert_stride != SLOT_BYTES or
            hdr.num_experts != dm.num_experts)
        {
            _ = posix_c.close(fd);
            return error.BadHotCompanion;
        }
        dm.hi_files[li] = .{
            .fd = fd,
            .payload_offset = hdr.payload_offset,
            .expert_stride = hdr.expert_stride,
            .num_experts = hdr.num_experts,
        };
    }
    dm.has_hi = true;

    const n_total: usize = @as(usize, dm.num_layers) * dm.num_experts;
    dm.expert_to_slot = try dm.a.alloc(u32, n_total);
    @memset(dm.expert_to_slot, INVALID_SLOT);
    dm.sens_score = try dm.a.alloc(f32, n_total);
    @memset(dm.sens_score, 1.0);
    dm.ewma = try dm.a.alloc(f32, n_total);
    @memset(dm.ewma, 0.0);
    dm.hit_streak = try dm.a.alloc(u16, n_total);
    @memset(dm.hit_streak, 0);
    dm.inflight = try dm.a.alloc(bool, n_total);
    @memset(dm.inflight, false);

    // Optional SIQSENS1 sensitivity table for initial pre-warm ordering
    dm.loadSensitivity(dir);

    // Allocate ONE fixed wired MTLBuffer hot pool (16 KiB-aligned zero-fragmentation slabs)
    const layout = lru.computeSlabLayout(
        hot_gib,
        n_total,
        dm.num_layers,
        MIN_LAYER_FLOOR,
        dm.hot_split,
        dm.mode == .adaptive,
        STAGING_SLOTS,
    );
    if (layout.active_slots < dm.num_layers) {
        dm.mode = .off;
        dm.has_hi = false;
        return;
    }
    dm.slab_layout = layout;
    dm.use_e8m0_lut = e8m0_lut.enabled();
    const staging: u32 = layout.staging;
    dm.total_slots = layout.total_slots;
    dm.active_slots = layout.active_slots;
    dm.slots = try dm.a.alloc(PoolSlot, dm.total_slots);
    @memset(dm.slots, .{});

    const alloc_pool_bytes: usize = if (dm.use_e8m0_lut) meta.poolBytesLut(layout) else layout.pool_bytes;
    const pool_buf = try dm.device.buffer(alloc_pool_bytes, mtl.ResourceOptions.shared);
    dm.hot_pool = pool_buf;
    dm.hot_pool_gpu_addr = pool_buf.gpuAddress();
    if (dm.use_e8m0_lut and !@import("builtin").is_test) {
        const saved_bytes = layout.pool_bytes -| alloc_pool_bytes;
        std.log.info(
            "dsv41 metal sioq-dynamoe e8m0_lut: pool {d:.2} GiB (saved {d:.2} GiB / {d:.1} MiB wired vs {d:.2} GiB raw across {d} triple + {d} down + {d} staging slots)",
            .{
                @as(f64, @floatFromInt(alloc_pool_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(saved_bytes)) / (1024.0 * 1024.0 * 1024.0),
                @as(f64, @floatFromInt(saved_bytes)) / (1024.0 * 1024.0),
                @as(f64, @floatFromInt(layout.pool_bytes)) / (1024.0 * 1024.0 * 1024.0),
                layout.triple_active,
                layout.down_active,
                layout.staging,
            },
        );
    }

    for (0..staging) |i| {
        dm.free_staging[i] = dm.active_slots + @as(u32, @intCast(i));
    }
    dm.free_staging_len = staging;

    // Pre-warm top-sensitivity experts across all layers (guaranteed MIN_LAYER_FLOOR per layer)
    try dm.prewarmPool(model_layers);

    // Start async F_NOCACHE pread worker thread(s) in adaptive mode (engram_busy + IOPOL_UTILITY + 256KiB chunks
    dm.max_prom_per_step = blk: {
        const v: usize = @intCast(env.read(u32, "TF_DSV41_DYNAMOE_MAX_PROM", 8) catch 8);
        break :blk @max(@as(usize, 1), @min(@as(usize, 8), v));
    };
    if (dm.mode == .adaptive and staging > 0) {
        const n_workers: usize = blk: {
            const v: usize = @intCast(env.read(u32, "TF_DSV41_DYNAMOE_WORKERS", 2) catch 2);
            break :blk @max(@as(usize, 1), @min(dm.workers.len, v));
        };
        for (0..n_workers) |wi| {
            dm.workers[wi] = try std.Thread.spawn(.{}, @import("sioq_dynamoe_worker.zig").workerMain, .{dm});
        }
    }
}

pub fn loadSensitivity(dm: *DynaMoE, dir: []const u8) void {
    const sp = std.fmt.allocPrintSentinel(dm.a, "{s}/sensitivity.siqsens", .{dir}, 0) catch return;
    defer dm.a.free(sp);
    const fd = posix_c.open(sp, O_RDONLY);
    if (fd < 0) {
        if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: sensitivity.siqsens missing in {s}; falling back to uniform 1.0 sensitivity (Turn-1 hot-hit share will be suboptimal)", .{dir});
        return;
    }
    defer _ = posix_c.close(fd);
    var hdr_buf: [64]u8 = undefined;
    if (posix_c.pread(fd, &hdr_buf, hdr_buf.len, 0) != hdr_buf.len) {
        if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: failed reading sensitivity.siqsens header in {s}; falling back to uniform 1.0", .{dir});
        return;
    }
    const hdr = meta.validateSensHeader(&hdr_buf) catch |e| {
        if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: invalid sensitivity.siqsens ({t}) in {s}; falling back to uniform 1.0", .{ e, dir });
        return;
    };
    if (hdr.num_model_layers != dm.num_layers or hdr.num_experts != dm.num_experts) {
        if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: sensitivity.siqsens shape mismatch ({d}x{d} vs {d}x{d}); falling back to uniform 1.0", .{ hdr.num_model_layers, hdr.num_experts, dm.num_layers, dm.num_experts });
        return;
    }
    var psi_tmp: [MAX_LAYERS]f32 = @splat(1.0);
    const psi_bytes = std.mem.sliceAsBytes(psi_tmp[0..dm.num_layers]);
    if (posix_c.pread(fd, psi_bytes.ptr, psi_bytes.len, @intCast(hdr.data_offset)) != @as(isize, @intCast(psi_bytes.len))) {
        if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: failed reading layer_psi from sensitivity.siqsens; falling back to uniform 1.0", .{});
        return;
    }
    const bytes = std.mem.sliceAsBytes(dm.sens_score);
    // SPEC.md §7.3: data_offset holds [L] FP32 layer_psi followed by [L][E] FP32 expert sensitivities.
    const exp_off: i64 = @intCast(hdr.data_offset + @as(u64, dm.num_layers) * @sizeOf(f32));
    if (posix_c.pread(fd, bytes.ptr, bytes.len, exp_off) != @as(isize, @intCast(bytes.len))) {
        @memset(dm.sens_score, 1.0);
        if (!@import("builtin").is_test) std.log.warn("dsv41 metal sioq-dynamoe: failed reading expert_sens from sensitivity.siqsens; falling back to uniform 1.0", .{});
        return;
    }
    for (0..dm.num_layers) |li| {
        dm.layer_psi[li] = if (std.math.isFinite(psi_tmp[li]) and psi_tmp[li] > 0.0) psi_tmp[li] else 1.0;
    }
    dm.has_sensitivity = true;
}

pub fn preadExact(fd: c_int, dst: [*]u8, len: usize, foff: i64) bool {
    var off: usize = 0;
    while (off < len) {
        const nr = posix_c.pread(fd, dst + off, len - off, foff + @as(i64, @intCast(off)));
        if (nr <= 0) return false;
        off += @intCast(nr);
    }
    return true;
}

pub fn preadChunked(dm: *DynaMoE, fd: c_int, dst: [*]u8, len: usize, foff: i64) bool {
    const chunk_bytes: usize = 256 * 1024;
    var off: usize = 0;
    while (off < len) {
        while (dm.engram_busy.load(.acquire) and !dm.stop_flag.load(.acquire)) {
            _ = posix_c.usleep(100);
        }
        if (dm.stop_flag.load(.acquire)) return false;
        const want = @min(chunk_bytes, len - off);
        const nr = posix_c.pread(fd, dst + off, want, foff + @as(i64, @intCast(off)));
        if (nr != @as(isize, @intCast(want))) return false;
        off += want;
    }
    return true;
}

pub fn allocOverflowRawScale(dm: *DynaMoE, raw_scales: []const u8) !u64 {
    const buf = try dm.device.buffer(raw_scales.len, mtl.ResourceOptions.shared);
    errdefer buf.deinit();
    @memcpy(buf.contents()[0..raw_scales.len], raw_scales);
    dm.q_lock.lock();
    defer dm.q_lock.unlock();
    try dm.overflow_scale_bufs.append(dm.a, buf);
    return buf.gpuAddress();
}

pub fn loadMatLut(dm: *DynaMoE, fd: c_int, base_foff: u64, w_off: usize, s_off: usize, dst_sub: [*]u8, dst_gpu_base: u64, scratch: []u8, chunked: bool) ?u64 {
    const w_ok = if (chunked)
        dm.preadChunked(fd, dst_sub, e8m0_lut.SLAB_WEIGHT_BYTES, @intCast(base_foff + w_off))
    else
        preadExact(fd, dst_sub, e8m0_lut.SLAB_WEIGHT_BYTES, @intCast(base_foff + w_off));
    if (!w_ok) return null;
    const s_ok = if (chunked)
        dm.preadChunked(fd, scratch.ptr, e8m0_lut.SLAB_SCALE_RAW_BYTES, @intCast(base_foff + s_off))
    else
        preadExact(fd, scratch.ptr, e8m0_lut.SLAB_SCALE_RAW_BYTES, @intCast(base_foff + s_off));
    if (!s_ok) return null;
    const lut_dst = dst_sub[e8m0_lut.SLAB_WEIGHT_BYTES..e8m0_lut.SLAB_BYTES_LUT];
    _ = e8m0_lut.encode(scratch[0..e8m0_lut.SLAB_SCALE_RAW_BYTES], lut_dst, e8m0_lut.SLAB_LUT_MAX_ESC) catch |err| switch (err) {
        error.EscapeOverflow => {
            return dm.allocOverflowRawScale(scratch[0..e8m0_lut.SLAB_SCALE_RAW_BYTES]) catch null;
        },
        else => return null,
    };
    return (dst_gpu_base + e8m0_lut.SLAB_WEIGHT_BYTES) | 1;
}

pub fn loadSlotLut(dm: *DynaMoE, hf: HiLayerFile, ei: usize, slot: u32, kind: lru.SlotKind, scratch: []u8, chunked: bool) ?ExpertPtrs {
    const pool_ptr = dm.hot_pool.?.contents();
    const slot_off = meta.slotByteOffsetLut(dm.slab_layout, slot);
    const dst = pool_ptr + slot_off;
    const gpu_base = dm.hot_pool_gpu_addr + @as(u64, slot_off);
    const base_foff = hf.payload_offset + @as(u64, ei) * hf.expert_stride;
    if (kind == .down) {
        const w2s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W2P, OFF_W2S, dst, gpu_base, scratch, chunked) orelse return null;
        return .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = gpu_base, .w2s = w2s_addr };
    }
    const s1_off: usize = 0;
    const s3_off: usize = e8m0_lut.SLAB_BYTES_LUT;
    const s2_off: usize = 2 * e8m0_lut.SLAB_BYTES_LUT;
    const w1s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W1P, OFF_W1S, dst + s1_off, gpu_base + s1_off, scratch, chunked) orelse return null;
    const w3s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W3P, OFF_W3S, dst + s3_off, gpu_base + s3_off, scratch, chunked) orelse return null;
    const w2s_addr = dm.loadMatLut(hf.fd, base_foff, OFF_W2P, OFF_W2S, dst + s2_off, gpu_base + s2_off, scratch, chunked) orelse return null;
    return .{
        .w1p = gpu_base + s1_off,
        .w1s = w1s_addr,
        .w3p = gpu_base + s3_off,
        .w3s = w3s_addr,
        .w2p = gpu_base + s2_off,
        .w2s = w2s_addr,
    };
}

pub fn prewarmPool(dm: *DynaMoE, model_layers: []weights_mod.Layer) !void {
    const pool_ptr = dm.hot_pool.?.contents();
    const picks = try lru.selectGlobalPrewarm(
        dm.a,
        dm.num_layers,
        dm.num_experts,
        dm.active_slots,
        MIN_LAYER_FLOOR,
        dm.layer_psi[0..dm.num_layers],
        dm.sens_score,
        dm.pin_pct,
    );
    defer dm.a.free(picks);

    const n_fill = @min(picks.len, dm.active_slots);
    if (dm.use_e8m0_lut) {
        const loaded_ptrs = try dm.a.alloc(?ExpertPtrs, n_fill);
        defer dm.a.free(loaded_ptrs);
        @memset(loaded_ptrs, null);

        const n_threads = @min(@as(usize, 8), @max(@as(usize, 1), std.Thread.getCpuCount() catch 1));
        var cursor = std.atomic.Value(usize).init(0);
        const WorkerCtx = struct {
            dm: *DynaMoE,
            picks: []const lru.PrewarmPick,
            out: []?ExpertPtrs,
            cursor: *std.atomic.Value(usize),
            fn run(ctx: @This()) void {
                const scratch = ctx.dm.a.alloc(u8, e8m0_lut.SLAB_SCALE_RAW_BYTES) catch return;
                defer ctx.dm.a.free(scratch);
                while (true) {
                    const slot_idx = ctx.cursor.fetchAdd(1, .monotonic);
                    if (slot_idx >= ctx.out.len) break;
                    const slot: u32 = @intCast(slot_idx);
                    const pk = ctx.picks[slot_idx];
                    const kind = ctx.dm.slab_layout.slotKind(slot);
                    const hf = ctx.dm.hi_files[pk.layer];
                    ctx.out[slot_idx] = ctx.dm.loadSlotLut(hf, pk.local_slot, slot, kind, scratch, false);
                }
            }
        };
        const wctx: WorkerCtx = .{ .dm = dm, .picks = picks, .out = loaded_ptrs, .cursor = &cursor };
        var threads: [8]?std.Thread = @splat(null);
        for (1..n_threads) |ti| {
            threads[ti] = std.Thread.spawn(.{}, WorkerCtx.run, .{wctx}) catch null;
        }
        WorkerCtx.run(wctx);
        for (1..n_threads) |ti| {
            if (threads[ti]) |t| t.join();
        }

        var n_pinned: u32 = 0;
        for (0..n_fill) |slot_idx| {
            const ptrs = loaded_ptrs[slot_idx] orelse {
                dm.pread_errors += 1;
                continue;
            };
            const next_slot: u32 = @intCast(slot_idx);
            const pk = picks[slot_idx];
            const kind = dm.slab_layout.slotKind(next_slot);
            const li: usize = pk.layer;
            const ei: usize = pk.local_slot;
            const tbl = model_layers[li].table.slice(ExpertPtrs, dm.num_experts);
            const is_pinned = pk.pinned or (kind != dm.slab_layout.staging_kind);
            dm.slots[next_slot] = .{
                .in_use = true,
                .pinned = is_pinned,
                .kind = kind,
                .layer = pk.layer,
                .expert = pk.local_slot,
                .last_touch_step = 0,
                .pin_until_step = GRACE_STEPS,
            };
            dm.expert_to_slot[li * dm.num_experts + ei] = next_slot;
            dm.layer_hot_count[li] += 1;
            if (is_pinned) n_pinned += 1;
            tbl[ei] = ptrs;
        }
        dm.pinned_slots = n_pinned;
    } else {
        var next_slot: u32 = 0;
        var n_pinned: u32 = 0;
        for (picks) |pk| {
            if (next_slot >= dm.active_slots) break;
            const kind = dm.slab_layout.slotKind(next_slot);
            const li: usize = pk.layer;
            const ei: usize = pk.local_slot;
            const tbl = model_layers[li].table.slice(ExpertPtrs, dm.num_experts);
            const hf = dm.hi_files[li];
            const dst = pool_ptr + dm.slab_layout.slotByteOffset(next_slot);
            const copy_bytes: usize = if (kind == .down) lru.SLAB_BYTES else SLOT_BYTES;
            const foff: i64 = @intCast(hf.payload_offset + @as(u64, ei) * hf.expert_stride +
                (if (kind == .down) @as(u64, OFF_W2P) else 0));
            if (posix_c.pread(hf.fd, dst, copy_bytes, foff) != @as(isize, @intCast(copy_bytes))) {
                dm.pread_errors += 1;
                continue;
            }
            const is_pinned = pk.pinned or (kind != dm.slab_layout.staging_kind);
            dm.slots[next_slot] = .{
                .in_use = true,
                .pinned = is_pinned,
                .kind = kind,
                .layer = pk.layer,
                .expert = pk.local_slot,
                .last_touch_step = 0,
                .pin_until_step = GRACE_STEPS,
            };
            dm.expert_to_slot[li * dm.num_experts + ei] = next_slot;
            dm.layer_hot_count[li] += 1;
            if (is_pinned) n_pinned += 1;
            tbl[ei] = meta.slotPtrsFor(dm.hot_pool_gpu_addr, dm.slab_layout, next_slot, kind, false);
            next_slot += 1;
        }
        dm.pinned_slots = n_pinned;
    }
    if (!@import("builtin").is_test) {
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
            "dsv41 metal sioq-dynamoe prewarm: {d}/{d} active slots filled ({d} pinned {d}%, {d} adaptive, per_layer={d}..{d}, siqsens={s}, e8m0_lut={s}, overflow={d})",
            .{ sum_c, dm.active_slots, dm.pinned_slots, dm.pin_pct, sum_c -| dm.pinned_slots, min_c, max_c, if (dm.has_sensitivity) "loaded" else "uniform", if (dm.use_e8m0_lut) "on" else "off", dm.overflow_scale_bufs.items.len },
        );
    }
}
