//! MTP cold pack and SIOQHI01 hot companion init for CUDA SiOQ-DynaMoE.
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

pub fn loadMtpPack(dm: *DynaMoE, io: std.Io, dir: []const u8, c: *const Config, rank: u32, world: u32, stage: []u8) !void {
    if (c.dspark_experts % world != 0) return error.BadExpertShape;
    const gpa = dm.gpa;
    const mtp_ep_len: u32 = c.dspark_experts / world;
    const mtp_ep_lo: u32 = rank * mtp_ep_len;
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();

    const multi_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_mtp-00000.sioq" });
    defer gpa.free(multi_p0);
    const single_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_mtp.sioq" });
    defer gpa.free(single_p0);
    const is_multi = blk: {
        _ = std.Io.Dir.cwd().statFile(io, multi_p0, .{}) catch break :blk false;
        break :blk true;
    };
    const fd0 = c_io.open(if (is_multi) multi_p0 else single_p0, O_RDONLY);
    if (fd0 < 0) return error.FileNotFound;

    var hdr0_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
    types.preadExact(fd0, &hdr0_buf, 0) catch |e| {
        _ = c_io.close(fd0);
        return e;
    };
    var hdr0: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr0), &hdr0_buf);
    if (hdr0.magic != sioq.MAGIC_V9 or hdr0.header_bytes != @sizeOf(sioq.FileHeader) or
        hdr0.version_major < sioq.VERSION_MAJOR_V8 or hdr0.version_major > sioq.VERSION_MAJOR_V9 or
        types.computeHeaderCrc(&hdr0) != hdr0.header_crc32 or
        hdr0.shard_count == 0 or hdr0.shard_count > sioq.MAX_SHARDS)
    {
        _ = c_io.close(fd0);
        return error.BadSioqHeader;
    }
    const n_shards: usize = hdr0.shard_count;
    const fds = try gpa.alloc(c_int, n_shards);
    defer {
        for (fds) |fd| if (fd >= 0) {
            _ = c_io.close(fd);
        };
        gpa.free(fds);
    }
    @memset(fds, -1);
    fds[0] = fd0;
    for (1..n_shards) |si| {
        const name = try std.fmt.allocPrintSentinel(gpa, "{s}/moe_mtp-{d:0>5}.sioq", .{ dir, si }, 0);
        defer gpa.free(name);
        const fd = c_io.open(name, O_RDONLY);
        if (fd < 0) return error.FileNotFound;
        fds[si] = fd;
        var sh_buf: [@sizeOf(sioq.FileHeader)]u8 = undefined;
        try types.preadExact(fd, &sh_buf, 0);
        var sh: sioq.FileHeader = undefined;
        @memcpy(std.mem.asBytes(&sh), &sh_buf);
        if (sh.magic != sioq.MAGIC_V9 or sh.shard_index != si or types.computeHeaderCrc(&sh) != sh.header_crc32)
            return error.BadSioqHeader;
    }

    const desc_sz = @sizeOf(sioq.TensorDesc);
    const table_raw = try gpa.alloc(u8, @intCast(@as(u64, hdr0.tensor_count) * desc_sz));
    defer gpa.free(table_raw);
    try types.preadExact(fd0, table_raw, hdr0.tensor_table_offset);

    const descs = try gpa.alloc([3]DescEntry, c.mtp_layers);
    defer {
        for (descs) |*row| for (row) |*de| if (de.mixed_entries) |me| gpa.free(me);
        gpa.free(descs);
    }
    @memset(descs, .{
        .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
        .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
        .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
    });
    const seen = try gpa.alloc([3]bool, c.mtp_layers);
    defer gpa.free(seen);
    @memset(seen, .{ false, false, false });

    for (0..hdr0.tensor_count) |ti| {
        var td: sioq.TensorDesc = undefined;
        @memcpy(std.mem.asBytes(&td), table_raw[ti * desc_sz ..][0..desc_sz]);
        const lp = types.parseMtpLayerAndProj(td.nameSlice()) orelse continue;
        if (lp.layer >= c.mtp_layers) continue;
        const is_mixed = (td.tier == @backingInt(sioq.Tier.mixed_expert_bank));
        if (td.tier != @backingInt(sioq.Tier.trellis_i8) and !is_mixed) return error.Unsupported;
        if (td.codebook != @backingInt(sioq.Codebook.cpt_i8) and td.codebook != @backingInt(sioq.Codebook.cpt_fp8)) return error.Unsupported;
        if (td.scale_mode != @backingInt(sioq.ScaleMode.tile128_fp16) and
            td.scale_mode != @backingInt(sioq.ScaleMode.trellis_g128_f16) and
            td.scale_mode != @backingInt(sioq.ScaleMode.trellis_row_u4_g128))
            return error.Unsupported;
        if (td.state_bits != 12 and td.state_bits != 16) return error.Unsupported;
        if (td.shard_index >= n_shards or td.num_experts != c.dspark_experts) return error.BadSioqHeader;
        const want_rows: u32 = if (lp.proj == 2) c.hidden else c.expert_width;
        const want_cols: u32 = if (lp.proj == 2) c.expert_width else c.hidden;
        if (td.rows != want_rows or td.cols != want_cols) return error.BadExpertShape;

        if (descs[lp.layer][lp.proj].mixed_entries) |old_me| {
            gpa.free(old_me);
            descs[lp.layer][lp.proj].mixed_entries = null;
        }
        if (is_mixed) {
            if ((hdr0.flags & sioq.HdrFlags.PER_EXPERT_TIER) == 0) return error.BadSioqHeader;
            const want_aux: u64 = @as(u64, td.num_experts) * @sizeOf(sioq.ExpertTierEntry);
            if (td.aux_bytes != want_aux) return error.BadSioqHeader;
            const aux_raw = try gpa.alloc(u8, @intCast(want_aux));
            defer gpa.free(aux_raw);
            try types.preadExact(fds[td.shard_index], aux_raw, td.aux_offset);
            const slice_entries = try cfg.parseMixedExpertAux(gpa, aux_raw, td.num_experts, mtp_ep_lo, mtp_ep_len, td.rows, td.cols, td.codebook, td.scale_mode, td.data_bytes, td.scale_bytes);
            descs[lp.layer][lp.proj] = .{
                .shard_idx = td.shard_index,
                .is_mixed = true,
                .data_off = td.data_offset,
                .data_bytes = td.data_bytes,
                .scale_off = td.scale_offset,
                .scale_bytes = td.scale_bytes,
                .per_expert_data = 0,
                .per_expert_scale = 0,
                .rate_q4 = td.rate_q4,
                .state_bits = td.state_bits,
                .codebook = td.codebook,
                .scale_mode = td.scale_mode,
                .rows = td.rows,
                .cols = td.cols,
                .mixed_entries = slice_entries,
            };
        } else {
            const per_d = td.data_bytes / td.num_experts;
            const per_s = td.scale_bytes / td.num_experts;
            if (per_d * td.num_experts != td.data_bytes or per_s * td.num_experts != td.scale_bytes) return error.BadSioqHeader;
            descs[lp.layer][lp.proj] = .{
                .shard_idx = td.shard_index,
                .is_mixed = false,
                .data_off = td.data_offset,
                .data_bytes = td.data_bytes,
                .scale_off = td.scale_offset,
                .scale_bytes = td.scale_bytes,
                .per_expert_data = per_d,
                .per_expert_scale = per_s,
                .rate_q4 = td.rate_q4,
                .state_bits = td.state_bits,
                .codebook = td.codebook,
                .scale_mode = td.scale_mode,
                .rows = td.rows,
                .cols = td.cols,
            };
        }
        seen[lp.layer][lp.proj] = true;
    }
    for (0..c.mtp_layers) |mi| for (0..3) |pi| if (!seen[mi][pi]) return error.MissingTensor;

    const mtp_layers = try gpa.alloc(LayerCold, c.mtp_layers);
    var built: usize = 0;
    errdefer {
        for (mtp_layers[0..built]) |*lv| lv.buf.free();
        gpa.free(mtp_layers);
    }
    var total_bytes: u64 = 0;
    var min_r: u32 = std.math.maxInt(u32);
    var max_r: u32 = 0;
    for (0..c.mtp_layers) |mi| {
        const d1 = descs[mi][0];
        const d3 = descs[mi][1];
        const d2 = descs[mi][2];
        var plan_w1: ?CompactedProjPlan = if (d1.is_mixed) try cfg.buildCompactedProjPlan(gpa, mtp_ep_len, d1.mixed_entries.?, d1.per_expert_data, d1.per_expert_scale, d1.rate_q4, null) else null;
        defer if (plan_w1) |*p| gpa.free(p.meta);
        var plan_w3: ?CompactedProjPlan = if (d3.is_mixed) try cfg.buildCompactedProjPlan(gpa, mtp_ep_len, d3.mixed_entries.?, d3.per_expert_data, d3.per_expert_scale, d3.rate_q4, null) else null;
        defer if (plan_w3) |*p| gpa.free(p.meta);
        var plan_w2: ?CompactedProjPlan = if (d2.is_mixed) try cfg.buildCompactedProjPlan(gpa, mtp_ep_len, d2.mixed_entries.?, d2.per_expert_data, d2.per_expert_scale, d2.rate_q4, null) else null;
        defer if (plan_w2) |*p| gpa.free(p.meta);

        const b_w1d: u64 = if (plan_w1) |p| p.data_bytes else @as(u64, mtp_ep_len) * d1.per_expert_data;
        const b_w1s: u64 = if (plan_w1) |p| p.scale_bytes else @as(u64, mtp_ep_len) * d1.per_expert_scale;
        const b_w3d: u64 = if (plan_w3) |p| p.data_bytes else @as(u64, mtp_ep_len) * d3.per_expert_data;
        const b_w3s: u64 = if (plan_w3) |p| p.scale_bytes else @as(u64, mtp_ep_len) * d3.per_expert_scale;
        const b_w2d: u64 = if (plan_w2) |p| p.data_bytes else @as(u64, mtp_ep_len) * d2.per_expert_data;
        const b_w2s: u64 = if (plan_w2) |p| p.scale_bytes else @as(u64, mtp_ep_len) * d2.per_expert_scale;
        const meta_bytes: u64 = @as(u64, mtp_ep_len) * @sizeOf(CptExpertMeta);

        const off_w1d: u64 = 0;
        const off_w1s: u64 = std.mem.alignForward(u64, off_w1d + b_w1d, 256);
        const off_w3d: u64 = std.mem.alignForward(u64, off_w1s + b_w1s, 256);
        const off_w3s: u64 = std.mem.alignForward(u64, off_w3d + b_w3d, 256);
        const off_w2d: u64 = std.mem.alignForward(u64, off_w3s + b_w3s, 256);
        const off_w2s: u64 = std.mem.alignForward(u64, off_w2d + b_w2d, 256);
        var cursor: u64 = std.mem.alignForward(u64, off_w2s + b_w2s, 256);
        const off_m1: u64 = if (plan_w1 != null) blk: {
            const o = cursor;
            cursor = std.mem.alignForward(u64, cursor + meta_bytes, 256);
            break :blk o;
        } else 0;
        const off_m3: u64 = if (plan_w3 != null) blk: {
            const o = cursor;
            cursor = std.mem.alignForward(u64, cursor + meta_bytes, 256);
            break :blk o;
        } else 0;
        const off_m2: u64 = if (plan_w2 != null) blk: {
            const o = cursor;
            cursor = std.mem.alignForward(u64, cursor + meta_bytes, 256);
            break :blk o;
        } else 0;
        const layer_bytes: usize = @intCast(@max(cursor, 256));
        const buf = try cuda.DeviceBuffer.alloc(dm.d, layer_bytes);
        errdefer {
            var bb = buf;
            bb.free();
        }
        if (plan_w1) |*p| try upload.uploadCompactedProj(dm.d, fds[d1.shard_idx], &d1, mtp_ep_lo, p, buf.ptr + off_w1d, buf.ptr + off_w1s, buf.ptr + off_m1, stage) else {
            try upload.uploadSliceFromFd(dm.d, fds[d1.shard_idx], d1.data_off + @as(u64, mtp_ep_lo) * d1.per_expert_data, buf.ptr + off_w1d, b_w1d, stage);
            try upload.uploadSliceFromFd(dm.d, fds[d1.shard_idx], d1.scale_off + @as(u64, mtp_ep_lo) * d1.per_expert_scale, buf.ptr + off_w1s, b_w1s, stage);
        }
        if (plan_w3) |*p| try upload.uploadCompactedProj(dm.d, fds[d3.shard_idx], &d3, mtp_ep_lo, p, buf.ptr + off_w3d, buf.ptr + off_w3s, buf.ptr + off_m3, stage) else {
            try upload.uploadSliceFromFd(dm.d, fds[d3.shard_idx], d3.data_off + @as(u64, mtp_ep_lo) * d3.per_expert_data, buf.ptr + off_w3d, b_w3d, stage);
            try upload.uploadSliceFromFd(dm.d, fds[d3.shard_idx], d3.scale_off + @as(u64, mtp_ep_lo) * d3.per_expert_scale, buf.ptr + off_w3s, b_w3s, stage);
        }
        if (plan_w2) |*p| try upload.uploadCompactedProj(dm.d, fds[d2.shard_idx], &d2, mtp_ep_lo, p, buf.ptr + off_w2d, buf.ptr + off_w2s, buf.ptr + off_m2, stage) else {
            try upload.uploadSliceFromFd(dm.d, fds[d2.shard_idx], d2.data_off + @as(u64, mtp_ep_lo) * d2.per_expert_data, buf.ptr + off_w2d, b_w2d, stage);
            try upload.uploadSliceFromFd(dm.d, fds[d2.shard_idx], d2.scale_off + @as(u64, mtp_ep_lo) * d2.per_expert_scale, buf.ptr + off_w2s, b_w2s, stage);
        }
        const r1: u32 = if (plan_w1) |p| p.max_rate_q4 else d1.rate_q4;
        const r3: u32 = if (plan_w3) |p| p.max_rate_q4 else d3.rate_q4;
        const r2: u32 = if (plan_w2) |p| p.max_rate_q4 else d2.rate_q4;
        min_r = @min(min_r, @min(if (plan_w1) |p| p.min_rate_q4 else d1.rate_q4, @min(if (plan_w3) |p| p.min_rate_q4 else d3.rate_q4, if (plan_w2) |p| p.min_rate_q4 else d2.rate_q4)));
        max_r = @max(max_r, @max(r1, @max(r3, r2)));
        mtp_layers[mi] = .{
            .buf = buf,
            .w1_data = buf.ptr + off_w1d,
            .w1_scale = buf.ptr + off_w1s,
            .w3_data = buf.ptr + off_w3d,
            .w3_scale = buf.ptr + off_w3s,
            .w2_data = buf.ptr + off_w2d,
            .w2_scale = buf.ptr + off_w2s,
            .meta_w1 = if (plan_w1 != null) buf.ptr + off_m1 else 0,
            .meta_w3 = if (plan_w3 != null) buf.ptr + off_m3 else 0,
            .meta_w2 = if (plan_w2 != null) buf.ptr + off_m2 else 0,
            .per_expert_data_w1 = d1.per_expert_data,
            .per_expert_data_w3 = d3.per_expert_data,
            .per_expert_data_w2 = d2.per_expert_data,
            .per_expert_scale_w1 = @intCast(d1.per_expert_scale),
            .per_expert_scale_w3 = @intCast(d3.per_expert_scale),
            .per_expert_scale_w2 = @intCast(d2.per_expert_scale),
            .rate_q4_w1 = r1,
            .rate_q4_w3 = r3,
            .rate_q4_w2 = r2,
            .min_rate_q4_w1 = if (plan_w1) |p| p.min_rate_q4 else d1.rate_q4,
            .min_rate_q4_w3 = if (plan_w3) |p| p.min_rate_q4 else d3.rate_q4,
            .min_rate_q4_w2 = if (plan_w2) |p| p.min_rate_q4 else d2.rate_q4,
            .sum_rate_q4_w1 = if (plan_w1) |p| p.sum_rate_q4 else @as(u64, mtp_ep_len) * d1.rate_q4,
            .sum_rate_q4_w3 = if (plan_w3) |p| p.sum_rate_q4 else @as(u64, mtp_ep_len) * d3.rate_q4,
            .sum_rate_q4_w2 = if (plan_w2) |p| p.sum_rate_q4 else @as(u64, mtp_ep_len) * d2.rate_q4,
            .state_bits_w1 = d1.state_bits,
            .state_bits_w3 = d3.state_bits,
            .state_bits_w2 = d2.state_bits,
            .cb_w1 = d1.codebook,
            .cb_w3 = d3.codebook,
            .cb_w2 = d2.codebook,
            .scale_mode_w1 = d1.scale_mode,
            .scale_mode_w3 = d3.scale_mode,
            .scale_mode_w2 = d2.scale_mode,
        };
        built += 1;
        total_bytes += layer_bytes;
    }
    for (fds[0..n_shards]) |fd| linux_fadv.drop(fd, 0, 0);
    dm.mtp_layers = mtp_layers;
    dm.mtp_ep_len = mtp_ep_len;
    dm.mtp_topk = c.dspark_topk;
    dm.mtp_cold_bytes = total_bytes;
    const ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
    if (!quiet) {
        std.log.info("dsv41 cuda sioq-dynamoe: mtp.0..{d} cold CPT-FP8 {d:.2} GiB ({d:.0} ms, E={d}/rank, topk={d}, rate_q4={d}..{d})", .{
            c.mtp_layers - 1,
            @as(f64, @floatFromInt(total_bytes)) / (1024.0 * 1024.0 * 1024.0),
            ms,
            mtp_ep_len,
            c.dspark_topk,
            min_r,
            max_r,
        });
    }
}

pub fn initHotCompanion(dm: *DynaMoE, ctx: *const cuda.Context, dir: []const u8, stage: []u8, plan_link: ?*tp.planlink.PlanLink, pre_elide: *const PreElidePlan) !void {
    const hot_gib: u64 = if (pre_elide.hot_gib_decided) blk: {
        dm.avail_gib_at_boot = pre_elide.avail_gib_at_boot;
        break :blk pre_elide.chosen_hot_gib;
    } else blk: {
        const local_gib = try cfg.parseHotGibEnv(ctx, &dm.avail_gib_at_boot);
        break :blk try cfg.agreeMinHotGib(plan_link, local_gib);
    };
    dm.chosen_hot_gib = hot_gib;
    if (hot_gib == 0) {
        if (pre_elide.active) return error.ElidedSlotNotPinned;
        dm.mode = .off;
        return;
    }
    const p0 = try std.fmt.allocPrintSentinel(dm.gpa, "{s}/hot_mxfp4/layer_00.sioqhi", .{dir}, 0);
    defer dm.gpa.free(p0);
    const fd0 = c_io.open(p0, O_RDONLY);
    if (fd0 < 0) {
        if (pre_elide.active) return error.MissingHotCompanion;
        dm.mode = .off;
        return;
    }
    _ = c_io.close(fd0);

    for (0..dm.num_layers) |li| {
        const lp = try std.fmt.allocPrintSentinel(dm.gpa, "{s}/hot_mxfp4/layer_{d:0>2}.sioqhi", .{ dir, li }, 0);
        defer dm.gpa.free(lp);
        const fd = c_io.open(lp, O_RDONLY);
        if (fd < 0) return error.MissingHotCompanion;
        const hdr = types.validateHiHeaderFd(fd, dm.cold_weights_sha256, dm.cold_source_sha256) catch |err| {
            _ = c_io.close(fd);
            return err;
        };
        if (hdr.hot_tier != @backingInt(sioq.Tier.mxfp4) or
            hdr.companion_kind != @backingInt(sioq_hi.HiCompanionKind.full_replace) or
            hdr.expert_stride != SLOT_BYTES or
            hdr.num_experts != dm.num_experts)
        {
            _ = c_io.close(fd);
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

    const n_local_total: usize = @as(usize, dm.num_layers) * dm.ep_len;
    const h_tbl_bytes = @max(n_local_total * @sizeOf(HotExpertPtrs), 256);
    try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.h_hot_tables_raw, h_tbl_bytes, HOST_ALLOC_PORTABLE), "sioq pin hot_tables");
    dm.h_hot_tables = @as([*]HotExpertPtrs, @ptrCast(@alignCast(dm.h_hot_tables_raw.?)))[0..n_local_total];
    @memset(dm.h_hot_tables, .{});
    dm.expert_to_slot = try dm.gpa.alloc(u32, n_local_total);
    @memset(dm.expert_to_slot, INVALID_SLOT);
    dm.sens_score = try dm.gpa.alloc(f32, n_local_total);
    @memset(dm.sens_score, 1.0);
    dm.ewma = try dm.gpa.alloc(f32, n_local_total);
    @memset(dm.ewma, 0.0);
    dm.hit_streak = try dm.gpa.alloc(u16, n_local_total);
    @memset(dm.hit_streak, 0);
    dm.inflight = try dm.gpa.alloc(bool, n_local_total);
    @memset(dm.inflight, false);

    if (pre_elide.active) {
        dm.layer_psi = pre_elide.layer_psi;
        @memcpy(dm.sens_score, pre_elide.sens_score);
        dm.has_sensitivity = pre_elide.has_sensitivity;
    } else {
        dm.loadSensitivity(dir);
    }

    const layout = if (pre_elide.active) pre_elide.layout else lru.computeSlabLayout(
        hot_gib,
        n_local_total,
        dm.num_layers,
        MIN_LAYER_FLOOR,
        dm.hot_split,
        dm.mode == .adaptive,
        STAGING_SLOTS,
    );
    if (layout.active_slots < dm.num_layers) {
        if (pre_elide.active) return error.ElidedSlotNotPinned;
        dm.mode = .off;
        dm.has_hi = false;
        return;
    }
    dm.slab_layout = layout;
    const staging: u32 = layout.staging;
    dm.total_slots = layout.total_slots;
    dm.active_slots = layout.active_slots;
    dm.slots = try dm.gpa.alloc(PoolSlot, dm.total_slots);
    @memset(dm.slots, .{});

    dm.hot_pool = try cuda.DeviceBuffer.alloc(dm.d, layout.pool_bytes);

    const tbl_bytes = @as(usize, dm.ep_len) * @sizeOf(HotExpertPtrs);
    for (0..dm.num_layers) |li| {
        var tb = try cuda.DeviceBuffer.alloc(dm.d, tbl_bytes);
        try tb.fill8(0, null);
        dm.d_hot_tables[li] = tb;
    }

    dm.free_staging_head = 0;
    dm.free_staging_tail = 0;
    for (0..staging) |i| {
        dm.pushFreeStaging(.{ .slot = dm.active_slots + @as(u32, @intCast(i)), .wait_ev = null });
    }

    // Pre-warm top-sensitivity owned experts per layer
    try dm.prewarmPool(
        stage,
        if (pre_elide.active) pre_elide.picks else null,
        if (pre_elide.active) pre_elide.elided_w2_mask else null,
    );

    dm.max_prom_per_step = blk: {
        const v: usize = @intCast(env.read(u32, "TF_DSV41_DYNAMOE_MAX_PROM", 8) catch 8);
        break :blk @max(@as(usize, 1), @min(@as(usize, 64), v));
    };

    const want_tally = (dm.mode == .adaptive and staging > 0) or dm.stats_verbose;
    if (want_tally) {
        const tally_bytes = n_local_total * @sizeOf(u32);
        var dt = try cuda.DeviceBuffer.alloc(dm.d, @max(tally_bytes, 256));
        try dt.fill8(0, null);
        dm.d_tally = dt;
        const n_bufs: usize = if (dm.async_tally) 2 else 1;
        for (0..n_bufs) |bi| {
            try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.h_tally_raw[bi], @max(tally_bytes, 256), HOST_ALLOC_PORTABLE), "sioq pin tally");
            dm.h_tally[bi] = @as([*]u32, @ptrCast(@alignCast(dm.h_tally_raw[bi].?)))[0..n_local_total];
            @memset(dm.h_tally[bi], 0);
            if (dm.async_tally) {
                var ev: cuda.abi.Event = null;
                try dm.d.check(dm.d.api.cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING), "sioq tally_ev create");
                dm.tally_ev[bi] = ev;
            }
        }
    }

    if (dm.mode == .adaptive and staging > 0) {
        for (0..Q_CAP) |ei| {
            var ev: cuda.abi.Event = null;
            try dm.d.check(dm.d.api.cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING), "sioq ev_evict create");
            dm.ev_pool[ei] = ev;
        }

        const n_workers: usize = blk: {
            const v: usize = @intCast(env.read(u32, "TF_DSV41_DYNAMOE_WORKERS", MAX_WORKERS) catch MAX_WORKERS);
            break :blk @max(@as(usize, 1), @min(@as(usize, MAX_WORKERS), v));
        };
        for (0..n_workers) |wi| {
            try dm.d.check(dm.d.api.cuMemHostAlloc(&dm.bounce_raws[wi], SLOT_BYTES, HOST_ALLOC_PORTABLE), "sioq pin bounce");
            dm.copy_streams[wi] = try cuda.Stream.init(dm.d, true);
            dm.workers[wi] = try std.Thread.spawn(.{}, @import("sioq_dynamoe_cuda_dispatch.zig").workerMain, .{ dm, wi });
        }
    }
}
