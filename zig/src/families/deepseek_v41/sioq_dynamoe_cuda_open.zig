//! Cold pack loader and open() entrypoint for CUDA SiOQ-DynaMoE.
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

pub fn open(
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    ctx: *const cuda.Context,
    dir: []const u8,
    c: *const Config,
    rank: u32,
    world: u32,
    plan_link: ?*tp.planlink.PlanLink,
) !*DynaMoE {
    if ((c.hidden & 127) != 0 or (c.expert_width & 127) != 0) return error.BadExpertShape;
    if (c.layers > MAX_LAYERS or world == 0 or rank >= world or c.experts % world != 0) return error.BadExpertShape;
    const ep_len: u32 = c.experts / world;
    const ep_lo: u32 = rank * ep_len;

    const parsed_mode = cfg.parseModeEnv();
    const parsed_hot_split = cfg.parseHotSplitEnv();
    const parsed_pin_pct = cfg.parsePinPctEnv(parsed_mode);
    const elide_pinned_w2 = try cfg.validateElidePinnedW2(
        env.read(bool, "TF_DSV41_DYNAMOE_ELIDE_PINNED_W2", false) catch false,
        parsed_mode,
    );

    const dm = try gpa.create(DynaMoE);
    errdefer gpa.destroy(dm);

    // 1. Open and validate shard 0 of moe_pop25-*.sioq (or moe_pop25.sioq)
    const multi_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_pop25-00000.sioq" });
    defer gpa.free(multi_p0);
    const single_p0 = try std.fs.path.joinZ(gpa, &.{ dir, "moe_pop25.sioq" });
    defer gpa.free(single_p0);
    const is_multi = blk: {
        _ = std.Io.Dir.cwd().statFile(io, multi_p0, .{}) catch break :blk false;
        break :blk true;
    };
    const p0_z = if (is_multi) multi_p0 else single_p0;
    const fd0 = c_io.open(p0_z, O_RDONLY);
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
        const name = try std.fmt.allocPrintSentinel(gpa, "{s}/moe_pop25-{d:0>5}.sioq", .{ dir, si }, 0);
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

    // 2. Parse shard-0 TensorDesc table
    const desc_sz = @sizeOf(sioq.TensorDesc);
    const table_bytes: usize = @intCast(@as(u64, hdr0.tensor_count) * desc_sz);
    const table_raw = try gpa.alloc(u8, table_bytes);
    defer gpa.free(table_raw);
    try types.preadExact(fd0, table_raw, hdr0.tensor_table_offset);

    const descs = try gpa.alloc([3]DescEntry, c.layers);
    defer {
        for (descs) |*row| {
            for (row) |*de| {
                if (de.mixed_entries) |me| gpa.free(me);
            }
        }
        gpa.free(descs);
    }
    @memset(descs, .{
        .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
        .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
        .{ .shard_idx = 0, .data_off = 0, .scale_off = 0, .per_expert_data = 0, .per_expert_scale = 0, .rate_q4 = 0, .state_bits = 0, .codebook = 0, .scale_mode = 0 },
    });
    const seen = try gpa.alloc([3]bool, c.layers);
    defer gpa.free(seen);
    @memset(seen, .{ false, false, false });

    var any_mixed = false;
    for (0..hdr0.tensor_count) |ti| {
        var td: sioq.TensorDesc = undefined;
        @memcpy(std.mem.asBytes(&td), table_raw[ti * desc_sz ..][0..desc_sz]);
        const lp = types.parseLayerAndProj(td.nameSlice()) orelse continue;
        if (lp.layer >= c.layers) continue;
        const is_mixed = (td.tier == @backingInt(sioq.Tier.mixed_expert_bank));
        if (td.tier != @backingInt(sioq.Tier.trellis_i8) and !is_mixed) return error.Unsupported;
        if (td.codebook != @backingInt(sioq.Codebook.cpt_i8) and
            td.codebook != @backingInt(sioq.Codebook.cpt_fp8) and
            td.codebook != @backingInt(sioq.Codebook.pop25))
            return error.Unsupported;
        if (td.scale_mode != @backingInt(sioq.ScaleMode.tile128_fp16) and
            td.scale_mode != @backingInt(sioq.ScaleMode.trellis_g128_f16) and
            td.scale_mode != @backingInt(sioq.ScaleMode.trellis_row_u4_g128))
            return error.Unsupported;
        if (td.state_bits != 12 and td.state_bits != 16) return error.Unsupported;
        const no_rot = (td.rotation == SIOQ_ROT_NONE) or ((td.reserved[0] & sioq.TensorFlags.CURVETQ_NOROT) != 0);
        if (!no_rot) return error.Unsupported;
        if (td.shard_index >= n_shards or td.num_experts != c.experts) return error.BadSioqHeader;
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
            const slice_entries = try cfg.parseMixedExpertAux(
                gpa,
                aux_raw,
                td.num_experts,
                ep_lo,
                ep_len,
                td.rows,
                td.cols,
                td.codebook,
                td.scale_mode,
                td.data_bytes,
                td.scale_bytes,
            );
            any_mixed = true;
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
            if (!cfg.isSupportedRateQ4(td.rate_q4)) {
                std.log.err("dsv41 cuda sioq-dynamoe: unsupported cold rate_q4={d} on layer {d} proj {d} (supported: 4..14, 16)", .{ td.rate_q4, lp.layer, lp.proj });
                return error.Unsupported;
            }
            descs[lp.layer][lp.proj] = .{
                .shard_idx = td.shard_index,
                .is_mixed = false,
                .data_off = td.data_offset,
                .data_bytes = td.data_bytes,
                .scale_off = td.scale_offset,
                .scale_bytes = td.scale_bytes,
                .per_expert_data = td.data_bytes / td.num_experts,
                .per_expert_scale = td.scale_bytes / td.num_experts,
                .rate_q4 = td.rate_q4,
                .state_bits = td.state_bits,
                .codebook = td.codebook,
                .scale_mode = td.scale_mode,
                .rows = td.rows,
                .cols = td.cols,
                .mixed_entries = null,
            };
        }
        seen[lp.layer][lp.proj] = true;
    }
    for (0..c.layers) |li| {
        if (!seen[li][0] or !seen[li][1] or !seen[li][2]) return error.MissingTensor;
    }

    // 2b. Phase 4 Option P (TF_DSV41_DYNAMOE_ELIDE_PINNED_W2=1 in MODE=pinned): Select globally pinned hot slots
    var pre_elide: PreElidePlan = if (elide_pinned_w2)
        try @import("sioq_dynamoe_cuda_preelide.zig").buildPreElidePlan(gpa, ctx, dir, c, descs, ep_len, parsed_hot_split, plan_link)
    else
        .{};
    defer pre_elide.deinit(gpa);

    // 3. Stream ONLY rank r's EP slice [ep_lo, ep_lo + ep_len) into one DeviceBuffer per layer
    const layers = try gpa.alloc(LayerCold, c.layers);
    errdefer gpa.free(layers);
    var built_layers: usize = 0;
    errdefer for (layers[0..built_layers]) |*l| l.buf.free();

    const stage = try gpa.alignedAlloc(u8, .@"16", STREAM_CHUNK);
    defer gpa.free(stage);

    var total_cold: u64 = 0;
    var total_elided_w2_count: u32 = 0;
    var total_elided_w2_bytes: u64 = 0;
    const meta_table_bytes: u64 = @as(u64, ep_len) * @sizeOf(CptExpertMeta);
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    for (0..c.layers) |li| {
        const d1 = descs[li][0];
        const d3 = descs[li][1];
        const d2 = descs[li][2];

        const w2_elide_layer: ?[]const bool = if (pre_elide.active) blk: {
            const sl = pre_elide.elided_w2_mask[li * ep_len ..][0..ep_len];
            var any_e = false;
            for (sl) |b| if (b) {
                any_e = true;
                break;
            };
            break :blk if (any_e) sl else null;
        } else null;

        const need_meta_w1 = d1.is_mixed;
        const need_meta_w3 = d3.is_mixed;
        const need_meta_w2 = d2.is_mixed or (w2_elide_layer != null);

        var plan_w1: ?CompactedProjPlan = if (need_meta_w1)
            try cfg.buildCompactedProjPlan(gpa, ep_len, d1.mixed_entries, d1.per_expert_data, d1.per_expert_scale, d1.rate_q4, null)
        else
            null;
        defer if (plan_w1) |*p| gpa.free(p.meta);

        var plan_w3: ?CompactedProjPlan = if (need_meta_w3)
            try cfg.buildCompactedProjPlan(gpa, ep_len, d3.mixed_entries, d3.per_expert_data, d3.per_expert_scale, d3.rate_q4, null)
        else
            null;
        defer if (plan_w3) |*p| gpa.free(p.meta);

        var plan_w2: ?CompactedProjPlan = if (need_meta_w2)
            try cfg.buildCompactedProjPlan(gpa, ep_len, d2.mixed_entries, d2.per_expert_data, d2.per_expert_scale, d2.rate_q4, w2_elide_layer)
        else
            null;
        defer if (plan_w2) |*p| gpa.free(p.meta);

        const b_w1d: u64 = if (plan_w1) |p| p.data_bytes else @as(u64, ep_len) * d1.per_expert_data;
        const b_w1s: u64 = if (plan_w1) |p| p.scale_bytes else @as(u64, ep_len) * d1.per_expert_scale;
        const b_w3d: u64 = if (plan_w3) |p| p.data_bytes else @as(u64, ep_len) * d3.per_expert_data;
        const b_w3s: u64 = if (plan_w3) |p| p.scale_bytes else @as(u64, ep_len) * d3.per_expert_scale;
        const b_w2d: u64 = if (plan_w2) |p| p.data_bytes else @as(u64, ep_len) * d2.per_expert_data;
        const b_w2s: u64 = if (plan_w2) |p| p.scale_bytes else @as(u64, ep_len) * d2.per_expert_scale;

        const off_w1d: u64 = 0;
        const off_w1s: u64 = std.mem.alignForward(u64, off_w1d + b_w1d, 256);
        const off_w3d: u64 = std.mem.alignForward(u64, off_w1s + b_w1s, 256);
        const off_w3s: u64 = std.mem.alignForward(u64, off_w3d + b_w3d, 256);
        const off_w2d: u64 = std.mem.alignForward(u64, off_w3s + b_w3s, 256);
        const off_w2s: u64 = std.mem.alignForward(u64, off_w2d + b_w2d, 256);
        var cursor: u64 = std.mem.alignForward(u64, off_w2s + b_w2s, 256);
        const off_meta_w1: u64 = if (need_meta_w1) blk: {
            const o = cursor;
            cursor = std.mem.alignForward(u64, cursor + meta_table_bytes, 256);
            break :blk o;
        } else 0;
        const off_meta_w3: u64 = if (need_meta_w3) blk: {
            const o = cursor;
            cursor = std.mem.alignForward(u64, cursor + meta_table_bytes, 256);
            break :blk o;
        } else 0;
        const off_meta_w2: u64 = if (need_meta_w2) blk: {
            const o = cursor;
            cursor = std.mem.alignForward(u64, cursor + meta_table_bytes, 256);
            break :blk o;
        } else 0;
        const layer_bytes: usize = @intCast(@max(cursor, 256));

        const buf = try cuda.DeviceBuffer.alloc(d, layer_bytes);
        errdefer {
            var bb = buf;
            bb.free();
        }

        if (plan_w1) |*p| {
            try upload.uploadCompactedProj(d, fds[d1.shard_idx], &d1, ep_lo, p, buf.ptr + off_w1d, buf.ptr + off_w1s, buf.ptr + off_meta_w1, stage);
        } else {
            try upload.uploadSliceFromFd(d, fds[d1.shard_idx], d1.data_off + @as(u64, ep_lo) * d1.per_expert_data, buf.ptr + off_w1d, b_w1d, stage);
            try upload.uploadSliceFromFd(d, fds[d1.shard_idx], d1.scale_off + @as(u64, ep_lo) * d1.per_expert_scale, buf.ptr + off_w1s, b_w1s, stage);
        }
        if (plan_w3) |*p| {
            try upload.uploadCompactedProj(d, fds[d3.shard_idx], &d3, ep_lo, p, buf.ptr + off_w3d, buf.ptr + off_w3s, buf.ptr + off_meta_w3, stage);
        } else {
            try upload.uploadSliceFromFd(d, fds[d3.shard_idx], d3.data_off + @as(u64, ep_lo) * d3.per_expert_data, buf.ptr + off_w3d, b_w3d, stage);
            try upload.uploadSliceFromFd(d, fds[d3.shard_idx], d3.scale_off + @as(u64, ep_lo) * d3.per_expert_scale, buf.ptr + off_w3s, b_w3s, stage);
        }
        if (plan_w2) |*p| {
            try upload.uploadCompactedProj(d, fds[d2.shard_idx], &d2, ep_lo, p, buf.ptr + off_w2d, buf.ptr + off_w2s, buf.ptr + off_meta_w2, stage);
            total_elided_w2_count += p.elided_count;
            total_elided_w2_bytes += p.elided_bytes;
        } else {
            try upload.uploadSliceFromFd(d, fds[d2.shard_idx], d2.data_off + @as(u64, ep_lo) * d2.per_expert_data, buf.ptr + off_w2d, b_w2d, stage);
            try upload.uploadSliceFromFd(d, fds[d2.shard_idx], d2.scale_off + @as(u64, ep_lo) * d2.per_expert_scale, buf.ptr + off_w2s, b_w2s, stage);
        }

        layers[li] = .{
            .buf = buf,
            .w1_data = buf.ptr + off_w1d,
            .w1_scale = buf.ptr + off_w1s,
            .w3_data = buf.ptr + off_w3d,
            .w3_scale = buf.ptr + off_w3s,
            .w2_data = buf.ptr + off_w2d,
            .w2_scale = buf.ptr + off_w2s,
            .meta_w1 = if (need_meta_w1) buf.ptr + off_meta_w1 else 0,
            .meta_w3 = if (need_meta_w3) buf.ptr + off_meta_w3 else 0,
            .meta_w2 = if (need_meta_w2) buf.ptr + off_meta_w2 else 0,
            .per_expert_data_w1 = d1.per_expert_data,
            .per_expert_data_w3 = d3.per_expert_data,
            .per_expert_data_w2 = d2.per_expert_data,
            .per_expert_scale_w1 = @intCast(d1.per_expert_scale),
            .per_expert_scale_w3 = @intCast(d3.per_expert_scale),
            .per_expert_scale_w2 = @intCast(d2.per_expert_scale),
            .rate_q4_w1 = if (plan_w1) |p| p.max_rate_q4 else d1.rate_q4,
            .rate_q4_w3 = if (plan_w3) |p| p.max_rate_q4 else d3.rate_q4,
            .rate_q4_w2 = if (plan_w2) |p| p.max_rate_q4 else d2.rate_q4,
            .min_rate_q4_w1 = if (plan_w1) |p| p.min_rate_q4 else d1.rate_q4,
            .min_rate_q4_w3 = if (plan_w3) |p| p.min_rate_q4 else d3.rate_q4,
            .min_rate_q4_w2 = if (plan_w2) |p| p.min_rate_q4 else d2.rate_q4,
            .sum_rate_q4_w1 = if (plan_w1) |p| p.sum_rate_q4 else @as(u64, ep_len) * d1.rate_q4,
            .sum_rate_q4_w3 = if (plan_w3) |p| p.sum_rate_q4 else @as(u64, ep_len) * d3.rate_q4,
            .sum_rate_q4_w2 = if (plan_w2) |p| p.sum_rate_q4 else @as(u64, ep_len) * d2.rate_q4,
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
        built_layers += 1;
        total_cold += layer_bytes;
    }
    // P11 (voltasm #42): evict full cold shard files (headers/metadata/readahead) from Linux VFS page cache after GPU
    for (fds[0..n_shards]) |fd| linux_fadv.drop(fd, 0, 0);
    const cold_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;

    dm.* = .{
        .gpa = gpa,
        .d = d,
        .cuda_ctx = ctx.handle,
        .num_layers = c.layers,
        .num_experts = c.experts,
        .world = world,
        .ep_lo = ep_lo,
        .ep_len = ep_len,
        .hidden = c.hidden,
        .inter = c.expert_width,
        .topk = c.topk,
        .swiglu_limit = c.swiglu_limit,
        .mode = parsed_mode,
        .hot_split = parsed_hot_split,
        .commit_mode = cfg.parseCommitModeEnv(),
        .freeze = env.read(bool, "TF_DSV41_DYNAMOE_FREEZE", false) catch false,
        .elide_pinned_w2 = pre_elide.active,
        .elided_w2_count = total_elided_w2_count,
        .elided_w2_bytes = total_elided_w2_bytes,
        .pin_pct = parsed_pin_pct,
        .stats_verbose = env.read(bool, "TF_DSV41_DYNAMOE_STATS", false) catch false,
        .async_tally = env.read(bool, "TF_DSV41_DYNAMOE_ASYNC_TALLY", false) catch false,
        .prefill_tally = env.read(bool, "TF_DSV41_DYNAMOE_PREFILL_TALLY", cfg.parseCommitModeEnv() == .prefill_sync) catch (cfg.parseCommitModeEnv() == .prefill_sync),
        .cold_weights_sha256 = hdr0.weights_sha256,
        .cold_source_sha256 = hdr0.source_sha256,
        .cold_total_bytes = total_cold,
        .layers = layers,
    };
    errdefer dm.deinit();

    // 3b. Optional compressed DSpark MTP routed experts (`moe_mtp*.sioq`, cold-only)
    if (c.mtp_layers > 0 and types.hasMtpPack(gpa, io, dir)) {
        try dm.loadMtpPack(io, dir, c, rank, world, stage);
    }

    // 4. Optional SIOQHI01 hot lossless MXFP4 companion for rank r's owned experts
    if (dm.mode != .off) {
        try dm.initHotCompanion(ctx, dir, stage, plan_link, &pre_elide);
    }

    // Compute true mean bpw & per-projection rate_q4 ranges across all layers & experts
    var sum_rq4: u64 = 0;
    var min_w1: u32 = std.math.maxInt(u32);
    var max_w1: u32 = 0;
    var min_w3: u32 = std.math.maxInt(u32);
    var max_w3: u32 = 0;
    var min_w2: u32 = std.math.maxInt(u32);
    var max_w2: u32 = 0;
    for (layers) |lv| {
        sum_rq4 += lv.sum_rate_q4_w1 + lv.sum_rate_q4_w3 + lv.sum_rate_q4_w2;
        min_w1 = @min(min_w1, lv.min_rate_q4_w1);
        max_w1 = @max(max_w1, lv.rate_q4_w1);
        min_w3 = @min(min_w3, lv.min_rate_q4_w3);
        max_w3 = @max(max_w3, lv.rate_q4_w3);
        min_w2 = @min(min_w2, lv.min_rate_q4_w2);
        max_w2 = @max(max_w2, lv.rate_q4_w2);
    }
    const mean_bpw: f64 = @as(f64, @floatFromInt(sum_rq4)) / (12.0 * @as(f64, @floatFromInt(layers.len)) * @as(f64, @floatFromInt(ep_len)));
    const avail_log: u64 = dm.avail_gib_at_boot orelse 0;

    std.log.info(
        "dsv41 cuda sioq-dynamoe: rank {d}/{d} EP=[{d}..{d}) | cold {s} {d:.2} GiB ({d:.0} ms, mean_bpw={d:.2}, rate_q4 w1={d}..{d} w3={d}..{d} w2={d}..{d}, state={d}b, elided_w2={d}/{d:.2} GiB) | avail={d} GiB -> hot_gib={d} GiB mode={s} split={s} ({d} triple + {d} down + {d} staging, {d:.2} GiB)",
        .{
            rank,
            world,
            ep_lo,
            ep_lo + ep_len,
            if (any_mixed) "MixedK-CPT" else "CPT-I8/CurveTQ",
            @as(f64, @floatFromInt(total_cold)) / (1024.0 * 1024.0 * 1024.0),
            cold_ms,
            mean_bpw,
            min_w1,
            max_w1,
            min_w3,
            max_w3,
            min_w2,
            max_w2,
            layers[0].state_bits_w1,
            dm.elided_w2_count,
            @as(f64, @floatFromInt(dm.elided_w2_bytes)) / (1024.0 * 1024.0 * 1024.0),
            avail_log,
            dm.chosen_hot_gib,
            @tagName(dm.mode),
            @tagName(dm.hot_split),
            dm.slab_layout.triple_active,
            dm.slab_layout.down_active,
            dm.slab_layout.staging,
            @as(f64, @floatFromInt(dm.slab_layout.pool_bytes)) / (1024.0 * 1024.0 * 1024.0),
        },
    );
    return dm;
}
