//! Environment parsing, memory sizing, and compaction planning for CUDA SiOQ-DynaMoE.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const tp = @import("tp");
const env = @import("sys").environment;
const sioq = core.sioq_v098_types;
const lru = core.sioq_dynamoe_lru;
const dk = @import("dsv41_kernels");
const types = @import("sioq_dynamoe_cuda_types.zig");
const Mode = types.Mode;
const CommitMode = types.CommitMode;
const CptExpertMeta = dk.release.sioq.CptExpertMeta;
const CPT_EXPERT_ELIDED_OFF = dk.release.sioq.CPT_EXPERT_ELIDED_OFF;
const quiet = builtin.is_test;

pub fn parseHotSplitEnv() lru.HotSplit {
    const idx = env.read(u32, "TF_DSV41_DYNAMOE_HOT_SPLIT", 0) catch 0;
    return switch (idx) {
        1, 2 => .triple,
        3, 4 => .down,
        else => .hybrid21,
    };
}

pub fn parseModeEnv() Mode {
    const idx = env.read(u32, "TF_DSV41_DYNAMOE_MODE", 0) catch 0;
    return switch (idx) {
        1, 2 => .static,
        3 => .pinned,
        4, 5, 6 => .off,
        else => .adaptive,
    };
}

pub fn parseCommitModeEnv() CommitMode {
    const idx = env.read(u32, "TF_DSV41_DYNAMOE_COMMIT", 0) catch 0;
    return if (idx == 1) .prefill_sync else .async;
}

pub fn parsePinPctEnv(mode: Mode) u32 {
    if (mode == .pinned or mode == .static) return 100;
    const v = env.read(u32, "TF_DSV41_DYNAMOE_PIN_PCT", 70) catch 70;
    return @min(v, 100);
}

pub fn readMemAvailableGibForCtx(ctx: ?*const cuda.Context) ?u64 {
    const budget = @import("kv").budget;
    if (budget.meminfoCounting()) |mi| {
        const avail_bytes = if (ctx) |c| blk: {
            const integrated = (c.attribute(.integrated) catch 0) != 0;
            const dev_free: u64 = if (c.memInfo()) |dev| dev.free else |_| 0;
            break :blk budget.integratedAvailable(mi, dev_free, integrated);
        } else mi.available;
        return avail_bytes >> 30;
    } else |_| {}
    const fd = c_io.open("/proc/meminfo", O_RDONLY);
    if (fd < 0) return null;
    defer _ = c_io.close(fd);
    var buf: [4096]u8 = undefined;
    const n = c_io.pread(fd, &buf, buf.len, 0);
    if (n <= 0) return null;
    const text = buf[0..@intCast(n)];
    const key = "MemAvailable:";
    const pos = std.mem.indexOf(u8, text, key) orelse return null;
    var rest: []const u8 = text[pos + key.len ..];
    const nl = std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
    rest = std.mem.trim(u8, rest[0..nl], " \t\r");
    const sp = std.mem.indexOfAny(u8, rest, " \t") orelse rest.len;
    const kib = std.fmt.parseInt(u64, rest[0..sp], 10) catch return null;
    return kib / (1024 * 1024);
}

pub fn parseCarveoutGibEnv() u64 {
    const enabled = env.read(bool, "TF_CUDA_CARVEOUT", false) catch false;
    if (!enabled) return 0;
    const mib = env.read(u64, "TF_CUDA_CARVEOUT_MIB", 2048) catch 2048;
    return (mib + 1023) / 1024;
}

/// Auto-size hot MXFP4 pool from post-cold MemAvailable (after trunk + cold CPT upload, before KV + graphs). When
pub fn computeAutoHotGib(avail_gib: u64, carve_gib: u64) u64 {
    const kv_reserve_gib: u64 = 3 -| @min(carve_gib, @as(u64, 2));
    const runtime_floor_gib: u64 = 14;
    const post_cold_reserve: u64 = kv_reserve_gib + runtime_floor_gib;
    if (avail_gib > post_cold_reserve + 8) {
        return @min(avail_gib - post_cold_reserve, @as(u64, 20));
    }
    return 8;
}

pub fn parseHotGibStr(raw_opt: ?[]const u8, avail_gib: ?u64, carve_gib: u64) !u64 {
    if (raw_opt) |raw| {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (s.len > 0 and !std.ascii.eqlIgnoreCase(s, "auto")) {
            return std.fmt.parseInt(u64, s, 10) catch {
                if (!quiet) std.log.err("dsv41 cuda sioq-dynamoe: invalid TF_DSV41_DYNAMOE_HOT_GIB='{s}' (expected whole integer GiB or 'auto')", .{s});
                return error.InvalidHotGib;
            };
        }
    }
    if (avail_gib) |ag| {
        return computeAutoHotGib(ag, carve_gib);
    }
    // Safe fallback when /proc/meminfo is unavailable.
    return 10;
}

pub fn parseHotGibEnv(ctx: ?*const cuda.Context, avail_gib_out: ?*?u64) !u64 {
    const avail = readMemAvailableGibForCtx(ctx);
    if (avail_gib_out) |p| p.* = avail;
    const raw_opt: ?[]const u8 = env.path("TF_DSV41_DYNAMOE_HOT_GIB", env.Process.get(.{}, "TF_DSV41_DYNAMOE_HOT_GIB")) catch null;
    return parseHotGibStr(raw_opt, avail, parseCarveoutGibEnv());
}

/// Synchronize chosen hot pool GiB across TP ranks via global minimum over PlanLink (mirrors session_budget.agree).
pub fn agreeMinHotGib(plan_link: ?*tp.planlink.PlanLink, local_gib: u64) !u64 {
    const pl = plan_link orelse return local_gib;
    if (pl.world <= 1) return local_gib;
    const timeout_ns: u64 = 180 * std.time.ns_per_s;
    const deadline = tp.sock.nowNs() + timeout_ns;
    if (pl.rank == 0) {
        var agreed = local_gib;
        for (1..pl.world) |r| {
            var peer: [1]i64 = undefined;
            try tp.sock.recvExact(pl.fds[r], std.mem.sliceAsBytes(&peer), deadline);
            const pg: u64 = @bitCast(peer[0]);
            agreed = @min(agreed, pg);
        }
        const out = [_]i64{@bitCast(agreed)};
        for (1..pl.world) |r| {
            try tp.sock.sendBefore(pl.fds[r], std.mem.sliceAsBytes(&out), deadline);
        }
        return agreed;
    } else {
        const mine = [_]i64{@bitCast(local_gib)};
        try tp.sock.sendBefore(pl.fds[0], std.mem.sliceAsBytes(&mine), deadline);
        var res: [1]i64 = undefined;
        try tp.sock.recvExact(pl.fds[0], std.mem.sliceAsBytes(&res), deadline);
        return @bitCast(res[0]);
    }
}

pub fn isSupportedRateQ4(rate_q4: u32) bool {
    return rate_q4 >= 4 and rate_q4 <= 16 and rate_q4 != 15;
}

/// Even-only rate_q4 set accepted in `SIOQ_TIER_MIXED_EXPERT_BANK (14)` banks: `{4, 6, 8, 10, 12}`.
pub fn isSupportedMixedRateQ4(rate_q4: u32) bool {
    return switch (rate_q4) {
        4, 6, 8, 10, 12 => true,
        else => false,
    };
}

/// Exact packed trellis data bytes for one expert of shape `(rows, cols)` at quarter-step `rate_q4`.
pub fn expectedExpertDataBytes(rows: u32, cols: u32, rate_q4: u32) u64 {
    return (@as(u64, rows) / 32) * @as(u64, cols) * @as(u64, rate_q4);
}

/// Minimum exact trellis scale bytes for one expert of shape `(rows, cols)` under `scale_mode`.
pub fn expectedExpertScaleBytes(rows: u32, cols: u32, scale_mode: u32) !u64 {
    if ((rows & 127) != 0 or (cols & 127) != 0) return error.BadExpertShape;
    const tr_cnt: u64 = rows / 128;
    const tc_cnt: u64 = cols / 128;
    return switch (scale_mode) {
        @backingInt(sioq.ScaleMode.tile128_fp16) => tr_cnt * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_g128_f16) => @as(u64, rows) * tc_cnt * 2,
        @backingInt(sioq.ScaleMode.trellis_row_u4_g128) => @as(u64, rows) * (2 + ((tc_cnt + 1) >> 1)),
        else => error.Unsupported,
    };
}

/// Fail-closed gate for `TF_DSV41_DYNAMOE_ELIDE_PINNED_W2=1`: elision is strictly permitted ONLY in `MODE=pinned`.
pub fn validateElidePinnedW2(elide_requested: bool, mode: Mode) !bool {
    if (!elide_requested) return false;
    if (mode != .pinned) {
        if (!quiet) std.log.err(
            "dsv41 cuda sioq-dynamoe: TF_DSV41_DYNAMOE_ELIDE_PINNED_W2=1 requires TF_DSV41_DYNAMOE_MODE=pinned (got mode={s})",
            .{@tagName(mode)},
        );
        return error.ElideRequiresPinnedMode;
    }
    return true;
}

/// Fail-closed parser & validator for `SIOQ_TIER_MIXED_EXPERT_BANK (14)` per-expert aux table
pub fn parseMixedExpertAux(
    gpa: std.mem.Allocator,
    aux_raw: []const u8,
    num_experts: u32,
    ep_lo: u32,
    ep_len: u32,
    rows: u32,
    cols: u32,
    layer_cb: u32,
    scale_mode: u32,
    td_data_bytes: u64,
    td_scale_bytes: u64,
) ![]sioq.ExpertTierEntry {
    const entry_sz = @sizeOf(sioq.ExpertTierEntry);
    const want_aux_bytes = std.math.mul(usize, num_experts, entry_sz) catch return error.BadSioqHeader;
    if (num_experts == 0 or ep_len == 0 or aux_raw.len != want_aux_bytes) return error.BadSioqHeader;
    if (@as(u64, ep_lo) + @as(u64, ep_len) > num_experts) return error.BadExpertShape;

    const min_scale = try expectedExpertScaleBytes(rows, cols, scale_mode);
    const out = try gpa.alloc(sioq.ExpertTierEntry, ep_len);
    errdefer gpa.free(out);

    for (0..ep_len) |loc| {
        const global_e: u32 = ep_lo + @as(u32, @intCast(loc));
        var ent: sioq.ExpertTierEntry = undefined;
        @memcpy(std.mem.asBytes(&ent), aux_raw[@as(usize, global_e) * entry_sz ..][0..entry_sz]);
        if (ent.expert_id != global_e) return error.BadSioqHeader;
        if (ent.sub_tier != @backingInt(sioq.Tier.trellis_i8)) return error.Unsupported;
        if (!isSupportedMixedRateQ4(ent.rate_q4)) return error.Unsupported;
        if (ent.codebook != layer_cb) return error.Unsupported;
        if ((ent.data_rel_off & 127) != 0) return error.BadSioqHeader;
        const want_data = expectedExpertDataBytes(rows, cols, ent.rate_q4);
        if (@as(u64, ent.data_bytes) != want_data) return error.BadSioqHeader;
        const data_end = std.math.add(u64, ent.data_rel_off, ent.data_bytes) catch return error.BadSioqHeader;
        if (data_end > td_data_bytes) return error.BadSioqHeader;
        if ((ent.scale_rel_off & 1) != 0 or @as(u64, ent.scale_bytes) < min_scale) return error.BadSioqHeader;
        const scale_end = std.math.add(u64, ent.scale_rel_off, ent.scale_bytes) catch return error.BadSioqHeader;
        if (scale_end > td_scale_bytes) return error.BadSioqHeader;
        out[loc] = ent;
    }
    return out;
}

pub const CompactedProjPlan = struct {
    meta: []CptExpertMeta,
    data_bytes: u64,
    scale_bytes: u64,
    min_rate_q4: u32,
    max_rate_q4: u32,
    sum_rate_q4: u64,
    elided_count: u32,
    elided_bytes: u64,
    contiguous_data: bool,
    contiguous_scale: bool,
};

/// Build compacted per-local-slot `CptExpertMeta[ep_len]` (offsets relative to rank's slice start) for either a
pub fn buildCompactedProjPlan(
    gpa: std.mem.Allocator,
    ep_len: u32,
    mixed_entries: ?[]const sioq.ExpertTierEntry,
    uniform_data_bytes: u64,
    uniform_scale_bytes: u64,
    uniform_rate_q4: u16,
    elided_mask: ?[]const bool,
) !CompactedProjPlan {
    if (ep_len == 0) return error.BadExpertShape;
    if (mixed_entries) |me| {
        if (me.len != ep_len) return error.BadExpertShape;
    }
    if (elided_mask) |em| {
        if (em.len != ep_len) return error.BadExpertShape;
    }

    const meta = try gpa.alloc(CptExpertMeta, ep_len);
    errdefer gpa.free(meta);

    var cur_data: u64 = 0;
    var cur_scale: u64 = 0;
    var min_r: u32 = std.math.maxInt(u32);
    var max_r: u32 = 0;
    var sum_r: u64 = 0;
    var elided_count: u32 = 0;
    var elided_bytes: u64 = 0;
    var contig_data = true;
    var contig_scale = true;
    const base_disk_data: u64 = if (mixed_entries) |me| me[0].data_rel_off else 0;
    const base_disk_scale: u64 = if (mixed_entries) |me| me[0].scale_rel_off else 0;

    for (0..ep_len) |loc| {
        const d_len: u64 = if (mixed_entries) |me| me[loc].data_bytes else uniform_data_bytes;
        const s_len: u64 = if (mixed_entries) |me| me[loc].scale_bytes else uniform_scale_bytes;
        const r_q4: u16 = if (mixed_entries) |me| me[loc].rate_q4 else uniform_rate_q4;
        const flags: u16 = if (mixed_entries) |me| me[loc].flags else 0;

        min_r = @min(min_r, r_q4);
        max_r = @max(max_r, r_q4);
        sum_r += r_q4;

        const is_elided = if (elided_mask) |em| em[loc] else false;
        if (is_elided) {
            meta[loc] = .{
                .data_off = CPT_EXPERT_ELIDED_OFF,
                .scale_off = 0,
                .rate_q4 = r_q4,
                .flags = flags,
            };
            elided_count += 1;
            elided_bytes += d_len + s_len;
            contig_data = false;
            contig_scale = false;
        } else {
            const d_off = std.mem.alignForward(u64, cur_data, 128);
            const s_off = std.mem.alignForward(u64, cur_scale, 16);
            if (s_off > std.math.maxInt(u32)) return error.Overflow;
            meta[loc] = .{
                .data_off = d_off,
                .scale_off = @intCast(s_off),
                .rate_q4 = r_q4,
                .flags = flags,
            };
            if (mixed_entries) |me| {
                if (me[loc].data_rel_off != base_disk_data + d_off) contig_data = false;
                if (me[loc].scale_rel_off != base_disk_scale + s_off) contig_scale = false;
            } else {
                if (@as(u64, loc) * uniform_data_bytes != d_off) contig_data = false;
                if (@as(u64, loc) * uniform_scale_bytes != s_off) contig_scale = false;
            }
            cur_data = d_off + d_len;
            cur_scale = s_off + s_len;
        }
    }

    return .{
        .meta = meta,
        .data_bytes = cur_data,
        .scale_bytes = cur_scale,
        .min_rate_q4 = min_r,
        .max_rate_q4 = max_r,
        .sum_rate_q4 = sum_r,
        .elided_count = elided_count,
        .elided_bytes = elided_bytes,
        .contiguous_data = contig_data,
        .contiguous_scale = contig_scale,
    };
}
