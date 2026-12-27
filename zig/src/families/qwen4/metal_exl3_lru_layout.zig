//! Checked layout, pool sizing, and admission estimation for Qwen4 Metal EXL3 streaming experts.
const std = @import("std");
const cfg = @import("config.zig");
const moe_quant = @import("moe_quant.zig");
const st = @import("core").safetensors;
const Reader = @import("reader.zig").Reader;

pub const page_bytes: usize = 16384;
pub const target_chunk_bytes: usize = 32 * 1024 * 1024;

pub fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

pub fn alignUpChecked(v: usize, align_bytes: usize) !usize {
    const add = try std.math.add(usize, v, align_bytes - 1);
    return (add / align_bytes) * align_bytes;
}

pub fn align16Checked(v: usize) !usize {
    return alignUpChecked(v, 16);
}

pub const ExpertDesc = extern struct {
    trellis: u64,
    su: u64,
    sv: u64,
    bias: u64 = 0,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    has_bias: u32 = 0,
    reserved: u32 = 0,
};

pub const LruStats = struct {
    slots_used: u64 = 0,
    slots_total: u64 = 0,
    cache_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    io_ns: u64 = 0,
    resident_all: bool = true,
};

pub const ProjInfo = struct {
    trellis: st.Entry,
    su: st.Entry,
    sv: st.Entry,
    su_name: []const u8,
    sv_name: []const u8,
    halves: u32,
    codebook: u32,
    su_signs: u32,
    sv_signs: u32,
    tile_k_stride: u64,
    tile_n_stride: u64,
};

pub const LayoutStats = struct {
    weight_bytes: usize,
    max_expert_bytes: usize,
    max_proj_bytes: usize,
};

pub const PoolPlan = struct {
    slot_bytes: usize,
    slots_per_chunk: usize,
    num_chunks: usize,
    total_slots: usize,
    chunk_bytes: usize,
    chunk_alloc_bytes: usize,
    total_bytes: usize,
};

pub fn defaultCb(c: *const cfg.Config) u32 {
    return switch (c.quant.exl3_codebook) {
        .inst3 => 0,
        .mcg => 1,
        .mul1 => 2,
    };
}

pub fn inspectProj(header: st.Header, stem: []const u8, k: usize, n: usize, default_cb: u32, p: *cfg.Problem) !ProjInfo {
    var b: [256]u8 = undefined;
    const t_name = try std.fmt.bufPrint(&b, "{s}.trellis", .{stem});
    const te = header.get(t_name) orelse return p.reject(t_name);
    if (te.dtype != .i16 or te.rank != 3 or te.shape[0] != k / 16 or te.shape[1] != n / 16 or te.shape[2] == 0 or te.shape[2] % 8 != 0)
        return p.reject(t_name);
    const halves: u32 = @intCast(te.shape[2] / 8);
    if (halves < 2 or halves > 16) return p.reject(t_name);
    var sb_u: [256]u8 = undefined;
    const su_h = try std.fmt.bufPrint(&sb_u, "{s}.suh", .{stem});
    const su_s = try std.fmt.bufPrint(&b, "{s}.su", .{stem});
    const su_info = if (header.get(su_h)) |e| .{ e, su_h, false } else if (header.get(su_s)) |e| .{ e, su_s, true } else return p.reject(su_h);
    var sb_v: [256]u8 = undefined;
    const sv_h = try std.fmt.bufPrint(&sb_v, "{s}.svh", .{stem});
    const sv_s = try std.fmt.bufPrint(&b, "{s}.sv", .{stem});
    const sv_info = if (header.get(sv_h)) |e| .{ e, sv_h, false } else if (header.get(sv_s)) |e| .{ e, sv_s, true } else return p.reject(sv_h);
    const su_ok = if (su_info[2]) (su_info[0].rank == 1 and su_info[0].shape[0] == k / 16) else (su_info[0].dtype == .f16 and su_info[0].rank == 1 and su_info[0].shape[0] == k);
    const sv_ok = if (sv_info[2]) (sv_info[0].rank == 1 and sv_info[0].shape[0] == n / 16) else (sv_info[0].dtype == .f16 and sv_info[0].rank == 1 and sv_info[0].shape[0] == n);
    if (!su_ok) return p.reject(su_info[1]);
    if (!sv_ok) return p.reject(sv_info[1]);
    var cb_buf: [256]u8 = undefined;
    const cb: u32 = if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mul1", .{stem})))
        2
    else if (header.contains(try std.fmt.bufPrint(&cb_buf, "{s}.mcg", .{stem})))
        1
    else
        default_cb;
    const tile_n_stride: u64 = @as(u64, te.shape[2]) * 2;
    const tile_k_stride: u64 = @as(u64, te.shape[1]) * tile_n_stride;
    return .{
        .trellis = te,
        .su = su_info[0],
        .sv = sv_info[0],
        .su_name = if (su_info[2]) "su" else "suh",
        .sv_name = if (sv_info[2]) "sv" else "svh",
        .halves = halves,
        .codebook = cb,
        .su_signs = @intFromBool(su_info[2]),
        .sv_signs = @intFromBool(sv_info[2]),
        .tile_k_stride = tile_k_stride,
        .tile_n_stride = tile_n_stride,
    };
}

pub fn measureLayout(reader: *const Reader, c: *const cfg.Config, p: *cfg.Problem) !LayoutStats {
    try moe_quant.geometry(c);
    const pre = reader.namespace.prefix();
    var weight_bytes: usize = 0;
    var max_expert_bytes: usize = 0;
    var max_proj_bytes: usize = 0;
    for (0..c.layers) |l| {
        var slab: usize = 0;
        for (0..c.experts) |e| {
            var exp_b: usize = 0;
            var stem: [200]u8 = undefined;
            for ([_]struct { []const u8, usize, usize }{
                .{ "gate_proj", c.hidden, c.intermediate },
                .{ "up_proj", c.hidden, c.intermediate },
                .{ "down_proj", c.intermediate, c.hidden },
            }) |spec| {
                const s = try std.fmt.bufPrint(&stem, "{s}layers.{d}.mlp.experts.{d}.{s}", .{ pre, l, e, spec[0] });
                const info = try inspectProj(reader.header, s, spec[1], spec[2], defaultCb(c), p);
                const tlen = info.trellis.end - info.trellis.begin;
                if (tlen > max_proj_bytes) max_proj_bytes = tlen;
                const proj_b = try std.math.add(usize, try align16Checked(tlen), try std.math.add(usize, try align16Checked(info.su.end - info.su.begin), try align16Checked(info.sv.end - info.sv.begin)));
                exp_b = try std.math.add(usize, exp_b, proj_b);
            }
            exp_b = try align16Checked(exp_b);
            if (exp_b > max_expert_bytes) max_expert_bytes = exp_b;
            slab = try std.math.add(usize, slab, exp_b);
        }
        weight_bytes = try std.math.add(usize, weight_bytes, try align16Checked(slab));
    }
    return .{ .weight_bytes = weight_bytes, .max_expert_bytes = max_expert_bytes, .max_proj_bytes = max_proj_bytes };
}

pub fn usesStreaming(weight_bytes: usize, cache_bytes: u64) bool {
    return cache_bytes > 0 and cache_bytes < weight_bytes;
}

/// Unified checked chunk/page pool calculation shared by admission estimation and Cache.init allocation.
pub fn planPool(experts: usize, slot_bytes: usize, cache_bytes: u64) !PoolPlan {
    if (experts == 0 or slot_bytes == 0) return error.Qwen4RouterShape;
    const clamped: usize = @intCast(@min(cache_bytes, std.math.maxInt(usize)));
    const want_slots = @max(experts, clamped / slot_bytes);
    const slots_per_chunk = @min(want_slots, @max(@as(usize, 1), target_chunk_bytes / slot_bytes));
    const num_chunks = try std.math.divCeil(usize, want_slots, slots_per_chunk);
    const total_slots = try std.math.mul(usize, num_chunks, slots_per_chunk);
    const chunk_bytes = try std.math.mul(usize, slots_per_chunk, slot_bytes);
    const chunk_alloc_bytes = try alignUpChecked(chunk_bytes, page_bytes);
    const total_bytes = try std.math.mul(usize, num_chunks, chunk_alloc_bytes);
    return .{
        .slot_bytes = slot_bytes,
        .slots_per_chunk = slots_per_chunk,
        .num_chunks = num_chunks,
        .total_slots = total_slots,
        .chunk_bytes = chunk_bytes,
        .chunk_alloc_bytes = chunk_alloc_bytes,
        .total_bytes = total_bytes,
    };
}

pub fn descriptorBytes(layers: usize, experts: usize) !usize {
    const per_proj = try std.math.mul(usize, experts, @sizeOf(ExpertDesc));
    const per_layer = try align16Checked(try std.math.mul(usize, per_proj, 3));
    return std.math.mul(usize, layers, per_layer);
}

/// Scratch bytes needed for EXL3 MoE intermediate rotations, FP32 dot sums, and NAX expert buckets at `rows`.
pub fn scratchBytes(c: *const cfg.Config, rows: usize) !usize {
    const pairs = try std.math.mul(usize, rows, c.top_k);
    const gu_rot = try align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.hidden, 2)));
    const gu_sums = try align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.intermediate, 4)));
    const act_rot = try align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.intermediate, 2)));
    const dn_sums = try align16Checked(try std.math.mul(usize, pairs, try std.math.mul(usize, c.hidden, 4)));
    const stage1 = try std.math.add(usize, try std.math.mul(usize, gu_rot, 2), try std.math.mul(usize, gu_sums, 2));
    const b_tiles = try align16Checked(try std.math.mul(usize, pairs, 16));
    const b_idx = try std.math.mul(usize, try align16Checked(try std.math.mul(usize, pairs, 4)), 2);
    const buckets = try std.math.add(usize, try std.math.add(usize, b_tiles, b_idx), 16);
    return try std.math.add(usize, try std.math.add(usize, try std.math.add(usize, act_rot, @max(stage1, dn_sums)), buckets), 256);
}

pub fn bytesBudgeted(reader: *const Reader, c: *const cfg.Config, scratch_bytes: usize, cache_bytes: u64, p: *cfg.Problem) !usize {
    if (c.experts == 0) return 0;
    const m = try measureLayout(reader, c, p);
    const all_desc = try descriptorBytes(c.layers, c.experts);
    if (!usesStreaming(m.weight_bytes, cache_bytes)) {
        return try std.math.add(usize, try std.math.add(usize, m.weight_bytes, all_desc), scratch_bytes);
    }
    const pool = try planPool(c.experts, m.max_expert_bytes, cache_bytes);
    return try std.math.add(usize, try std.math.add(usize, pool.total_bytes, all_desc), scratch_bytes);
}

/// Auto-size streaming EXL3 cache to fill remaining budget slack when `expert_cache_bytes == maxInt(u64)`.
pub fn resolveCacheBytes(c: *const cfg.Config, kind: @import("native_admission.zig").Backend, base_bytes: u64, o: @import("native_admission.zig").Options, emb: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    if (o.expert_cache_bytes != std.math.maxInt(u64)) return o.expert_cache_bytes;
    return @max(@as(u64, 256 * 1024 * 1024), try budgetSlack(c, kind, base_bytes, o, emb, p));
}

/// What `o.budget` leaves for any bounded expert cache beside everything else, less a 160 MiB margin.
pub fn budgetSlack(c: *const cfg.Config, kind: @import("native_admission.zig").Backend, base_bytes: u64, o: @import("native_admission.zig").Options, emb: @import("input_embedding.zig").Bytes, p: *cfg.Problem) !u64 {
    var probe_opts = o;
    probe_opts.budget = std.math.maxInt(u64);
    probe_opts.embedding = emb;
    const base_plan = try @import("native_admission.zig").Plan.make(c, kind, base_bytes, probe_opts, p);
    const non_expert = base_plan.device + (if (o.shared_pool) emb.pinned else 0);
    return o.budget -| non_expert -| (160 * 1024 * 1024);
}
