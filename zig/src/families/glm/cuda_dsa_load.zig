//! A DSA layer's load (weights.load's dsa): GLM-5.3-Flash's gated pooled indexer, full GLM-5.3's roped or shared one.
const std = @import("std");
const cuda = @import("cuda");
const formats = @import("cuda_formats.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const sparse = @import("cuda_sparse.zig");
const mul1 = @import("cuda_mul1_load.zig");
const projection = @import("cuda_proj.zig");
const shard = @import("cuda_shard.zig");
const mm = @import("cuda_mm.zig");

/// What a split [q_a | kv_a] is stored as: either keeps its K slices at a rank's width.
const split_wants: []const formats.Format = &.{ .bf16, .mxfp8 };

/// Refuse column targets no split reads from checkpoint headers before layer allocation or upload; off adds no queries.
pub fn preflightColumns(L: anytype, ids: []const u32) !void {
    if (!L.w.share.dsa_columns) return;
    const c = &L.w.config;
    for (ids) |i| {
        if (i >= c.layers) return error.BadLayer;
        if (c.kind(i) != .mla) continue;
        const q = try stored(L, i, "q_a_proj", split_wants);
        const kv = try stored(L, i, "kv_a_proj_with_mqa", split_wants);
        if (q != kv) { // only a rank that stacks both would see it, and mid-load
            if (!@import("builtin").is_test) std.log.err("{s}layers.{d}.self_attn: q_a_proj stored as {t}, kv_a_proj_with_mqa as {t}; a split needs one format", .{ L.prefix, i, q, kv });
            return error.UnreadableFormat;
        }
        if (!c.dsa and !c.shared.isSet(i)) _ = try stored(L, i, "indexer.wq_b", &.{.bf16});
    }
}

/// The one of `wants` that layer `i`'s attention module `rel` is stored as, or it is refused by name.
fn stored(L: anytype, i: u32, comptime rel: []const u8, wants: []const formats.Format) !formats.Format {
    var buf: [192]u8 = undefined;
    return L.formatOne(L.ck, try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn." ++ rel, .{ L.prefix, i }), wants);
}

/// weights.load's dsa(i) (latent): [q_a | kv_a], norms, q_b by heads, kv_b as wk/wv (AbsorbW), o by cols, indexer.
pub fn dsa(L: anytype, i: u32) !dsa_block.Layer {
    const c = &L.w.config;
    const h = L.w.share.mla;
    const qk = c.nope;
    const mtp = i == c.layers;
    const wants: []const formats.Format = &.{ .bf16, .fp8_pb, .mxfp8 }; // MXFP8 on the lane as stored, kv_b widened exactly
    var kb: [96]u8 = undefined;
    const kv_name = try std.fmt.bufPrint(&kb, "{s}layers.{d}.self_attn.kv_b_proj", .{ L.prefix, i });
    const fitq = @hasField(@TypeOf(L.*), "fitq") and L.fitq != null;
    const kv_mx = !fitq and (try L.get("layers.{d}.self_attn.kv_b_proj.weight", .{i})).dtype == .f8_e4m3;
    if (!fitq) try L.format("layers.{d}.self_attn.kv_b_proj", .{i}, if (kv_mx) .mxfp8 else .bf16);
    const kv_wide: ?formats.mxfp8.Mxfp8 = if (kv_mx) try formats.mxfp8.Mxfp8.read(L.ck, kv_name) else null;
    const columns = L.w.share.dsa_columns and !mtp;
    const ps: ?shard.Span = if (columns) try shard.Share.outputColumns(c.q_lora + c.latentRow(), L.w.share.rank, L.w.share.world) else null;
    var proj_parts: [2]formats.Part = undefined;
    const proj_count = projectionParts(ps, c.q_lora, &proj_parts);
    const proj = blk: {
        if (fitq) { // route by the record's stored kind: packed runs beside, exact takes the plain cut
            var nb: [128]u8 = undefined;
            const r = try L.fitq.?.record(try std.fmt.bufPrint(&nb, "{s}layers.{d}.self_attn.q_a_proj.weight", .{ L.prefix, i }));
            if (r.kind != .@"packed") break :blk try formats.cutProj(L, L.prefix, i, proj_parts[0..proj_count], if (ps != null) split_wants else wants, "layers.{d}.dsa.proj");
            break :blk try @import("cuda_fitq_load.zig").beside(L, L.fitq.?, "layers.{d}.self_attn.q_a_proj", "layers.{d}.self_attn.kv_a_proj_with_mqa", .{i}, c.hidden, c.q_lora, c.latentRow());
        } else if (c.exl3_mul1 and ps == null) break :blk try mul1.pair(L, "layers.{d}.self_attn.q_a_proj", "layers.{d}.self_attn.kv_a_proj_with_mqa", .{i}, c.hidden, c.q_lora, c.kv_lora);
        break :blk try formats.cutProj(L, L.prefix, i, proj_parts[0..proj_count], if (ps != null) split_wants else wants, "layers.{d}.dsa.proj");
    };
    try L.whole(try L.get("layers.{d}.self_attn.q_a_layernorm.weight", .{i}), .bf16);
    const q_norm = try L.put("layers.{d}.dsa.q_norm", .{i});
    try L.whole(try L.get("layers.{d}.self_attn.kv_a_layernorm.weight", .{i}), .bf16);
    const kv_norm = try L.put("layers.{d}.dsa.kv_norm", .{i});
    const qh = qk + c.rope; // a q head's rows: its latent-path dims, then its roped ones
    const q_b: projection.Proj = if (c.exl3_mul1) .{ .exl3 = try mul1.cut(L, "layers.{d}.self_attn.q_b_proj", .{i}, c.q_lora, c.mla_heads * qh, .{ .lo = 0, .hi = c.q_lora }, .{ .lo = h.lo * qh, .hi = h.hi * qh }) } else try formats.cutProj(L, L.prefix, i, &.{.{ .rel = "self_attn.q_b_proj", .rows = .{ h.lo * qh, h.hi * qh } }}, wants, "layers.{d}.dsa.q_b");
    const per = qk + c.v_dim; // a head's kv_b rows: its keys, then its values
    const total = c.mla_heads * per;
    const wk = blk: {
        if (fitq) { // the packed record's rows, decoded and un-rotated on the host once
            var nb: [96]u8 = undefined;
            const wname = try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.kv_b_proj.weight", .{i});
            const fitq_load = @import("cuda_fitq_load.zig");
            for (h.lo..h.hi) |head| try fitq_load.absorbRows(L, L.fitq.?, wname, head * per, head * per + qk);
            break :blk try L.put("layers.{d}.dsa.absorb.wk", .{i});
        }
        const kv_b = try L.get("layers.{d}.self_attn.kv_b_proj.weight", .{i});
        for (h.lo..h.hi) |head| try absorbRows(L, kv_wide, kv_b, kv_name, head * per, head * per + qk, total);
        break :blk try L.put("layers.{d}.dsa.absorb.wk", .{i});
    };
    const wv = blk: {
        if (fitq) {
            var nb: [96]u8 = undefined;
            const wname = try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.kv_b_proj.weight", .{i});
            const fitq_load = @import("cuda_fitq_load.zig");
            for (h.lo..h.hi) |head| try fitq_load.absorbRows(L, L.fitq.?, wname, head * per + qk, (head + 1) * per);
            break :blk try L.put("layers.{d}.dsa.absorb.wv", .{i});
        }
        const kv_b = try L.get("layers.{d}.self_attn.kv_b_proj.weight", .{i});
        for (h.lo..h.hi) |head| try absorbRows(L, kv_wide, kv_b, kv_name, head * per + qk, (head + 1) * per, total);
        break :blk try L.put("layers.{d}.dsa.absorb.wv", .{i});
    };
    const o6 = try @import("cuda_oproj.zig").load(L, i, .{ .lo = h.lo * c.v_dim, .hi = h.hi * c.v_dim });
    const o: projection.Proj = if (o6) |q| .{ .tfq6 = q } else if (c.exl3_mul1) .{ .exl3 = try mul1.cut(L, "layers.{d}.self_attn.o_proj", .{i}, c.mla_heads * c.v_dim, c.hidden, .{ .lo = h.lo * c.v_dim, .hi = h.hi * c.v_dim }, .{ .lo = 0, .hi = c.hidden }) } else try formats.cutProj(L, L.prefix, i, &.{.{ .rel = "self_attn.o_proj", .cols = .{ h.lo * c.v_dim, h.hi * c.v_dim } }}, wants, "layers.{d}.dsa.o");
    const inv = try ropeInv(L);
    return .{
        .proj = proj,
        .proj_columns = ps,
        .q_norm = q_norm,
        .kv_norm = kv_norm,
        .q_b = q_b,
        .wk = wk,
        .wv = wv,
        .o = o,
        .index = if (c.shared.isSet(i)) shared(c) else try index(L, i, mtp, inv),
        .heads = h.len(),
        .qk = qk,
        .dv = c.v_dim,
        .lw = c.kv_lora,
        .rope = c.rope,
        .rope_inv = inv,
        .q_lora = c.q_lora,
        .dims = c.hidden,
        .eps = c.eps,
        .dense_limit = c.keyWidth(),
    };
}
/// The stored row cuts for one rank's `[q_a | kv_a]` outputs; null keeps the replicated pair.
fn projectionParts(ps: ?shard.Span, q_lora: usize, parts: *[2]formats.Part) usize {
    const sp = ps orelse {
        parts.* = .{ .{ .rel = "self_attn.q_a_proj" }, .{ .rel = "self_attn.kv_a_proj_with_mqa" } };
        return 2;
    };
    var count: usize = 0;
    if (sp.lo < q_lora) {
        parts[count] = .{ .rel = "self_attn.q_a_proj", .rows = .{ sp.lo, @min(sp.hi, q_lora) } };
        count += 1;
    }
    if (sp.hi > q_lora) {
        parts[count] = .{ .rel = "self_attn.kv_a_proj_with_mqa", .rows = .{ @max(sp.lo, q_lora) - q_lora, sp.hi - q_lora } };
        count += 1;
    }
    return count;
}

/// The layer's own indexer: [wk | weights_proj], wq_b and its key LayerNorm; GLM-5.3-Flash's pool gate and ape too.
fn index(L: anytype, i: u32, mtp: bool, inv: u64) !dsa_block.Index {
    const c = &L.w.config;
    const iw: []const formats.Format = &.{ .bf16, .mxfp8 };
    const kw = try keyRows(L, i, iw);
    // full GLM's wq_b stays whole: its gather would stage in the q rows ropeQueries still reads
    const qs: ?shard.Span = if (L.w.share.dsa_columns and !mtp and !c.dsa) try shard.Share.outputColumns(c.i_heads * c.i_dim, L.w.share.rank, L.w.share.world) else null;
    if (qs != null) try L.format("layers.{d}.self_attn.indexer.wq_b", .{i}, .bf16);
    const qb: projection.Proj = if (c.exl3_mul1 and !c.fitq and qs == null) .{ .exl3 = try mul1.single(L, "layers.{d}.self_attn.indexer.wq_b", .{i}, c.q_lora, c.i_heads * c.i_dim) } else try formats.cutProj(L, L.prefix, i, &.{.{ .rel = "self_attn.indexer.wq_b", .rows = if (qs) |sp| .{ sp.lo, sp.hi } else null }}, if (qs != null) &.{.bf16} else iw, "layers.{d}.dsa.index.qb");
    try L.whole(try L.get("layers.{d}.self_attn.indexer.k_norm.weight", .{i}), .bf16);
    const ln_w = try L.put("layers.{d}.dsa.index.ln_w", .{i});
    try L.whole(try L.get("layers.{d}.self_attn.indexer.k_norm.bias", .{i}), .bf16);
    const ln_b = try L.put("layers.{d}.dsa.index.ln_b", .{i});
    var gate: u64 = 0;
    var ape: u64 = 0;
    if (c.kpool != 1) { // pools of 4 sum their keys by a softmax of these gates
        try L.whole(try L.get("layers.{d}.self_attn.indexer.index_kpool_compress_gate", .{i}), .bf16);
        gate = try L.put("layers.{d}.dsa.index.gate", .{i});
        try L.whole(try L.get("layers.{d}.self_attn.indexer.index_kpool_compress_ape", .{i}), .bf16);
        ape = try L.put("layers.{d}.dsa.index.ape", .{i});
    }
    const g: sparse.Geometry = .{ .pool = c.kpool, .topk = c.i_topk / c.kpool, .rope = if (c.dsa) c.rope else 0, .inv = if (c.dsa) inv else 0 };
    var result: dsa_block.Index = .{ .kw = kw, .gate = gate, .ln_w = ln_w, .ln_b = ln_b, .ape = ape, .qb = qb, .heads = c.i_heads, .d = c.i_dim, .geom = g, .apart = c.dsa };
    result.qb_columns = qs;
    return result;
}

/// [wk | weights_proj] as one weight. GLM-5.4's release stores them MXFP8 and bf16: its wk is then widened exactly.
fn keyRows(L: anytype, i: u32, wants: []const formats.Format) !projection.Proj {
    if (try stored(L, i, "indexer.wk", wants) != .mxfp8 or try stored(L, i, "indexer.weights_proj", wants) != .bf16)
        return formats.cutProj(L, L.prefix, i, &.{ .{ .rel = "self_attn.indexer.wk" }, .{ .rel = "self_attn.indexer.weights_proj" } }, wants, "layers.{d}.dsa.index.kw");
    var buf: [96]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, "{s}layers.{d}.self_attn.indexer.wk", .{ L.prefix, i });
    const wk = try formats.mxfp8.Mxfp8.read(L.ck, name);
    try formats.mxfp8.appendWide(L, wk, name, 0, wk.n);
    try L.whole(try L.get("layers.{d}.self_attn.indexer.weights_proj.weight", .{i}), .bf16);
    return .{ .bf16 = try L.put("layers.{d}.dsa.index.kw", .{i}) };
}

/// A shared layer's indexer: none of its own; it attends the token lists its indexed layer left (Config.indexFrom).
fn shared(c: anytype) dsa_block.Index {
    const g: sparse.Geometry = .{ .pool = c.kpool, .topk = c.i_topk / c.kpool };
    return .{ .kw = .{ .bf16 = 0 }, .gate = 0, .ln_w = 0, .ln_b = 0, .ape = 0, .qb = .{ .bf16 = 0 }, .heads = c.i_heads, .d = c.i_dim, .geom = g, .own = false, .apart = true };
}

/// The roped dims' fp32 frequencies (rope_theta), uploaded once for every layer; 0 on GLM-5.3-Flash.
fn ropeInv(L: anytype) !u64 {
    const c = &L.w.config;
    if (c.rope == 0) return 0;
    if (L.w.rope_inv != 0) return L.w.rope_inv;
    if (c.rope != cuda.mla.rope_width) return error.UnexpectedTensor;
    const f = cuda.mla.ropeFreqs(c.rope_theta);
    try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(&f));
    L.w.rope_inv = try L.put("rope_inv", .{});
    return L.w.rope_inv;
}

/// kv_b's rows [lo, hi) onto the host bytes: bf16 as stored, or MXFP8 (`mx`) widened exactly.
fn absorbRows(L: anytype, mx: ?formats.mxfp8.Mxfp8, t: anytype, name: []const u8, lo: usize, hi: usize, total: usize) !void {
    if (mx) |p| return formats.mxfp8.appendWide(L, p, name, lo, hi);
    try L.rows(t, lo, hi, total, .bf16);
}

test "GLM DSA columns: loader rows cover q_a and kv_a exactly once on each rank" {
    var parts: [2]formats.Part = undefined;
    try std.testing.expectEqual(@as(usize, 1), projectionParts(.{ .lo = 0, .hi = 1024 }, 1536, &parts));
    try std.testing.expectEqual(@as(?[2]usize, .{ 0, 1024 }), parts[0].rows);
    try std.testing.expectEqualStrings("self_attn.q_a_proj", parts[0].rel);
    try std.testing.expectEqual(@as(usize, 2), projectionParts(.{ .lo = 1024, .hi = 2048 }, 1536, &parts));
    try std.testing.expectEqual(@as(?[2]usize, .{ 1024, 1536 }), parts[0].rows);
    try std.testing.expectEqual(@as(?[2]usize, .{ 0, 512 }), parts[1].rows);
    try std.testing.expectEqualStrings("self_attn.kv_a_proj_with_mqa", parts[1].rel);
    try std.testing.expectEqual(@as(usize, 1), projectionParts(try shard.Share.outputColumns(2624, 1, 3), 2048, &parts));
    try std.testing.expectEqual(@as(?[2]usize, .{ 896, 1792 }), parts[0].rows);
    try std.testing.expectEqual(@as(usize, 2), projectionParts(try shard.Share.outputColumns(2624, 2, 3), 2048, &parts));
    try std.testing.expectEqual(@as(?[2]usize, .{ 1792, 2048 }), parts[0].rows);
    try std.testing.expectEqual(@as(?[2]usize, .{ 0, 576 }), parts[1].rows);
    try std.testing.expectEqual(@as(usize, 2), projectionParts(null, 1536, &parts));
    try std.testing.expectEqual(@as(?[2]usize, null), parts[0].rows);
    try std.testing.expectEqual(@as(?[2]usize, null), parts[1].rows);
}

test "GLM DSA columns: whole and split outputs keep the same K slices" {
    for (0..3) |rank| {
        const n = (try shard.Share.outputColumns(2624, rank, 3)).len();
        try std.testing.expectEqual(mm.splitK(2624, 6144), mm.splitK(n, 6144));
        try std.testing.expectEqual(cuda.qmmf.splitK(2624, 6144), cuda.qmmf.splitK(n, 6144));
    }
    try std.testing.expectEqual(@as(usize, 8), mm.splitK(2048, 4096));
    try std.testing.expectEqual(mm.splitK(2048, 4096), mm.splitK(1024, 4096));
    try std.testing.expectEqual(cuda.qmmf.splitK(2048, 4096), cuda.qmmf.splitK(1024, 4096));
    try std.testing.expectEqual(@as(usize, 4), mm.splitK(4096, 1536));
    try std.testing.expectEqual(mm.splitK(4096, 1536), mm.splitK(2048, 1536));
}

test "GLM DSA columns: preflight is off without queries and checks only requested backbone targets" {
    const Config = @import("config.zig").Config;
    const Mock = struct {
        const W = struct { config: Config, share: shard.Share };
        const Self = @This();
        w: W,
        calls: usize,
        mxfp8: usize = 0, // queries that take MXFP8 too
        kv_a: formats.Format = .bf16,
        ck: u0 = 0,
        prefix: []const u8 = "",
        fn formatOne(self: *Self, _: u0, module: []const u8, wants: []const formats.Format) !formats.Format {
            self.calls += 1;
            self.mxfp8 += @intFromBool(std.mem.indexOfScalar(formats.Format, wants, .mxfp8) != null);
            return if (std.mem.endsWith(u8, module, "kv_a_proj_with_mqa")) self.kv_a else wants[0];
        }
    };
    var mock: Mock = .{ .w = .{ .config = .{}, .share = undefined }, .calls = 0 };
    mock.w.share = try shard.Share.of(&mock.w.config, 0, 2);
    try preflightColumns(&mock, &.{3});
    try std.testing.expectEqual(@as(usize, 0), mock.calls);
    mock.w.config.shared.set(7);
    mock.w.share.dsa_columns = true;
    try preflightColumns(&mock, &.{ 3, 7 }); // layer 7 shares an indexer: two formats, not three
    try std.testing.expectEqual(@as(usize, 5), mock.calls);
    try std.testing.expectError(error.BadLayer, preflightColumns(&mock, &.{mock.w.config.layers}));
    try std.testing.expectEqual(@as(usize, 5), mock.calls);
    try std.testing.expectEqual(@as(usize, 4), mock.mxfp8); // q_a and kv_a; wq_b splits in BF16 alone
    mock.w.config.dsa = true;
    try preflightColumns(&mock, &.{3}); // full GLM keeps wq_b whole: nothing to ask of it
    try std.testing.expectEqual(@as(usize, 7), mock.calls);
    mock.kv_a = .mxfp8;
    for (0..3) |rank| { // every rank refuses a mixed pair from the headers: the mock can load nothing
        mock.w.share = try shard.Share.of(&mock.w.config, rank, 3);
        mock.w.share.dsa_columns = true;
        try std.testing.expectError(error.UnreadableFormat, preflightColumns(&mock, &.{3}));
    }
}
