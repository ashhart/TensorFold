//! Two-phase host staging for TensorFold Qwen 4 MHSP v1/v2 pages directly into native BF16/FP32 buffers.
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const fk = @import("fast_kernels.zig");
const meta = @import("decode_meta.zig");
const c = types.c;
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

const ValidatedMhsp = struct {
    n_pos: u32,
    expected_conv: usize,
    expected_rec: usize,
    kv_elems: usize,
    expected_pool: u32,
    gdn_src_indices: []usize,
    qsa_src_indices: []usize,
    has_ple: bool,

    fn deinit(self: *ValidatedMhsp, gpa: Allocator) void {
        if (self.gdn_src_indices.len > 0) gpa.free(self.gdn_src_indices);
        if (self.qsa_src_indices.len > 0) gpa.free(self.qsa_src_indices);
        self.* = undefined;
    }
};

fn validateQwen4MhspInternal(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Qwen4Spec,
    diag: ?*types.Diag,
) types.Error!ValidatedMhsp {
    if (staged.format != .mhsp) {
        return types.fail(diag, error.UnsupportedArchitecture, "mongrelkv: Qwen 4 supports MHSP v1/v2 pages only", .{});
    }
    try meta.validateLosslessHybridKvType(staged.payload.mhsp.header.kv_type, diag);
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    const page = &staged.payload.mhsp;
    const h = page.header;
    const n_pos = page.envelope.n_pos;
    if (staged.pos_offset != 0 or staged.captured_token_origin != 0) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: MHSP requires pos_offset == 0 and captured_token_origin == 0", .{});
    }
    if (n_pos == 0 or n_pos > spec.context) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP n_pos exceeds Qwen 4 context window", .{});
    }
    if (h.hidden != spec.hidden or h.n_layers != spec.layers or h.n_qsa != spec.n_qsa or h.n_gdn != spec.n_gdn or
        h.n_kv_heads != spec.kv_heads or h.head_dim != spec.head_dim or h.idx_hd != spec.index_dim or
        h.idx_kpool != spec.index_ratio or h.hc != spec.streams or h.gdn_nk != spec.key_heads or
        h.gdn_nv != spec.value_heads or h.gdn_dk != spec.key_dim or h.gdn_dv != spec.value_dim or
        h.gdn_dconv != spec.conv or h.ple_conv_k != spec.ple_conv or h.ple_ngram != spec.ngram or
        h.ple_index != spec.ple_index or h.vocab != spec.vocab)
    {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP geometry mismatch with loaded Qwen 4 model", .{});
    }
    if (spec.is_qsa_slice) |sl| {
        if (sl.len != spec.layers) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 is_qsa_slice length mismatch", .{});
        }
    }
    for (page.tok_hist) |tok| {
        if (tok < 0 or @as(u32, @intCast(tok)) >= spec.vocab) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP tok_hist contains out-of-range token id", .{});
        }
    }

    if (spec.conv < 2 or spec.ple_conv < 2 or spec.index_ratio == 0) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: invalid Qwen 4 conv/ple_conv/index_ratio geometry", .{});
    }
    const conv_width = @as(usize, spec.key_heads) * spec.key_dim * 2 + @as(usize, spec.value_heads) * spec.value_dim;
    const expected_conv = @as(usize, spec.conv - 1) * conv_width;
    const expected_rec = @as(usize, spec.value_heads) * spec.value_dim * spec.key_dim;
    const kv_elems = @as(usize, n_pos) * spec.kv_heads * spec.head_dim;
    const expected_pool = n_pos / spec.index_ratio;
    const ring_entries: usize = c.MK_MHSP_INDEXER_RING_ENTRIES;
    const pool_elems = @as(usize, expected_pool) * spec.index_dim;

    const seen_layer = try gpa.alloc(bool, spec.layers);
    defer gpa.free(seen_layer);
    @memset(seen_layer, false);

    var gdn_indices: std.ArrayList(usize) = .empty;
    errdefer gdn_indices.deinit(gpa);
    var qsa_indices: std.ArrayList(usize) = .empty;
    errdefer qsa_indices.deinit(gpa);

    for (page.layers, 0..) |lr, idx| {
        if (lr.row.layer_type == c.MK_MHSP_LAYER_TYPE_GDN) {
            if (lr.row.layer_id >= spec.layers or spec.isQsa(lr.row.layer_id)) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP GDN row targets out-of-range or QSA layer", .{});
            }
            if (seen_layer[lr.row.layer_id]) return types.fail(diag, error.GeometryMismatch, "mongrelkv: duplicate MHSP GDN layer_id", .{});
            seen_layer[lr.row.layer_id] = true;
            if ((lr.row.presence & c.MK_MHSP_PRESENCE_GDN) == 0 or (lr.row.presence & c.MK_MHSP_PRESENCE_CONV) == 0) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP GDN layer missing recurrent or conv state", .{});
            }
            if (lr.gdn_state.len != expected_rec or lr.gdn_conv_state.len != expected_conv) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP GDN state or conv length mismatch", .{});
            }
            try gdn_indices.append(gpa, idx);
        } else if (lr.row.layer_type == c.MK_MHSP_LAYER_TYPE_QSA) {
            if (lr.row.layer_id >= spec.layers or !spec.isQsa(lr.row.layer_id)) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP QSA row targets out-of-range or non-QSA layer", .{});
            }
            if (seen_layer[lr.row.layer_id]) return types.fail(diag, error.GeometryMismatch, "mongrelkv: duplicate MHSP QSA layer_id", .{});
            seen_layer[lr.row.layer_id] = true;
            if ((lr.row.presence & c.MK_MHSP_PRESENCE_KV) == 0 or (lr.row.presence & c.MK_MHSP_PRESENCE_INDEXER) == 0) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP QSA layer missing KV or indexer state", .{});
            }
            if (lr.row.pool_stride != spec.index_ratio or lr.row.n_pool != expected_pool) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP QSA pool_stride or n_pool mismatch", .{});
            }
            if (lr.indexer_ring.len != ring_entries * spec.index_dim) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP indexer_ring length mismatch", .{});
            }
            if (lr.indexer_pooled_keys.len != pool_elems) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP indexer_pooled_keys length mismatch", .{});
            }
            try qsa_indices.append(gpa, idx);
        }
    }

    if (gdn_indices.items.len != spec.n_gdn or qsa_indices.items.len != spec.n_qsa) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP layer counts do not match Qwen 4 GDN/QSA counts", .{});
    }

    const ple_rows = @as(usize, spec.ple_conv - 1) * spec.ngram;
    const ple_ch = @as(usize, spec.streams) * spec.hidden;
    if (page.ple_conv.len > 0 and page.ple_conv.len != ple_rows * ple_ch) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MHSP ple_conv length does not match (ple_conv - 1) * ngram * hc * hidden", .{});
    }

    // Sort indices by physical layer_id so outputs are canonically ordered.
    const SortCtx = struct { layers: []const types.MhspLayer };
    const sctx: SortCtx = .{ .layers = page.layers };
    std.mem.sort(usize, gdn_indices.items, sctx, struct {
        fn less(ctx: SortCtx, a: usize, b: usize) bool {
            return ctx.layers[a].row.layer_id < ctx.layers[b].row.layer_id;
        }
    }.less);
    std.mem.sort(usize, qsa_indices.items, sctx, struct {
        fn less(ctx: SortCtx, a: usize, b: usize) bool {
            return ctx.layers[a].row.layer_id < ctx.layers[b].row.layer_id;
        }
    }.less);

    return .{
        .n_pos = n_pos,
        .expected_conv = expected_conv,
        .expected_rec = expected_rec,
        .kv_elems = kv_elems,
        .expected_pool = expected_pool,
        .gdn_src_indices = try gdn_indices.toOwnedSlice(gpa),
        .qsa_src_indices = try qsa_indices.toOwnedSlice(gpa),
        .has_ple = page.ple_conv.len > 0,
    };
}

/// Validate MHSP geometry against `Qwen4Spec` fail-closed and return `n_pos`.
pub fn validateQwen4Mhsp(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Qwen4Spec,
    diag: ?*types.Diag,
) types.Error!u32 {
    var val = try validateQwen4MhspInternal(gpa, staged, spec, diag);
    defer val.deinit(gpa);
    return val.n_pos;
}

fn executeStageQwen4Into(
    gpa: Allocator,
    page: *const types.MhspPage,
    spec: types.Qwen4Spec,
    val: *const ValidatedMhsp,
    targets: types.Qwen4StageTargets,
    diag: ?*types.Diag,
) types.Error!void {
    if (targets.gdn.len != val.gdn_src_indices.len or targets.qsa.len != val.qsa_src_indices.len) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 target layer counts mismatch MHSP page", .{});
    }
    if (val.has_ple and targets.ple_bf16.len != page.ple_conv.len) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 target ple_bf16 length mismatch", .{});
    }

    // Map each target by layer_id to its validated MHSP source layer index.
    const gdn_map = try gpa.alloc(usize, targets.gdn.len);
    defer gpa.free(gdn_map);
    const qsa_map = try gpa.alloc(usize, targets.qsa.len);
    defer gpa.free(qsa_map);

    const by_lid = try gpa.alloc(?usize, spec.layers);
    defer gpa.free(by_lid);
    @memset(by_lid, null);
    for (val.gdn_src_indices) |si| by_lid[page.layers[si].row.layer_id] = si;
    for (val.qsa_src_indices) |si| by_lid[page.layers[si].row.layer_id] = si;

    const idx_elems = @as(usize, val.n_pos) * spec.index_dim;
    const pool_elems = @as(usize, val.expected_pool) * spec.index_dim;

    for (targets.gdn, 0..) |gt, i| {
        if (gt.layer_id >= spec.layers or spec.isQsa(gt.layer_id)) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 GDN target layer_id invalid", .{});
        }
        const si = by_lid[gt.layer_id] orelse return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 GDN target layer missing", .{});
        if (gt.recurrent_f32.len != val.expected_rec or gt.conv_bf16.len != val.expected_conv) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 GDN target slice length mismatch", .{});
        }
        gdn_map[i] = si;
    }
    for (targets.qsa, 0..) |qt, i| {
        if (qt.layer_id >= spec.layers or !spec.isQsa(qt.layer_id)) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 QSA target layer_id invalid", .{});
        }
        const si = by_lid[qt.layer_id] orelse return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 QSA target layer missing", .{});
        if (qt.key_bf16.len != val.kv_elems or qt.value_bf16.len != val.kv_elems or
            qt.index_bf16.len != idx_elems or qt.pooled_bf16.len != pool_elems)
        {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Qwen 4 QSA target slice length mismatch", .{});
        }
        qsa_map[i] = si;
    }

    const n_gdn = targets.gdn.len;
    const n_qsa = targets.qsa.len;
    const n_tasks = n_gdn + n_qsa * 2 + @as(usize, @intFromBool(val.has_ple));

    const Ctx = struct {
        page: *const types.MhspPage,
        spec: types.Qwen4Spec,
        n_pos: u32,
        kv_elems: usize,
        targets: types.Qwen4StageTargets,
        gdn_map: []const usize,
        qsa_map: []const usize,
        n_gdn: usize,
        n_qsa: usize,
    };
    const ctx: Ctx = .{
        .page = page,
        .spec = spec,
        .n_pos = val.n_pos,
        .kv_elems = val.kv_elems,
        .targets = targets,
        .gdn_map = gdn_map,
        .qsa_map = qsa_map,
        .n_gdn = n_gdn,
        .n_qsa = n_qsa,
    };

    fk.parallelFor(n_tasks, ctx, struct {
        fn work(w: Ctx, task_idx: usize) types.Error!void {
            if (task_idx < w.n_gdn) {
                const gt = w.targets.gdn[task_idx];
                const lr = w.page.layers[w.gdn_map[task_idx]];
                if (w.page.verified_finite) {
                    if (lr.gdn_state.len > 0) @memcpy(gt.recurrent_f32, lr.gdn_state);
                } else {
                    try fk.copyFiniteF32Slice(lr.gdn_state, gt.recurrent_f32);
                }
                try fk.f32SliceToBf16Slice(lr.gdn_conv_state, gt.conv_bf16);
                return;
            }
            const q_rel = task_idx - w.n_gdn;
            if (q_rel < w.n_qsa) {
                const qt = w.targets.qsa[q_rel];
                const lr = w.page.layers[w.qsa_map[q_rel]];
                try fk.hybridKvWireToBf16(lr.k_bytes, w.page.header.kv_type, w.kv_elems, qt.key_bf16);

                const ring_entries: usize = c.MK_MHSP_INDEXER_RING_ENTRIES;
                const tail_start: usize = if (w.n_pos > ring_entries) w.n_pos - ring_entries else 0;
                const idx_d: usize = w.spec.index_dim;
                if (tail_start > 0) {
                    @memset(qt.index_bf16[0 .. tail_start * idx_d], 0);
                }
                for (tail_start..w.n_pos) |t| {
                    const slot = t % ring_entries;
                    const src_row = lr.indexer_ring[slot * idx_d ..][0..idx_d];
                    const dst_row = qt.index_bf16[t * idx_d ..][0..idx_d];
                    try fk.f32SliceToBf16Slice(src_row, dst_row);
                }
                try fk.f32SliceToBf16Slice(lr.indexer_pooled_keys, qt.pooled_bf16);
                return;
            }
            const v_rel = q_rel - w.n_qsa;
            if (v_rel < w.n_qsa) {
                const qt = w.targets.qsa[v_rel];
                const lr = w.page.layers[w.qsa_map[v_rel]];
                try fk.hybridKvWireToBf16(lr.v_bytes, w.page.header.kv_type, w.kv_elems, qt.value_bf16);
                return;
            }
            try fk.f32SliceToBf16Slice(w.page.ple_conv, w.targets.ple_bf16);
        }
    }.work) catch |err| {
        return types.fail(diag, err, "mongrelkv: MHSP Qwen 4 staging failed", .{});
    };
}

/// Stage a validated MHSP page directly into caller-owned host slices in parallel (zero FP32 KV expansion).
pub fn stageQwen4MhspInto(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Qwen4Spec,
    targets: types.Qwen4StageTargets,
    diag: ?*types.Diag,
) types.Error!void {
    var val = try validateQwen4MhspInternal(gpa, staged, spec, diag);
    defer val.deinit(gpa);
    try executeStageQwen4Into(gpa, &staged.payload.mhsp, spec, &val, targets, diag);
}

/// Stage a validated MHSP v1/v2 page into Qwen 4 GDN, QSA, PLE conv, and token-history host buffers.
pub fn stageQwen4Mhsp(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Qwen4Spec,
    diag: ?*types.Diag,
) types.Error!types.Qwen4StagedHydration {
    var val = try validateQwen4MhspInternal(gpa, staged, spec, diag);
    defer val.deinit(gpa);

    const page = &staged.payload.mhsp;
    const gdn = try gpa.alloc(types.Qwen4GdnPack, val.gdn_src_indices.len);
    var gdn_built: usize = 0;
    errdefer {
        for (gdn[0..gdn_built]) |g| {
            gpa.free(g.recurrent_f32);
            gpa.free(g.conv_bf16);
        }
        gpa.free(gdn);
    }
    const gdn_tgts = try gpa.alloc(types.Qwen4GdnTarget, val.gdn_src_indices.len);
    defer gpa.free(gdn_tgts);
    for (val.gdn_src_indices, 0..) |si, i| {
        const lid = page.layers[si].row.layer_id;
        const rec = try gpa.alloc(f32, val.expected_rec);
        errdefer gpa.free(rec);
        const cb = try gpa.alloc(u16, val.expected_conv);
        errdefer gpa.free(cb);
        gdn[i] = .{ .layer_id = lid, .recurrent_f32 = rec, .conv_bf16 = cb };
        gdn_tgts[i] = .{ .layer_id = lid, .recurrent_f32 = rec, .conv_bf16 = cb };
        gdn_built += 1;
    }

    const qsa = try gpa.alloc(types.Qwen4QsaPack, val.qsa_src_indices.len);
    var qsa_built: usize = 0;
    errdefer {
        for (qsa[0..qsa_built]) |q| {
            gpa.free(q.key_bf16);
            gpa.free(q.value_bf16);
            gpa.free(q.index_bf16);
            gpa.free(q.pooled_bf16);
        }
        gpa.free(qsa);
    }
    const qsa_tgts = try gpa.alloc(types.Qwen4QsaTarget, val.qsa_src_indices.len);
    defer gpa.free(qsa_tgts);
    const idx_elems = @as(usize, val.n_pos) * spec.index_dim;
    const pool_elems = @as(usize, val.expected_pool) * spec.index_dim;
    for (val.qsa_src_indices, 0..) |si, i| {
        const lid = page.layers[si].row.layer_id;
        const kb = try gpa.alloc(u16, val.kv_elems);
        errdefer gpa.free(kb);
        const vb = try gpa.alloc(u16, val.kv_elems);
        errdefer gpa.free(vb);
        const ib = try gpa.alloc(u16, idx_elems);
        errdefer gpa.free(ib);
        const pb = try gpa.alloc(u16, pool_elems);
        errdefer gpa.free(pb);
        qsa[i] = .{ .layer_id = lid, .key_bf16 = kb, .value_bf16 = vb, .index_bf16 = ib, .pooled_bf16 = pb };
        qsa_tgts[i] = .{ .layer_id = lid, .key_bf16 = kb, .value_bf16 = vb, .index_bf16 = ib, .pooled_bf16 = pb };
        qsa_built += 1;
    }

    const ple_bf: []u16 = if (val.has_ple) try gpa.alloc(u16, page.ple_conv.len) else &.{};
    errdefer if (ple_bf.len > 0) gpa.free(ple_bf);

    try executeStageQwen4Into(gpa, page, spec, &val, .{
        .gdn = gdn_tgts,
        .qsa = qsa_tgts,
        .ple_bf16 = ple_bf,
    }, diag);

    const hist_len: usize = if (spec.ngram > 1) spec.ngram - 1 else 0;
    const hist = try gpa.alloc(u32, hist_len);
    errdefer gpa.free(hist);
    @memset(hist, 0);
    if (hist_len > 0 and page.tok_hist.len > 0) {
        const take = @min(hist_len, page.tok_hist.len);
        for (0..take) |i| {
            hist[hist_len - take + i] = @bitCast(page.tok_hist[page.tok_hist.len - take + i]);
        }
    }

    return .{
        .n_pos = val.n_pos,
        .gdn = gdn,
        .qsa = qsa,
        .ple_bf16 = ple_bf,
        .history = hist,
    };
}
