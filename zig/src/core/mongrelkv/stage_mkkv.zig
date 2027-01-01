//! Two-phase host staging for lossless full-layer BF16 MKKV v1/v2 pages (verbatim wire -> BF16 copy).
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const fk = @import("fast_kernels.zig");
const meta = @import("decode_meta.zig");

/// Validate lossless full-layer BF16 MKKV geometry, complete global/SWA coverage, and delta_pos == 0 fail-closed.
pub fn validateGemma4Mkkv(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Gemma4Spec,
    diag: ?*types.Diag,
) types.Error!types.Gemma4Validated {
    if (staged.format != .mkkv) {
        return types.fail(diag, error.UnsupportedArchitecture, "mongrelkv: Gemma 4 supports MKKV v1/v2 pages only", .{});
    }
    if (spec.v_only) {
        return types.fail(diag, error.UnsupportedArchitecture, "mongrelkv: Gemma 4 v_only shared-KV mode is unsupported for MKKV hydration", .{});
    }
    if (spec.is_global_slice) |sl| {
        if (sl.len != spec.n_layers) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Gemma 4 is_global_slice length mismatch", .{});
        }
    }
    const page = &staged.payload.mkkv;
    const end_pos = std.math.add(u32, staged.pos_offset, page.n_tokens) catch {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: pos_offset + n_tokens overflow", .{});
    };
    if (page.n_tokens == 0 or end_pos > spec.context) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV span exceeds Gemma 4 context window", .{});
    }
    if (page.n_kv_heads != spec.global_kv_heads) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV n_kv_heads mismatch with Gemma 4 model", .{});
    }

    var total_global: usize = 0;
    var total_swa: usize = 0;
    for (0..spec.n_layers) |lid| {
        if (spec.isGlobal(@intCast(lid))) total_global += 1 else total_swa += 1;
    }
    if (total_swa > 0 and spec.sliding_kv_heads != 0 and page.n_kv_heads != spec.sliding_kv_heads) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV n_kv_heads mismatch with target sliding layers", .{});
    }
    const covered = try gpa.alloc(bool, spec.n_layers);
    defer gpa.free(covered);
    @memset(covered, false);

    var covered_global: usize = 0;
    var covered_swa: usize = 0;
    for (page.layers) |l| {
        try meta.validateLosslessMkkvQuant(l.quant, diag);
        if (l.layer_id >= spec.n_layers) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV layer_id out of target model range", .{});
        }
        if (covered[l.layer_id]) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: duplicate layer_id in MKKV page", .{});
        }
        const model_is_global = spec.isGlobal(l.layer_id);
        if (total_swa > 0 and l.is_global != model_is_global) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV layer global/SWA kind mismatches target Gemma 4 schedule", .{});
        }
        if (model_is_global) {
            if (l.head_dim != spec.global_head_dim) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV global head_dim mismatch", .{});
            }
            covered_global += 1;
        } else {
            if (spec.sliding_head_dim != 0 and l.head_dim != spec.sliding_head_dim) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV sliding head_dim mismatch", .{});
            }
            covered_swa += 1;
        }
        covered[l.layer_id] = true;
    }
    if (covered_global != total_global) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV page must cover all model global layers", .{});
    }
    if (covered_swa != total_swa) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: lossless KV import refuses uncovered SWA layers (uncovered_swa > 0)", .{});
    }
    const delta_pos: i64 = @as(i64, staged.pos_offset) - @as(i64, page.captured_token_origin);
    if ((covered_swa > 0 or (total_swa > 0 and page.has_local_swa_layers)) and
        (staged.pos_offset > 0 or page.captured_token_origin != 0))
    {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: local-SWA MKKV requires pos_offset == 0 and captured_token_origin == 0", .{});
    }
    if (delta_pos != 0) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: lossless KV import refuses non-zero RoPE delta_pos", .{});
    }

    return .{
        .pos_offset = staged.pos_offset,
        .n_tokens = page.n_tokens,
        .delta_pos = delta_pos,
    };
}

/// Issue 4: plan prefix overlap and lossless slice-injection (refuses non-zero RoPE delta_pos).
pub fn planMkkvOverlap(
    pos_offset: u32,
    n_tokens: u32,
    captured_token_origin: u32,
    num_computed_tokens: u32,
    block_size: u32,
    allow_partial_slice: bool,
    diag: ?*types.Diag,
) types.Error!types.MkkvOverlapPlan {
    if (n_tokens == 0) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: MKKV page n_tokens must be > 0", .{});
    }
    const end_token = std.math.add(u32, pos_offset, n_tokens) catch {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: pos_offset + n_tokens overflow", .{});
    };
    const delta_pos: i64 = @as(i64, pos_offset) - @as(i64, captured_token_origin);
    if (delta_pos != 0) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: lossless KV import refuses non-zero RoPE delta_pos", .{});
    }

    if (num_computed_tokens < pos_offset) {
        return types.fail(diag, error.InvalidRequest, "mongrelkv: left prefix gap (num_computed_tokens < pos_offset)", .{});
    }
    if (num_computed_tokens >= end_token) {
        return .{
            .kind = .already_covered,
            .src_token_start = n_tokens,
            .dst_token_start = end_token,
            .load_tokens = 0,
            .end_token = end_token,
            .delta_pos = delta_pos,
        };
    }
    if (num_computed_tokens == pos_offset) {
        return .{
            .kind = .full_load,
            .src_token_start = 0,
            .dst_token_start = pos_offset,
            .load_tokens = n_tokens,
            .end_token = end_token,
            .delta_pos = delta_pos,
        };
    }
    // Partial overlap: pos_offset < num_computed_tokens < end_token.
    if (!allow_partial_slice) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: partial-overlap slice-injection is forbidden for pages with local SWA or hybrid states", .{});
    }
    const remaining = end_token - num_computed_tokens;
    if (block_size > 1 and remaining < block_size) {
        return .{
            .kind = .tail_prefill_only,
            .src_token_start = num_computed_tokens - pos_offset,
            .dst_token_start = num_computed_tokens,
            .load_tokens = 0,
            .end_token = end_token,
            .delta_pos = delta_pos,
        };
    }
    const src_start = num_computed_tokens - pos_offset;
    return .{
        .kind = .partial_slice,
        .src_token_start = src_start,
        .dst_token_start = num_computed_tokens,
        .load_tokens = remaining,
        .end_token = end_token,
        .delta_pos = delta_pos,
    };
}

/// Stage a validated MKKV slice [src_token_start .. src_token_start + load_tokens) into native BF16 planes.
pub fn stageGemma4MkkvSlice(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Gemma4Spec,
    num_computed_tokens: u32,
    block_size: u32,
    diag: ?*types.Diag,
) types.Error!struct { plan: types.MkkvOverlapPlan, hydration: ?types.Gemma4StagedHydration } {
    _ = try validateGemma4Mkkv(gpa, staged, spec, diag);

    const page = &staged.payload.mkkv;
    const is_complete_pure_global = !page.has_local_swa_layers;
    const plan = try planMkkvOverlap(
        staged.pos_offset,
        page.n_tokens,
        page.captured_token_origin,
        num_computed_tokens,
        block_size,
        is_complete_pure_global,
        diag,
    );
    if (plan.load_tokens == 0) {
        return .{ .plan = plan, .hydration = null };
    }

    const out_layers = try gpa.alloc(types.Gemma4LayerBf16, page.layers.len);
    var alloc_n: usize = 0;
    errdefer {
        for (out_layers[0..alloc_n]) |l| {
            gpa.free(l.k_bf16);
            gpa.free(l.v_bf16);
        }
        gpa.free(out_layers);
    }

    const targets = try gpa.alloc(types.Gemma4LayerTarget, page.layers.len);
    defer gpa.free(targets);

    for (page.layers, 0..) |l, i| {
        const elems = @as(usize, plan.load_tokens) * @as(usize, page.n_kv_heads) * @as(usize, l.head_dim);
        const kb = try gpa.alloc(u16, elems);
        errdefer gpa.free(kb);
        const vb = try gpa.alloc(u16, elems);
        errdefer gpa.free(vb);
        out_layers[i] = .{ .layer_id = l.layer_id, .k_bf16 = kb, .v_bf16 = vb };
        targets[i] = .{
            .layer_id = l.layer_id,
            .row_start = plan.src_token_start,
            .row_count = plan.load_tokens,
            .k_bf16 = kb,
            .v_bf16 = vb,
        };
        alloc_n += 1;
    }

    try stageGemma4MkkvValidatedInto(gpa, staged, spec, plan.delta_pos, targets, diag);

    return .{
        .plan = plan,
        .hydration = .{
            .pos_offset = plan.dst_token_start,
            .n_tokens = plan.load_tokens,
            .layers = out_layers,
        },
    };
}

/// Stage a validated full-layer BF16 MKKV page directly from wire views into BF16 slices in parallel.
pub fn stageGemma4MkkvInto(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Gemma4Spec,
    targets: []const types.Gemma4LayerTarget,
    diag: ?*types.Diag,
) types.Error!void {
    const val = try validateGemma4Mkkv(gpa, staged, spec, diag);
    try stageGemma4MkkvValidatedInto(gpa, staged, spec, val.delta_pos, targets, diag);
}

fn stageGemma4MkkvValidatedInto(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Gemma4Spec,
    delta_pos: i64,
    targets: []const types.Gemma4LayerTarget,
    diag: ?*types.Diag,
) types.Error!void {
    if (delta_pos != 0) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: lossless KV import refuses non-zero RoPE delta_pos", .{});
    }
    const page = &staged.payload.mkkv;
    if (targets.len != page.layers.len) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: Gemma 4 target count mismatches MKKV layer count", .{});
    }

    // Build layer_id -> page.layers index map and verify every target range before dispatching workers.
    const layer_idx_map = try gpa.alloc(?usize, spec.n_layers);
    defer gpa.free(layer_idx_map);
    @memset(layer_idx_map, null);
    for (page.layers, 0..) |l, i| {
        layer_idx_map[l.layer_id] = i;
    }

    const src_indices = try gpa.alloc(usize, targets.len);
    defer gpa.free(src_indices);
    const seen_tgt = try gpa.alloc(bool, spec.n_layers);
    defer gpa.free(seen_tgt);
    @memset(seen_tgt, false);

    for (targets, 0..) |t, ti| {
        if (t.layer_id >= spec.n_layers or seen_tgt[t.layer_id]) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: duplicate or out-of-range Gemma 4 target layer_id", .{});
        }
        seen_tgt[t.layer_id] = true;
        const src_i = layer_idx_map[t.layer_id] orelse return types.fail(diag, error.GeometryMismatch, "mongrelkv: Gemma 4 target layer_id absent from MKKV page", .{});
        const l = page.layers[src_i];
        const end_row = std.math.add(u32, t.row_start, t.row_count) catch {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Gemma 4 target row slice overflow", .{});
        };
        if (end_row > page.n_tokens) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Gemma 4 target row slice exceeds n_tokens", .{});
        }
        const need_elems = @as(usize, t.row_count) * @as(usize, page.n_kv_heads) * @as(usize, l.head_dim);
        if (t.k_bf16.len != need_elems or t.v_bf16.len != need_elems) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: Gemma 4 target BF16 slice length mismatch", .{});
        }
        src_indices[ti] = src_i;
    }

    const Ctx = struct {
        page: *const types.MkkvPage,
        targets: []const types.Gemma4LayerTarget,
        src_indices: []const usize,
    };
    const ctx: Ctx = .{
        .page = page,
        .targets = targets,
        .src_indices = src_indices,
    };

    // Parallelize across all 2 * n_layers (K and V planes independently).
    fk.parallelFor(targets.len * 2, ctx, struct {
        fn work(w: Ctx, task_idx: usize) types.Error!void {
            const ti = task_idx >> 1;
            const is_v = (task_idx & 1) == 1;
            const t = w.targets[ti];
            const l = w.page.layers[w.src_indices[ti]];
            const n_kvh: usize = w.page.n_kv_heads;
            const hd: usize = l.head_dim;
            const vec_start: usize = @as(usize, t.row_start) * n_kvh;
            const n_vecs: usize = @as(usize, t.row_count) * n_kvh;
            const elem_start: usize = vec_start * hd;
            const elem_count: usize = n_vecs * hd;

            if (l.k_f32.len > 0 or l.v_f32.len > 0) {
                if (is_v) {
                    if (elem_start > l.v_f32.len or elem_count > l.v_f32.len - elem_start) return error.GeometryMismatch;
                    try fk.f32SliceToBf16Slice(l.v_f32[elem_start..][0..elem_count], t.v_bf16);
                } else {
                    if (elem_start > l.k_f32.len or elem_count > l.k_f32.len - elem_start) return error.GeometryMismatch;
                    try fk.f32SliceToBf16Slice(l.k_f32[elem_start..][0..elem_count], t.k_bf16);
                }
                return;
            }

            if (is_v) {
                try fk.mkkvWireRangeToBf16(l.v_wire, l.v_scales_f16, l.quant, elem_start, t.v_bf16, w.page.verified_wire_finite);
            } else {
                try fk.mkkvWireRangeToBf16(l.k_wire, l.k_scales_f16, l.quant, elem_start, t.k_bf16, w.page.verified_wire_finite);
            }
        }
    }.work) catch |err| {
        return types.fail(diag, err, "mongrelkv: Gemma 4 BF16 staging failed", .{});
    };
}

/// Stage a validated full-layer BF16 MKKV v1/v2 page into native BF16 layer planes.
pub fn stageGemma4Mkkv(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.Gemma4Spec,
    diag: ?*types.Diag,
) types.Error!types.Gemma4StagedHydration {
    const val = try validateGemma4Mkkv(gpa, staged, spec, diag);

    const page = &staged.payload.mkkv;
    const out_layers = try gpa.alloc(types.Gemma4LayerBf16, page.layers.len);
    var alloc_n: usize = 0;
    errdefer {
        for (out_layers[0..alloc_n]) |l| {
            gpa.free(l.k_bf16);
            gpa.free(l.v_bf16);
        }
        gpa.free(out_layers);
    }

    const targets = try gpa.alloc(types.Gemma4LayerTarget, page.layers.len);
    defer gpa.free(targets);

    for (page.layers, 0..) |l, i| {
        const elems = @as(usize, page.n_tokens) * @as(usize, page.n_kv_heads) * @as(usize, l.head_dim);
        const kb = try gpa.alloc(u16, elems);
        errdefer gpa.free(kb);
        const vb = try gpa.alloc(u16, elems);
        errdefer gpa.free(vb);
        out_layers[i] = .{ .layer_id = l.layer_id, .k_bf16 = kb, .v_bf16 = vb };
        targets[i] = .{
            .layer_id = l.layer_id,
            .row_start = 0,
            .row_count = page.n_tokens,
            .k_bf16 = kb,
            .v_bf16 = vb,
        };
        alloc_n += 1;
    }

    try stageGemma4MkkvValidatedInto(gpa, staged, spec, val.delta_pos, targets, diag);

    return .{
        .pos_offset = val.pos_offset,
        .n_tokens = val.n_tokens,
        .layers = out_layers,
    };
}
