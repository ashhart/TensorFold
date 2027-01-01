//! Qwen4 `utq.v1` CPU checkpoint admission, role/shape validation, competing-format refusal, and memory budgets.

const std = @import("std");
const core = @import("core");
const utq = core.utq;

/// Real TensorFold competing packed-quant markers that fail closed without silent fallback.
pub const competing_markers = [_][]const u8{
    "model.fitq",
    "drafter.fitq",
    "pw_v5_tables.bin",
    "moe_L00.tffp5",
    "moe_L00.tffp6",
    "nonmoe.tffpw",
    "layer_00.tffpw",
    "manifests/exlr8-manifest-home.json",
    "dense/exlr8-vocab.safetensors",
};

pub const Error = error{
    CompetingQuantFormat,
    InvalidModelShape,
    MissingEmbedTokens,
    AmbiguousEmbedTokens,
    InvalidEmbedShape,
    MissingRouterWeight,
    InvalidRouterShape,
    InvalidSharedGateShape,
    MissingMoeExpertWeight,
    InvalidMoeShape,
    MissingLmHead,
    InvalidLmHeadShape,
    PaddedShapeUnsupported,
    UnsupportedGpuRate,
    Overflow,
};

/// Qwen4 model shape and serving envelope used for CPU role admission and memory budgeting.
pub const ModelShape = struct {
    layers: usize,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    top_k: usize,
    vocab: usize,
    ple_count: usize = 0,
    streams: usize = 4,
    context: usize = 4096,
};

/// Classified `embed_tokens` storage representation under published `utq.v1` + group-64 auxiliary specs.
pub const EmbedSource = enum {
    bf16_passthrough,
    int8_gs64,
    utq_trellis,
};

/// Per-layer MoE routing and expert role binding with independent gate, up, and down rates.
pub const MoeLayerRole = struct {
    layer_idx: usize,
    has_shared_gate: bool,
    gate_rate: utq.plan.RateLayout,
    up_rate: utq.plan.RateLayout,
    down_rate: utq.plan.RateLayout,
    gate_up_signs_shared: bool,
    router_data_off: u64,
    shared_gate_data_off: u64,
};

/// Full Qwen4 CPU admission plan and overflow-checked GPU residency and host-mapped budgets.
pub const Qwen4Admission = struct {
    embed_source: EmbedSource,
    lm_head_is_trellis: bool,
    mtp_tensor_count: usize,
    moe_roles: []MoeLayerRole,
    weight_bytes: u64,
    host_mapped_bytes: u64,
    excluded_non_text_bytes: u64,
    embed_materialized_bytes: u64,
    workspace_bytes: u64,
    kv_state_bytes: u64,
    total_budget_bytes: u64,

    pub fn deinit(self: *Qwen4Admission, gpa: std.mem.Allocator) void {
        gpa.free(self.moe_roles);
        self.* = undefined;
    }
};

fn isCompetingSuffix(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".fitq") or
        std.mem.endsWith(u8, name, ".tffp5") or
        std.mem.endsWith(u8, name, ".tffp6") or
        std.mem.endsWith(u8, name, ".tffpw");
}

fn auxBytes(at: utq.auxiliary.Tensor) Error!u64 {
    const groups = std.math.mul(u64, std.math.mul(u64, at.planes, at.rows) catch return error.Overflow, at.groups_per_row) catch return error.Overflow;
    const w_per_g: u64 = if (at.kind == .int8_gs64) 64 else 32;
    const w_bytes = std.math.mul(u64, groups, w_per_g) catch return error.Overflow;
    const s_bytes = std.math.mul(u64, groups, 2) catch return error.Overflow;
    return std.math.add(u64, w_bytes, s_bytes) catch return error.Overflow;
}

fn markerExists(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, rel: []const u8) !bool {
    const joined = try std.fs.path.join(gpa, &.{ dir, rel });
    defer gpa.free(joined);
    _ = std.Io.Dir.cwd().statFile(io, joined, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return false,
        else => return true,
    };
    return true;
}

/// Rejects directories mixing `utq_config.json` with another TensorFold packed-quant format marker.
pub fn rejectCompetingMarkers(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !void {
    for (competing_markers) |m| {
        if (try markerExists(gpa, io, dir, m)) return error.CompetingQuantFormat;
    }
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return;
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (isCompetingSuffix(entry.name)) return error.CompetingQuantFormat;
    }
}

fn resolveEmbedSource(cp: *const utq.plan.CheckpointPlan, shape: ModelShape) Error!EmbedSource {
    var found: ?EmbedSource = null;
    var count: usize = 0;

    if (cp.getTrellis("embed_tokens")) |te| {
        if (te.kind != .embedding or te.rate != .uniform or te.is_moe or te.orig_n != shape.vocab or te.orig_k != shape.hidden) {
            return error.InvalidEmbedShape;
        }
        found = .utq_trellis;
        count += 1;
    }
    if (cp.getAuxiliary("embed_tokens")) |ae| {
        const ae_cols = std.math.mul(usize, ae.groups_per_row, 64) catch return error.InvalidEmbedShape;
        if (ae.kind != .int8_gs64 or ae.planes != 1 or ae.rows != shape.vocab or ae_cols != shape.hidden) {
            return error.InvalidEmbedShape;
        }
        found = .int8_gs64;
        count += 1;
    }
    if (cp.getPassthrough("embed_tokens")) |pe| {
        const dtype_ok = pe.dtype == .bf16 or pe.dtype == .f16 or pe.dtype == .f32;
        if (!dtype_ok or pe.rank != 2 or pe.shape[0] != shape.vocab or pe.shape[1] != shape.hidden) {
            return error.InvalidEmbedShape;
        }
        found = .bf16_passthrough;
        count += 1;
    }

    if (count == 0) return error.MissingEmbedTokens;
    if (count > 1) return error.AmbiguousEmbedTokens;
    return found.?;
}

fn validateLmHead(cp: *const utq.plan.CheckpointPlan, shape: ModelShape) Error!bool {
    if (cp.getTrellis("lm_head")) |te| {
        if (te.kind != .dense or te.rate != .uniform or te.is_moe or te.orig_n != shape.vocab or te.orig_k != shape.hidden) {
            return error.InvalidLmHeadShape;
        }
        return true;
    }
    if (cp.getPassthrough("lm_head")) |pe| {
        const dtype_ok = pe.dtype == .bf16 or pe.dtype == .f16 or pe.dtype == .f32;
        if (!dtype_ok or pe.rank != 2 or pe.shape[0] != shape.vocab or pe.shape[1] != shape.hidden) {
            return error.InvalidLmHeadShape;
        }
        return false;
    }
    return error.MissingLmHead;
}

fn validateMoeLayer(cp: *const utq.plan.CheckpointPlan, shape: ModelShape, layer: usize) !MoeLayerRole {
    var buf: [192]u8 = undefined;
    const r_name = try std.fmt.bufPrint(&buf, "layers.{d}.mlp.gate", .{layer});
    const router = cp.getPassthrough(r_name) orelse return error.MissingRouterWeight;
    if (router.dtype != .bf16 or router.rank != 2 or router.shape[0] != shape.experts or router.shape[1] != shape.hidden) {
        return error.InvalidRouterShape;
    }

    var sbuf: [192]u8 = undefined;
    const sg_name = try std.fmt.bufPrint(&sbuf, "layers.{d}.mlp.shared_expert_gate", .{layer});
    var has_shared = false;
    var shared_off: u64 = 0;
    if (cp.getPassthrough(sg_name)) |sg| {
        if (sg.dtype != .bf16 or sg.rank != 2 or sg.shape[0] != 1 or sg.shape[1] != shape.hidden) {
            return error.InvalidSharedGateShape;
        }
        has_shared = true;
        shared_off = sg.data_off;
    }

    var gbuf: [192]u8 = undefined;
    var ubuf: [192]u8 = undefined;
    var dbuf: [192]u8 = undefined;
    const g_name = try std.fmt.bufPrint(&gbuf, "layers.{d}.mlp.experts.gate_proj", .{layer});
    const u_name = try std.fmt.bufPrint(&ubuf, "layers.{d}.mlp.experts.up_proj", .{layer});
    const d_name = try std.fmt.bufPrint(&dbuf, "layers.{d}.mlp.experts.down_proj", .{layer});
    const gate = cp.getTrellis(g_name) orelse return error.MissingMoeExpertWeight;
    const up = cp.getTrellis(u_name) orelse return error.MissingMoeExpertWeight;
    const down = cp.getTrellis(d_name) orelse return error.MissingMoeExpertWeight;

    if (!gate.is_moe or !up.is_moe or !down.is_moe) return error.InvalidMoeShape;
    if (gate.experts != shape.experts or up.experts != shape.experts or down.experts != shape.experts) {
        return error.InvalidMoeShape;
    }
    if (gate.orig_n != shape.intermediate or gate.orig_k != shape.hidden) return error.InvalidMoeShape;
    if (up.orig_n != shape.intermediate or up.orig_k != shape.hidden) return error.InvalidMoeShape;
    if (down.orig_n != shape.hidden or down.orig_k != shape.intermediate) return error.InvalidMoeShape;

    const signs_shared = std.mem.eql(u8, gate.signs_name, up.signs_name) or
        (up.signs_alias != null and std.mem.eql(u8, up.signs_alias.?, gate.signs_name)) or
        (gate.signs_alias != null and std.mem.eql(u8, gate.signs_alias.?, up.signs_name));

    return .{
        .layer_idx = layer,
        .has_shared_gate = has_shared,
        .gate_rate = gate.rate,
        .up_rate = up.rate,
        .down_rate = down.rate,
        .gate_up_signs_shared = signs_shared,
        .router_data_off = router.data_off,
        .shared_gate_data_off = shared_off,
    };
}

/// Returns true iff every rate in `rate` belongs to the core-15 GPU kernel set.
fn rateFitsCore15(rate: utq.plan.RateLayout) bool {
    const mask: u32 = switch (rate) {
        .uniform => |u| @as(u32, 1) << (utq.plan.pairBit(u.codebook, u.bpw_x2) orelse return false),
        .per_expert => |pe| pe.pair_mask,
    };
    return (mask & ~utq.feature_checks.core15_pair_mask) == 0;
}

/// Validates Qwen4 roles, exact dimensions, and computes overflow-checked pre-allocation budgets.
pub fn admitQwen4(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    cp: *const utq.plan.CheckpointPlan,
    shape: ModelShape,
    max_batch_rows: usize,
) !Qwen4Admission {
    if (shape.layers == 0 or shape.hidden == 0 or shape.intermediate == 0 or shape.vocab == 0 or
        shape.streams == 0 or shape.context == 0 or max_batch_rows == 0)
    {
        return error.InvalidModelShape;
    }
    if (shape.experts > 0 and (shape.top_k == 0 or shape.top_k > shape.experts)) {
        return error.InvalidModelShape;
    }
    if (shape.experts == 0 and shape.top_k != 0) return error.InvalidModelShape;

    try rejectCompetingMarkers(gpa, io, dir);

    const embed_src = try resolveEmbedSource(cp, shape);
    const lm_head_trellis = try validateLmHead(cp, shape);

    const moe_roles: []MoeLayerRole = if (shape.experts > 0) try gpa.alloc(MoeLayerRole, shape.layers) else &.{};
    errdefer gpa.free(moe_roles);
    if (shape.experts > 0) {
        for (0..shape.layers) |layer| {
            moe_roles[layer] = try validateMoeLayer(cp, shape, layer);
        }
    }

    // Price GPU-resident text weights separately from host-mapped PLE tables and excluded vision/MTP tensors.
    var gpu_weight_bytes: u64 = 0;
    var host_mapped_bytes: u64 = 0;
    var excluded_bytes: u64 = 0;

    for (cp.trellis.keys(), cp.trellis.values()) |key, te| {
        const bytes = te.uniquePackedBytes() catch return error.Overflow;
        if (utq.plan.isExcludedNonText(key)) {
            excluded_bytes = std.math.add(u64, excluded_bytes, bytes) catch return error.Overflow;
        } else {
            if (te.orig_n != te.nPad() or te.orig_k != te.kPad()) return error.PaddedShapeUnsupported;
            if (te.kind == .embedding) {
                host_mapped_bytes = std.math.add(u64, host_mapped_bytes, bytes) catch return error.Overflow;
            } else {
                if (!rateFitsCore15(te.rate)) return error.UnsupportedGpuRate;
                gpu_weight_bytes = std.math.add(u64, gpu_weight_bytes, bytes) catch return error.Overflow;
            }
        }
    }

    var mtp_count: usize = 0;
    var ait = cp.auxiliary.tensors.iterator();
    while (ait.next()) |kv| {
        const at = kv.value_ptr.*;
        const ab = try auxBytes(at);
        if (at.kind == .nf4_mtp_gs64) {
            mtp_count += 1;
            excluded_bytes = std.math.add(u64, excluded_bytes, ab) catch return error.Overflow;
        } else if (utq.plan.isExcludedNonText(kv.key_ptr.*)) {
            excluded_bytes = std.math.add(u64, excluded_bytes, ab) catch return error.Overflow;
        } else if (at.kind == .nf4_ple_gs64 or std.mem.eql(u8, utq.plan.canonicalPrefix(kv.key_ptr.*), "embed_tokens")) {
            host_mapped_bytes = std.math.add(u64, host_mapped_bytes, ab) catch return error.Overflow;
        } else {
            gpu_weight_bytes = std.math.add(u64, gpu_weight_bytes, ab) catch return error.Overflow;
        }
    }

    for (cp.passthrough.keys(), cp.passthrough.values()) |key, pe| {
        if (utq.plan.isExcludedNonText(key)) {
            excluded_bytes = std.math.add(u64, excluded_bytes, pe.bytes) catch return error.Overflow;
        } else if (std.mem.eql(u8, key, "embed_tokens") or std.mem.indexOf(u8, key, ".ple.ple_embedding.ngram_embedding") != null) {
            host_mapped_bytes = std.math.add(u64, host_mapped_bytes, pe.bytes) catch return error.Overflow;
        } else {
            gpu_weight_bytes = std.math.add(u64, gpu_weight_bytes, pe.bytes) catch return error.Overflow;
        }
    }

    // Trellis embed_tokens rows are decoded on the host per lookup and never materialized on GPU.
    const embed_mat_bytes: u64 = 0;

    const row_w = std.math.mul(u64, max_batch_rows, shape.hidden) catch return error.Overflow;
    const rot_bytes = std.math.mul(u64, row_w, 2) catch return error.Overflow;
    const moe_rows = std.math.mul(u64, max_batch_rows, @max(shape.top_k, 1)) catch return error.Overflow;
    const inter_bytes = std.math.mul(u64, std.math.mul(u64, moe_rows, shape.intermediate) catch return error.Overflow, 4) catch return error.Overflow;
    const logits_bytes = std.math.mul(u64, std.math.mul(u64, max_batch_rows, shape.vocab) catch return error.Overflow, 4) catch return error.Overflow;
    const workspace_bytes = std.math.add(u64, std.math.add(u64, rot_bytes, inter_bytes) catch return error.Overflow, logits_bytes) catch return error.Overflow;

    // Conservative per-stream BF16 KV/state estimate scaled by layers and active streams.
    const kv_per_layer = std.math.mul(u64, std.math.mul(u64, shape.context, shape.hidden) catch return error.Overflow, 4) catch return error.Overflow;
    const kv_per_stream = std.math.mul(u64, kv_per_layer, shape.layers) catch return error.Overflow;
    const kv_state_bytes = std.math.mul(u64, kv_per_stream, shape.streams) catch return error.Overflow;

    const w_plus_em = std.math.add(u64, gpu_weight_bytes, embed_mat_bytes) catch return error.Overflow;
    const total_budget = std.math.add(u64, std.math.add(u64, w_plus_em, workspace_bytes) catch return error.Overflow, kv_state_bytes) catch return error.Overflow;

    return .{
        .embed_source = embed_src,
        .lm_head_is_trellis = lm_head_trellis,
        .mtp_tensor_count = mtp_count,
        .moe_roles = moe_roles,
        .weight_bytes = gpu_weight_bytes,
        .host_mapped_bytes = host_mapped_bytes,
        .excluded_non_text_bytes = excluded_bytes,
        .embed_materialized_bytes = embed_mat_bytes,
        .workspace_bytes = workspace_bytes,
        .kv_state_bytes = kv_state_bytes,
        .total_budget_bytes = total_budget,
    };
}
