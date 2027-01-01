//! Two-phase host staging for TensorFold Nemotron-H CHSP v1/v2 pages directly into native BF16/FP32 planes.
const std = @import("std");
const Allocator = std.mem.Allocator;
const types = @import("types.zig");
const fk = @import("fast_kernels.zig");
const meta = @import("decode_meta.zig");
const build_enabled = @import("mongrelkv_build").enabled;

const disabled_msg = "mongrelkv: disabled at build time (rebuild with -Dmongrelkv=true or -Dmongrelkv-include-dir)";

fn chspPatternCharMatches(ch: u8, kind: types.NemotronLayerKind) bool {
    return switch (kind) {
        .mamba => ch == 'M',
        .attention => ch == 'A' or ch == '*',
        .moe => ch == 'E' or ch == '-',
    };
}

const ValidatedChsp = struct {
    n_pos: u32,
    ssm_per: usize,
    conv_per: usize,
    kv_per: usize,
};

fn validateNemotronChspInternal(
    staged: *const types.StagedPage,
    spec: types.NemotronSpec,
    diag: ?*types.Diag,
) types.Error!ValidatedChsp {
    if (staged.format != .chsp) {
        return types.fail(diag, error.UnsupportedArchitecture, "mongrelkv: Nemotron-H supports CHSP v1/v2 pages only", .{});
    }
    try meta.validateLosslessHybridKvType(staged.payload.chsp.header.kv_type, diag);
    if (comptime !build_enabled) return types.fail(diag, error.Disabled, disabled_msg, .{});
    const page = &staged.payload.chsp;
    const h = page.header;
    const n_pos = page.envelope.n_pos;
    if (staged.pos_offset != 0 or staged.captured_token_origin != 0) {
        return types.fail(diag, error.RopeForbidden, "mongrelkv: CHSP requires pos_offset == 0 and captured_token_origin == 0", .{});
    }
    if (n_pos == 0 or n_pos > spec.context) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP n_pos exceeds Nemotron-H context window", .{});
    }
    if (h.rope_dim != 0) {
        return types.fail(diag, error.UnsupportedArchitecture, "mongrelkv: Nemotron-H is pure-NoPE and rejects CHSP pages with rope_dim != 0", .{});
    }
    if (page.position_contract.len > 0 and !std.mem.eql(u8, page.position_contract, "pure_nope")) {
        return types.fail(diag, error.UnsupportedArchitecture, "mongrelkv: Nemotron-H requires pure_nope CHSP position_contract", .{});
    }
    if (spec.layer_kinds.len != spec.layers) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: Nemotron-H spec layer_kinds length mismatch", .{});
    }
    var spec_mamba: u32 = 0;
    var spec_attn: u32 = 0;
    for (spec.layer_kinds) |k| switch (k) {
        .mamba => spec_mamba += 1,
        .attention => spec_attn += 1,
        .moe => {},
    };
    if (spec_mamba != spec.n_mamba or spec_attn != spec.n_attn) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: Nemotron-H spec Mamba/Attention counts contradict layer_kinds", .{});
    }
    const cd = spec.convDim();
    const expected_inner: u32 = spec.mamba_heads * spec.mamba_head_dim;
    if (h.hidden != spec.hidden or h.n_mamba != spec.n_mamba or h.n_attn != spec.n_attn or
        h.n_heads != spec.heads or h.ssm_n_heads != spec.mamba_heads or h.ssm_head_dim != spec.mamba_head_dim or
        h.ssm_state_size != spec.state or h.ssm_conv_kernel != spec.conv_kernel or h.ssm_n_groups != spec.groups or
        h.ssm_inner_size != expected_inner or h.n_kv_heads != spec.kv_heads or h.head_dim != spec.head_dim)
    {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP geometry mismatch with loaded Nemotron-H model", .{});
    }
    if (page.mamba_layers.len != spec.n_mamba or page.attn_layers.len != spec.n_attn) {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP layer counts do not match Nemotron-H Mamba/Attention counts", .{});
    }
    if (page.layer_pattern.len > 0) {
        if (page.layer_pattern.len == spec.layer_kinds.len) {
            for (page.layer_pattern, spec.layer_kinds) |ch, k| {
                if (!chspPatternCharMatches(ch, k)) {
                    return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP layer_pattern does not match Nemotron-H layer schedule", .{});
                }
            }
        } else if (page.layer_pattern.len == @as(usize, spec.n_mamba) + spec.n_attn) {
            var pi: usize = 0;
            for (spec.layer_kinds) |k| {
                if (k == .moe) continue;
                if (pi >= page.layer_pattern.len or !chspPatternCharMatches(page.layer_pattern[pi], k)) {
                    return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP compact layer_pattern does not match Nemotron-H Mamba/Attention schedule", .{});
                }
                pi += 1;
            }
            if (pi != page.layer_pattern.len) {
                return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP compact layer_pattern length mismatch", .{});
            }
        } else {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP layer_pattern length does not match Nemotron-H layer count", .{});
        }
    }

    const ssm_per = @as(usize, spec.mamba_heads) * spec.mamba_head_dim * spec.state;
    const conv_per = @as(usize, spec.conv_kernel - 1) * cd;
    const kv_per = @as(usize, n_pos) * spec.kv_heads * spec.head_dim;

    for (page.mamba_layers) |ml| {
        if (ml.ssm_state.len != ssm_per or ml.conv_state.len != conv_per) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP Mamba state length mismatch", .{});
        }
    }
    for (page.attn_layers) |al| {
        if (al.k_bytes.len == 0 or al.v_bytes.len == 0) {
            return types.fail(diag, error.GeometryMismatch, "mongrelkv: CHSP Attention layer missing KV state", .{});
        }
    }

    return .{
        .n_pos = n_pos,
        .ssm_per = ssm_per,
        .conv_per = conv_per,
        .kv_per = kv_per,
    };
}

/// Validate CHSP geometry and pure-NoPE contract fail-closed and return `n_pos`.
pub fn validateNemotronChsp(
    staged: *const types.StagedPage,
    spec: types.NemotronSpec,
    diag: ?*types.Diag,
) types.Error!u32 {
    const val = try validateNemotronChspInternal(staged, spec, diag);
    return val.n_pos;
}

fn executeStageNemotronInto(
    page: *const types.ChspPage,
    spec: types.NemotronSpec,
    val: ValidatedChsp,
    targets: types.NemotronStageTargets,
    diag: ?*types.Diag,
) types.Error!void {
    if (targets.ssm_f32.len != @as(usize, spec.n_mamba) * val.ssm_per or
        targets.conv_bf16.len != @as(usize, spec.n_mamba) * val.conv_per or
        targets.k_bf16.len != @as(usize, spec.n_attn) * val.kv_per or
        targets.v_bf16.len != @as(usize, spec.n_attn) * val.kv_per)
    {
        return types.fail(diag, error.GeometryMismatch, "mongrelkv: Nemotron-H target slice length mismatch", .{});
    }

    const n_mamba: usize = spec.n_mamba;
    const n_attn: usize = spec.n_attn;
    const n_tasks = n_mamba + n_attn * 2;

    const Ctx = struct {
        page: *const types.ChspPage,
        val: ValidatedChsp,
        targets: types.NemotronStageTargets,
        n_mamba: usize,
        n_attn: usize,
    };
    const ctx: Ctx = .{
        .page = page,
        .val = val,
        .targets = targets,
        .n_mamba = n_mamba,
        .n_attn = n_attn,
    };

    fk.parallelFor(n_tasks, ctx, struct {
        fn work(w: Ctx, task_idx: usize) types.Error!void {
            if (task_idx < w.n_mamba) {
                const ml = w.page.mamba_layers[task_idx];
                const sdst = w.targets.ssm_f32[task_idx * w.val.ssm_per ..][0..w.val.ssm_per];
                if (w.page.verified_finite) {
                    if (ml.ssm_state.len > 0) @memcpy(sdst, ml.ssm_state);
                } else {
                    try fk.copyFiniteF32Slice(ml.ssm_state, sdst);
                }
                const cdst = w.targets.conv_bf16[task_idx * w.val.conv_per ..][0..w.val.conv_per];
                try fk.f32SliceToBf16Slice(ml.conv_state, cdst);
                return;
            }
            const a_rel = task_idx - w.n_mamba;
            if (a_rel < w.n_attn) {
                const al = w.page.attn_layers[a_rel];
                const kdst = w.targets.k_bf16[a_rel * w.val.kv_per ..][0..w.val.kv_per];
                try fk.hybridKvWireToBf16(al.k_bytes, w.page.header.kv_type, w.val.kv_per, kdst);
                return;
            }
            const v_idx = a_rel - w.n_attn;
            const al = w.page.attn_layers[v_idx];
            const vdst = w.targets.v_bf16[v_idx * w.val.kv_per ..][0..w.val.kv_per];
            try fk.hybridKvWireToBf16(al.v_bytes, w.page.header.kv_type, w.val.kv_per, vdst);
        }
    }.work) catch |err| {
        return types.fail(diag, err, "mongrelkv: CHSP Nemotron-H staging failed", .{});
    };
}

/// Stage a validated CHSP page directly into caller-owned slices in parallel (zero FP32 KV buffers or extra copy).
pub fn stageNemotronChspInto(
    staged: *const types.StagedPage,
    spec: types.NemotronSpec,
    targets: types.NemotronStageTargets,
    diag: ?*types.Diag,
) types.Error!void {
    const val = try validateNemotronChspInternal(staged, spec, diag);
    try executeStageNemotronInto(&staged.payload.chsp, spec, val, targets, diag);
}

/// Stage a validated CHSP v1/v2 page into Nemotron-H SSM (FP32), conv (BF16), and K/V (BF16) host buffers.
pub fn stageNemotronChsp(
    gpa: Allocator,
    staged: *const types.StagedPage,
    spec: types.NemotronSpec,
    diag: ?*types.Diag,
) types.Error!types.NemotronStagedHydration {
    const val = try validateNemotronChspInternal(staged, spec, diag);

    const ssm_out = try gpa.alloc(f32, @as(usize, spec.n_mamba) * val.ssm_per);
    errdefer gpa.free(ssm_out);
    const conv_out = try gpa.alloc(u16, @as(usize, spec.n_mamba) * val.conv_per);
    errdefer gpa.free(conv_out);
    const k_out = try gpa.alloc(u16, @as(usize, spec.n_attn) * val.kv_per);
    errdefer gpa.free(k_out);
    const v_out = try gpa.alloc(u16, @as(usize, spec.n_attn) * val.kv_per);
    errdefer gpa.free(v_out);

    try executeStageNemotronInto(&staged.payload.chsp, spec, val, .{
        .ssm_f32 = ssm_out,
        .conv_bf16 = conv_out,
        .k_bf16 = k_out,
        .v_bf16 = v_out,
    }, diag);

    return .{
        .n_pos = val.n_pos,
        .ssm_f32 = ssm_out,
        .conv_bf16 = conv_out,
        .k_bf16 = k_out,
        .v_bf16 = v_out,
    };
}
