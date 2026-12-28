//! FITQ 2.0 Metal kernel ABI structs, code metadata, and fail-closed host dispatch validation.
const std = @import("std");
pub const oracle = @import("fitq2_oracle.zig");

pub const alignment: u64 = 256;
pub const threads: u32 = 128;
pub const m_tile: u32 = 8;
pub const max_tg_bytes: u32 = 12 * 1024;
pub const max_dim: u32 = 0xFFFF_FC00;
pub const code_count: u32 = 16;
pub const plain8_code: u32 = 15;
pub const flag_input_rotated: u32 = 1 << 0;
pub const flag_slot_input: u32 = 1 << 1;
pub const flag_mask: u32 = flag_input_rotated | flag_slot_input;
pub const inactive_route: u32 = std.math.maxInt(u32);

pub const Code = enum(u32) {
    fq0p5 = 0,
    fq0p75 = 1,
    fq1 = 2,
    fq1p25 = 3,
    fq1p5 = 4,
    fq1p75 = 5,
    fq2 = 6,
    fq2p5 = 7,
    fq3 = 8,
    fq3p5 = 9,
    fq4 = 10,
    fq4p5 = 11,
    fq5 = 12,
    fq5p5 = 13,
    fq6 = 14,
    plain8 = 15,
};

pub const CodeSpec = struct {
    v: u8,
    l: u8,
    ks: u8,
    f_bits: u8,
    w_c: u8,
    w_f: u8,
    w: u8,
    sc: u8,
    delta: u8,
    centre: f32,
};

pub const code_specs = [code_count]CodeSpec{
    .{ .v = 16, .l = 32, .ks = 8, .f_bits = 0, .w_c = 4, .w_f = 0, .w = 4, .sc = 1, .delta = 0, .centre = 1.5 },
    .{ .v = 16, .l = 32, .ks = 12, .f_bits = 0, .w_c = 6, .w_f = 0, .w = 6, .sc = 1, .delta = 0, .centre = 1.0 },
    .{ .v = 8, .l = 32, .ks = 8, .f_bits = 0, .w_c = 8, .w_f = 0, .w = 8, .sc = 1, .delta = 0, .centre = 7.5 },
    .{ .v = 8, .l = 32, .ks = 10, .f_bits = 0, .w_c = 10, .w_f = 0, .w = 10, .sc = 1, .delta = 0, .centre = 15.0 },
    .{ .v = 8, .l = 32, .ks = 12, .f_bits = 0, .w_c = 12, .w_f = 0, .w = 12, .sc = 1, .delta = 0, .centre = 15.0 },
    .{ .v = 4, .l = 32, .ks = 7, .f_bits = 0, .w_c = 14, .w_f = 0, .w = 14, .sc = 1, .delta = 0, .centre = 15.0 },
    .{ .v = 4, .l = 32, .ks = 8, .f_bits = 0, .w_c = 16, .w_f = 0, .w = 16, .sc = 1, .delta = 0, .centre = 22.5 },
    .{ .v = 4, .l = 32, .ks = 10, .f_bits = 0, .w_c = 20, .w_f = 0, .w = 20, .sc = 1, .delta = 0, .centre = 22.5 },
    .{ .v = 4, .l = 32, .ks = 8, .f_bits = 1, .w_c = 16, .w_f = 8, .w = 24, .sc = 1, .delta = 8, .centre = 19.0 },
    .{ .v = 4, .l = 24, .ks = 6, .f_bits = 2, .w_c = 12, .w_f = 16, .w = 28, .sc = 1, .delta = 4, .centre = 21.0 },
    .{ .v = 4, .l = 32, .ks = 8, .f_bits = 2, .w_c = 16, .w_f = 16, .w = 32, .sc = 1, .delta = 4, .centre = 28.5 },
    .{ .v = 4, .l = 32, .ks = 10, .f_bits = 2, .w_c = 20, .w_f = 16, .w = 36, .sc = 1, .delta = 4, .centre = 28.5 },
    .{ .v = 4, .l = 32, .ks = 8, .f_bits = 3, .w_c = 16, .w_f = 24, .w = 40, .sc = 4, .delta = 7, .centre = 114.5 },
    .{ .v = 4, .l = 24, .ks = 6, .f_bits = 4, .w_c = 12, .w_f = 32, .w = 44, .sc = 3, .delta = 4, .centre = 97.5 },
    .{ .v = 4, .l = 32, .ks = 8, .f_bits = 4, .w_c = 16, .w_f = 32, .w = 48, .sc = 3, .delta = 4, .centre = 120.0 },
    .{ .v = 1, .l = 0, .ks = 0, .f_bits = 0, .w_c = 0, .w_f = 0, .w = 64, .sc = 1, .delta = 0, .centre = 128.0 },
};

/// Shared per-matrix descriptor matching `struct tf_fitq2_desc` in `fitq2_kernels.metal`.
pub const Desc = extern struct {
    payload_off: u64,
    s_row_off: u64,
    sign_in_off: u64,
    sign_out_off: u64,
    n: u32,
    k: u32,
    code: u32,
    rot_in: u32,
    rot_out: u32,
    unit: f32,
    flags: u32,
    pad: u32 = 0,
};

/// Dispatch parameter struct matching `struct tf_fitq2_call` in `fitq2_kernels.metal`.
pub const Call = extern struct {
    tokens: u32,
    topk: u32,
    num_experts: u32,
    desc_base: u32,
    desc_stride: u32,
    up_desc_base: u32,
    x_stride: u32,
    y_stride: u32,
};

/// Input-rotation parameter struct matching `struct tf_fitq2_rot_call` in `fitq2_kernels.metal`.
pub const RotCall = extern struct {
    tokens: u32,
    k: u32,
    rot_in: u32,
    x_stride: u32,
};

/// MoE mix parameter struct matching `struct tf_fitq2_mix_call` in `fitq2_kernels.metal`.
pub const MixCall = extern struct {
    hidden: u32,
    topk: u32,
    tokens: u32,
    pad: u32 = 0,
};

pub const Entry = struct {
    symbol: []const u8,
    tg_bytes: u32,
    buffers: u8,
};

pub const entries = [_]Entry{
    .{ .symbol = "tf_metal_fitq2_dequant", .tg_bytes = 0, .buffers = 5 },
    .{ .symbol = "tf_metal_fitq2_rot_in_bf16", .tg_bytes = 2048, .buffers = 4 },
    .{ .symbol = "tf_metal_fitq2_dense_bf16", .tg_bytes = 4096, .buffers = 5 },
    .{ .symbol = "tf_metal_fitq2_moe_bf16", .tg_bytes = 2048, .buffers = 6 },
    .{ .symbol = "tf_metal_fitq2_moe_gu_swiglu_bf16", .tg_bytes = 4096, .buffers = 6 },
    .{ .symbol = "tf_metal_fitq2_moe_mix_bf16", .tg_bytes = 0, .buffers = 6 },
};

pub const Error = error{
    Overflow,
    BadCode,
    BadShape,
    BadRotation,
    BadUnit,
    BadFlags,
    BadStride,
    BadDispatch,
    BadRoutes,
    DescOutOfRange,
    MixedGeometry,
    MisalignedBuffer,
    BufferOutOfBounds,
    ShortInput,
    ShortOutput,
    ShortSigns,
    ShortRoutes,
};

pub const DescExtents = struct {
    payload_bytes: u64,
    s_row_bytes: u64,
    sign_in_bytes: u64,
    sign_out_bytes: u64,
};

pub const DequantExtents = struct {
    groups: [3]u32,
    threads_grid: [3]u32,
    elements: u64,
    q_bytes: u64,
    w_bytes: u64,

    pub fn checkOutputs(d: DequantExtents, q_out_bytes: u64, w_out_bytes: u64) Error!void {
        if (q_out_bytes < d.q_bytes or w_out_bytes < d.w_bytes) return error.ShortOutput;
    }
};

pub const RotDispatch = struct {
    call: RotCall,
    groups: [3]u32,
    input_bytes: u64,
    signs_bytes: u64,
    output_bytes: u64,
};

pub const DenseDispatch = struct {
    call: Call,
    groups: [3]u32,
    input_bytes: u64,
    output_bytes: u64,
};

pub const MoeDispatch = struct {
    call: Call,
    groups: [3]u32,
    input_bytes: u64,
    output_bytes: u64,
    route_bytes: u64,
};

pub const MixDispatch = struct {
    call: MixCall,
    groups: [3]u32,
    experts_bytes: u64,
    weights_bytes: u64,
    shared_bytes: u64,
    gate_bytes: u64,
    out_bytes: u64,
};

fn add(a: u64, b: u64) Error!u64 {
    return std.math.add(u64, a, b) catch error.Overflow;
}

fn mul(a: u64, b: u64) Error!u64 {
    return std.math.mul(u64, a, b) catch error.Overflow;
}

pub fn rotationValid(b: u32, dim: u32) bool {
    return (b == 1 or b == 128 or b == 256 or b == 512) and dim != 0 and dim % b == 0;
}

pub fn signBytes(dim: u32) u64 {
    return ((@as(u64, dim) + 31) / 32) * 4;
}

pub fn payloadBytes(code: u32, n: u32, k: u32) Error!u64 {
    if (code >= code_count) return error.BadCode;
    if (n == 0 or k == 0 or n > max_dim or k > max_dim or n % 16 != 0 or k % 16 != 0) return error.BadShape;
    if (code == plain8_code) return mul(n, k);
    const tiles = try mul(n / 16, k / 16);
    return mul(tiles, @as(u64, code_specs[code].w) * 4);
}

pub fn scaleBytes(n: u32) Error!u64 {
    if (n == 0 or n > max_dim or n % 16 != 0) return error.BadShape;
    return mul(n, @sizeOf(f32));
}

fn validateDescCore(desc: Desc) Error!void {
    if (desc.pad != 0 or (desc.flags & ~flag_mask) != 0) return error.BadFlags;
    if (desc.code >= code_count) return error.BadCode;
    if (desc.n == 0 or desc.k == 0 or desc.n > max_dim or desc.k > max_dim or desc.n % 16 != 0 or desc.k % 16 != 0)
        return error.BadShape;
    if (!rotationValid(desc.rot_in, desc.k) or !rotationValid(desc.rot_out, desc.n)) return error.BadRotation;
    if (!std.math.isFinite(desc.unit)) return error.BadUnit;
    if (desc.code == plain8_code) {
        if (desc.unit != 1.0) return error.BadUnit;
    } else if (!(desc.unit > 0.0)) {
        return error.BadUnit;
    }
}

/// Validates a FITQ 2.0 descriptor's metadata, alignment, and byte extents against `weights_bytes`.
pub fn validateDesc(desc: Desc, weights_bytes: u64) Error!DescExtents {
    try validateDescCore(desc);
    const p_bytes = try payloadBytes(desc.code, desc.n, desc.k);
    if (desc.code != plain8_code and desc.payload_off % 4 != 0) return error.MisalignedBuffer;
    const p_end = try add(desc.payload_off, p_bytes);
    if (p_end > weights_bytes) return error.BufferOutOfBounds;

    const s_bytes = try scaleBytes(desc.n);
    if (desc.s_row_off % 4 != 0) return error.MisalignedBuffer;
    const s_end = try add(desc.s_row_off, s_bytes);
    if (s_end > weights_bytes) return error.BufferOutOfBounds;

    var si_bytes: u64 = 0;
    if (desc.rot_in > 1) {
        si_bytes = signBytes(desc.k);
        if (desc.sign_in_off % 4 != 0) return error.MisalignedBuffer;
        const si_end = try add(desc.sign_in_off, si_bytes);
        if (si_end > weights_bytes) return error.BufferOutOfBounds;
    }

    var so_bytes: u64 = 0;
    if (desc.rot_out > 1) {
        so_bytes = signBytes(desc.n);
        if (desc.sign_out_off % 4 != 0) return error.MisalignedBuffer;
        const so_end = try add(desc.sign_out_off, so_bytes);
        if (so_end > weights_bytes) return error.BufferOutOfBounds;
    }

    return .{
        .payload_bytes = p_bytes,
        .s_row_bytes = s_bytes,
        .sign_in_bytes = si_bytes,
        .sign_out_bytes = so_bytes,
    };
}

/// Computes overflow-checked dequantization output extents and dispatch grid for `desc`.
pub fn dequantBytes(desc: Desc) Error!DequantExtents {
    try validateDescCore(desc);
    const elements = try mul(desc.n, desc.k);
    const q_bytes = try mul(elements, @sizeOf(u8));
    const w_bytes = try mul(elements, @sizeOf(f32));
    return .{
        .groups = .{ (desc.k - 1) / threads + 1, desc.n, 1 },
        .threads_grid = .{ desc.k, desc.n, 1 },
        .elements = elements,
        .q_bytes = q_bytes,
        .w_bytes = w_bytes,
    };
}

/// Full fail-closed validation for `tf_metal_fitq2_dequant`.
pub fn validateDequantDispatch(
    descs: []const Desc,
    desc_idx: u32,
    weights_bytes: u64,
    q_out_bytes: u64,
    w_out_bytes: u64,
) Error!DequantExtents {
    if (desc_idx >= descs.len) return error.DescOutOfRange;
    const desc = descs[desc_idx];
    _ = try validateDesc(desc, weights_bytes);
    const ext = try dequantBytes(desc);
    try ext.checkOutputs(q_out_bytes, w_out_bytes);
    return ext;
}

/// Fail-closed host validation for `tf_metal_fitq2_rot_in_bf16`.
pub fn validateRotDispatch(
    call: RotCall,
    x_bf16_bytes: u64,
    signs_bytes: u64,
    y_f32_bytes: u64,
) Error!RotDispatch {
    if (call.tokens == 0) return error.BadDispatch;
    if (call.k == 0 or call.k > max_dim or call.k % 16 != 0) return error.BadShape;
    if (!rotationValid(call.rot_in, call.k)) return error.BadRotation;
    if (call.x_stride < call.k) return error.BadStride;

    const x_need = try mul(try mul(call.tokens, call.x_stride), @sizeOf(u16));
    const s_need: u64 = if (call.rot_in > 1) signBytes(call.k) else 0;
    const y_need = try mul(try mul(call.tokens, call.k), @sizeOf(f32));
    if (x_bf16_bytes < x_need) return error.ShortInput;
    if (signs_bytes < s_need) return error.ShortSigns;
    if (y_f32_bytes < y_need) return error.ShortOutput;

    return .{
        .call = call,
        .groups = .{ call.k / call.rot_in, call.tokens, 1 },
        .input_bytes = x_need,
        .signs_bytes = s_need,
        .output_bytes = y_need,
    };
}

/// Fail-closed host validation for `tf_metal_fitq2_dense_bf16`.
pub fn validateDenseDispatch(
    descs: []const Desc,
    call: Call,
    weights_bytes: u64,
    x_bytes: u64,
    y_bytes: u64,
) Error!DenseDispatch {
    if (call.tokens == 0) return error.BadDispatch;
    if (call.desc_base >= descs.len) return error.DescOutOfRange;
    const desc = descs[call.desc_base];
    if ((desc.flags & flag_slot_input) != 0) return error.BadFlags;
    _ = try validateDesc(desc, weights_bytes);
    if (call.x_stride < desc.k or call.y_stride < desc.n) return error.BadStride;

    const x_elem: u64 = if ((desc.flags & flag_input_rotated) != 0) @sizeOf(f32) else @sizeOf(u16);
    const x_need = try mul(try mul(call.tokens, call.x_stride), x_elem);
    const y_need = try mul(try mul(call.tokens, call.y_stride), @sizeOf(u16));
    if (x_bytes < x_need) return error.ShortInput;
    if (y_bytes < y_need) return error.ShortOutput;

    return .{
        .call = call,
        .groups = .{ desc.n / desc.rot_out, (call.tokens - 1) / m_tile + 1, 1 },
        .input_bytes = x_need,
        .output_bytes = y_need,
    };
}

/// Fail-closed host validation for `tf_metal_fitq2_moe_bf16` and `tf_metal_fitq2_moe_gu_swiglu_bf16`.
pub fn validateMoeDispatch(
    descs: []const Desc,
    call: Call,
    weights_bytes: u64,
    x_bytes: u64,
    y_bytes: u64,
    routes_bytes: u64,
    routes: ?[]const u32,
    fused_gu_swiglu: bool,
) Error!MoeDispatch {
    if (call.tokens == 0 or call.topk == 0 or call.num_experts == 0 or call.desc_stride == 0)
        return error.BadDispatch;
    if (call.desc_base >= descs.len) return error.DescOutOfRange;

    const d0 = descs[call.desc_base];
    _ = try validateDesc(d0, weights_bytes);
    if (fused_gu_swiglu) {
        if ((d0.flags & flag_input_rotated) == 0 or (d0.flags & flag_slot_input) != 0)
            return error.BadFlags;
    }

    for (0..call.num_experts) |e| {
        const g_idx = try add(call.desc_base, try mul(e, call.desc_stride));
        if (g_idx >= descs.len) return error.DescOutOfRange;
        const g = descs[@intCast(g_idx)];
        _ = try validateDesc(g, weights_bytes);
        if (g.n != d0.n or g.k != d0.k or g.rot_out != d0.rot_out or g.flags != d0.flags)
            return error.MixedGeometry;

        if (fused_gu_swiglu) {
            const u_idx = try add(call.up_desc_base, try mul(e, call.desc_stride));
            if (u_idx >= descs.len) return error.DescOutOfRange;
            const u = descs[@intCast(u_idx)];
            _ = try validateDesc(u, weights_bytes);
            if ((u.flags & flag_input_rotated) == 0 or (u.flags & flag_slot_input) != 0)
                return error.BadFlags;
            if (u.n != d0.n or u.k != d0.k or u.rot_out != d0.rot_out)
                return error.MixedGeometry;
        }
    }

    if (call.x_stride < d0.k or call.y_stride < d0.n) return error.BadStride;
    const out_rows = try mul(call.tokens, call.topk);
    const in_rows = if (!fused_gu_swiglu and (d0.flags & flag_slot_input) != 0)
        out_rows
    else
        @as(u64, call.tokens);
    const x_elem: u64 = if (fused_gu_swiglu or (d0.flags & flag_input_rotated) != 0)
        @sizeOf(f32)
    else
        @sizeOf(u16);
    const x_need = try mul(try mul(in_rows, call.x_stride), x_elem);
    const y_need = try mul(try mul(out_rows, call.y_stride), @sizeOf(u16));
    const r_need = try mul(out_rows, @sizeOf(u32));

    if (x_bytes < x_need) return error.ShortInput;
    if (y_bytes < y_need) return error.ShortOutput;
    if (routes_bytes < r_need) return error.ShortRoutes;

    if (routes) |ids| {
        if (ids.len != out_rows) return error.BadRoutes;
        for (ids) |id| {
            if (id >= call.num_experts and id != inactive_route) return error.BadRoutes;
        }
    }

    return .{
        .call = call,
        .groups = .{ d0.n / d0.rot_out, call.tokens, call.topk },
        .input_bytes = x_need,
        .output_bytes = y_need,
        .route_bytes = r_need,
    };
}

/// Fail-closed host validation for `tf_metal_fitq2_moe_mix_bf16`.
pub fn validateMixDispatch(
    call: MixCall,
    experts_bytes: u64,
    weights_bytes: u64,
    shared_bytes: u64,
    gate_bytes: u64,
    out_bytes: u64,
) Error!MixDispatch {
    if (call.pad != 0) return error.BadFlags;
    if (call.hidden == 0 or call.hidden > max_dim or call.topk == 0 or call.tokens == 0) return error.BadDispatch;
    const slots = try mul(call.tokens, call.topk);
    const exp_need = try mul(try mul(slots, call.hidden), @sizeOf(u16));
    const w_need = try mul(slots, @sizeOf(u16));
    const tok_h = try mul(call.tokens, call.hidden);
    const sh_need = try mul(tok_h, @sizeOf(u16));
    const g_need = try mul(call.tokens, @sizeOf(u16));
    if (experts_bytes < exp_need or weights_bytes < w_need or shared_bytes < sh_need or gate_bytes < g_need)
        return error.ShortInput;
    if (out_bytes < sh_need) return error.ShortOutput;
    return .{
        .call = call,
        .groups = .{ (call.hidden - 1) / threads + 1, call.tokens, 1 },
        .experts_bytes = exp_need,
        .weights_bytes = w_need,
        .shared_bytes = sh_need,
        .gate_bytes = g_need,
        .out_bytes = sh_need,
    };
}
