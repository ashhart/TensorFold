//! The megakernel's variants: what each function constant may hold, the buffers it binds and how it dispatches.
const std = @import("std");

/// Weight storage: affine codes with one scale and bias a group, or bf16.
pub const Quant = enum(u32) { affine4 = 4, affine8 = 8, bf16 = 16 };
pub const Norm = enum(u32) { none = 0, rms = 1 };
pub const Activation = enum(u32) { none = 0, swiglu = 1 };
/// `token_shift` mixes two rows element by element: this one and the one `previous` names.
pub const Mixer = enum(u32) { none = 0, token_shift = 1 };
/// `routed` gives each output row its own expert and input row; `mixture` adds up `slots` of those by weight.
pub const Experts = enum(u32) { dense = 0, routed = 1, mixture = 2 };

pub const Refusal = error{ UnsupportedGroup, UnsupportedRowTile, UnsupportedShape, MissingBuffer };

/// The constants' names in the shader, by function-constant index.
pub const constant_names = [_][]const u8{
    "fc_quant", "fc_norm", "fc_act", "fc_mixer", "fc_moe", "fc_residual", "fc_group", "fc_rows",
};

/// The kernel's buffer indices.
pub const Binding = enum(u32) {
    x = 0,
    y = 1,
    shape = 2,
    gate_words = 3,
    gate_scales = 4,
    gate_biases = 5,
    up_words = 6,
    up_scales = 7,
    up_biases = 8,
    gain = 9,
    residual = 10,
    routes = 11,
    taps = 12,
    previous = 13,
};

pub const Variant = struct {
    quant: Quant,
    /// Weights to a scale and bias: 32, 64 or 128 for affine codes, 0 for bf16.
    group: u32,
    norm: Norm = .none,
    act: Activation = .none,
    mixer: Mixer = .none,
    moe: Experts = .dense,
    residual: bool = false,
    /// Input rows a SIMD-group projects per read of the weights: 1, 2 or 4, but 1 once rows pick their own expert.
    rows: u32 = 1,

    /// The eight values, by function-constant index.
    pub fn constants(v: Variant) [8]u32 {
        return .{
            @backingInt(v.quant),
            @backingInt(v.norm),
            @backingInt(v.act),
            @backingInt(v.mixer),
            @backingInt(v.moe),
            @intFromBool(v.residual),
            v.group,
            v.rows,
        };
    }

    pub fn check(v: Variant) Refusal!void {
        const grouped = switch (v.quant) {
            .affine4, .affine8 => v.group == 32 or v.group == 64 or v.group == 128,
            .bf16 => v.group == 0,
        };
        if (!grouped) return error.UnsupportedGroup;
        const tiled = v.rows == 1 or (v.moe == .dense and (v.rows == 2 or v.rows == 4));
        if (!tiled) return error.UnsupportedRowTile;
    }

    /// Whether this variant's kernel has a buffer at `b`; Metal drops the others from its signature.
    pub fn binds(v: Variant, b: Binding) bool {
        const affine = v.quant != .bf16;
        return switch (b) {
            .x, .y, .shape, .gate_words => true,
            .gate_scales, .gate_biases => affine,
            .up_words => v.act == .swiglu,
            .up_scales, .up_biases => affine and v.act == .swiglu,
            .gain => v.norm == .rms,
            .residual => v.residual,
            .routes => v.moe != .dense,
            .taps, .previous => v.mixer == .token_shift,
        };
    }

    /// The kernel's name with all eight constants, so no two variants share a pipeline label.
    pub fn label(v: Variant, buf: *[128]u8) []const u8 {
        const c = v.constants();
        const text = "tf_fluid_mega[{d},{d},{d},{d},{d},{d},{d},{d}]";
        return std.fmt.bufPrint(buf, text, .{ c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7] }) catch unreachable;
    }
};

/// Every variant the kernel accepts, owned by the caller.
pub fn all(gpa: std.mem.Allocator) ![]Variant {
    var list: std.ArrayList(Variant) = .empty;
    errdefer list.deinit(gpa);
    for (std.enums.values(Quant)) |quant| for ([_]u32{ 0, 32, 64, 128 }) |group| for ([_]u32{ 1, 2, 4 }) |rows|
        for (std.enums.values(Norm)) |norm| for (std.enums.values(Activation)) |act|
            for (std.enums.values(Mixer)) |mixer| for (std.enums.values(Experts)) |moe|
                for ([_]bool{ false, true }) |residual| {
                    const v: Variant = .{
                        .quant = quant,
                        .group = group,
                        .norm = norm,
                        .act = act,
                        .mixer = mixer,
                        .moe = moe,
                        .residual = residual,
                        .rows = rows,
                    };
                    v.check() catch continue;
                    try list.append(gpa, v);
                };
    return list.toOwnedSlice(gpa);
}

/// The kernel's `FmRoute`: the expert and input row of one route, and its weight in a mixture.
pub const Route = extern struct { expert: u32, source: u32, weight: f32 };

/// The kernel's `FmArgs`: `rows` output rows of `n` columns, from input rows of `k` elements.
pub const Shape = extern struct {
    k: u32,
    n: u32,
    rows: u32,
    /// Routes added into each row of a mixture; 1 for every other variant.
    slots: u32 = 1,
    eps: f32 = 1e-6,

    /// Lanes read 16 elements at a time and a threadgroup writes 4 columns; a width that leaves a part is refused.
    pub fn check(s: Shape, v: Variant) Refusal!void {
        try v.check();
        if (s.k == 0 or s.k % @max(16, v.group) != 0) return error.UnsupportedShape;
        if (s.n == 0 or s.n % 4 != 0 or s.rows == 0) return error.UnsupportedShape;
        if (s.slots == 0 or (s.slots != 1 and v.moe != .mixture)) return error.UnsupportedShape;
    }

    /// Threadgroups across the columns and down the rows; each is one SIMD-group of 32 lanes.
    pub fn grid(s: Shape, v: Variant) [2]u32 {
        return .{ s.n / 4, (s.rows - 1) / v.rows + 1 };
    }
};
