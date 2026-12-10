//! The QSA storage contract for each admitted Flash Next checkpoint shape.

const flashnext_geom = @import("cuda_shape.zig");
const cuda = @import("cuda");

pub const Dtype = enum(u8) { bf16, e4m3fn };
pub const Scaling = enum(u8) { unit };
pub const Packing = enum(u8) { contiguous };
pub const Recipe = enum(u8) { tensorfold_bf16, qwen4_35b_vllm_qsa_fp8 };

pub const Descriptor = struct {
    recipe: Recipe,
    raw: Dtype,
    query: Dtype,
    pooled: Dtype,
    scaling: Scaling,
    packing: Packing,
};

/// vLLM's merged QSA FP8 indexer change (#54890); Qwen4's recipe enables the same indexer dtype.
pub const reference_revision = "94e26dd3dd7d6363b524c96521c78feb501bdc61";

/// Stable persistent-cache identity; bump the schema when value semantics change without a descriptor field change.
pub fn formatIdentity(d: Descriptor) u64 {
    return (@as(u64, 1) << 56) |
        @as(u64, @backingInt(d.recipe)) |
        (@as(u64, @backingInt(d.raw)) << 8) |
        (@as(u64, @backingInt(d.query)) << 16) |
        (@as(u64, @backingInt(d.pooled)) << 24) |
        (@as(u64, @backingInt(d.scaling)) << 32) |
        (@as(u64, @backingInt(d.packing)) << 40);
}

/// The pre-QSA-descriptor kept-state identity encoded only whether MTP rows were present.
pub fn keepsLegacyFacts(comptime d: Descriptor) bool {
    return d.recipe == .tensorfold_bf16;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    const qwen4_35b: Descriptor = .{
        .recipe = .qwen4_35b_vllm_qsa_fp8,
        .raw = .bf16,
        .query = .e4m3fn,
        .pooled = .e4m3fn,
        .scaling = .unit,
        .packing = .contiguous,
    };
    const bf16: Descriptor = .{
        .recipe = .tensorfold_bf16,
        .raw = .bf16,
        .query = .bf16,
        .pooled = .bf16,
        .scaling = .unit,
        .packing = .contiguous,
    };
    return struct {
        /// Only Qwen4-35B may opt into the recipe. Preserve BF16 for all other builds.
        pub const descriptor = if (flashnext_geom.isQwen4Moe(S) and cuda.kernels.flashnext_qwen4_qsa_fp8) qwen4_35b else bf16;
        pub const bf16_control_build = flashnext_geom.isQwen4Moe(S) and !cuda.kernels.flashnext_qwen4_qsa_fp8;
        /// The existing BF16 representation, exposed only for numerical-control tests of the Qwen4 recipe.
        pub const bf16_control_for_tests = bf16;
        pub const fp8_for_tests = qwen4_35b;
        pub const fp8 = descriptor.pooled == .e4m3fn;
        pub const query_bytes = elemBytes(descriptor.query);
        pub const pooled_bytes = elemBytes(descriptor.pooled);

        fn elemBytes(dtype: Dtype) usize {
            return switch (dtype) {
                .bf16 => 2,
                .e4m3fn => 1,
            };
        }
    };
}

test "QSA cache descriptors pin Qwen4-35B E4M3FN and preserve the existing Flash Next BF16 format" {
    const std = @import("std");
    const Qwen4 = NS(flashnext_geom.qwen4_moe);
    const FlashNext = NS(flashnext_geom.flashnext);

    try std.testing.expectEqual(Dtype.bf16, Qwen4.descriptor.raw);
    if (Qwen4.bf16_control_build) {
        try std.testing.expectEqual(Recipe.tensorfold_bf16, Qwen4.descriptor.recipe);
        try std.testing.expectEqual(Dtype.bf16, Qwen4.descriptor.query);
        try std.testing.expectEqual(Dtype.bf16, Qwen4.descriptor.pooled);
    } else {
        try std.testing.expectEqual(Recipe.qwen4_35b_vllm_qsa_fp8, Qwen4.descriptor.recipe);
        try std.testing.expectEqual(Dtype.e4m3fn, Qwen4.descriptor.query);
        try std.testing.expectEqual(Dtype.e4m3fn, Qwen4.descriptor.pooled);
    }
    try std.testing.expectEqual(Dtype.bf16, Qwen4.bf16_control_for_tests.query);
    try std.testing.expectEqual(Dtype.bf16, Qwen4.bf16_control_for_tests.pooled);
    try std.testing.expectEqual(Scaling.unit, Qwen4.descriptor.scaling);
    try std.testing.expectEqual(Packing.contiguous, Qwen4.descriptor.packing);
    try std.testing.expectEqual(!Qwen4.bf16_control_build, formatIdentity(Qwen4.descriptor) != formatIdentity(Qwen4.bf16_control_for_tests));
    try std.testing.expectEqualStrings("94e26dd3dd7d6363b524c96521c78feb501bdc61", reference_revision);

    try std.testing.expectEqual(Recipe.tensorfold_bf16, FlashNext.descriptor.recipe);
    try std.testing.expectEqual(Dtype.bf16, FlashNext.descriptor.query);
    try std.testing.expectEqual(Dtype.bf16, FlashNext.descriptor.pooled);
    try std.testing.expect(!FlashNext.fp8);
}
