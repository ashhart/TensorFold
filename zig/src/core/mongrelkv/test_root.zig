//! Core MongrelKV host test entrypoint covering pure-Zig helpers, ABI sizes, conformance, and hydration layouts.
const std = @import("std");
const mk = @import("mongrelkv");
const testing = std.testing;

test "mongrelkv: pure-Zig EngineArch, hex normalization, and BF16 bounds" {
    try testing.expect(mk.EngineArch.gemma4.supports(.mkkv));
    try testing.expect(!mk.EngineArch.gemma4.supports(.mhsp));
    try testing.expect(mk.EngineArch.qwen4.supports(.mhsp));
    try testing.expect(mk.EngineArch.nemotron.supports(.chsp));
    try testing.expect(!mk.EngineArch.none.supports(.mkkv));
    try testing.expect(mk.EngineArch.gemma4.supportsLossless());
    try testing.expect(!mk.EngineArch.qwen4.supportsLossless());
    try testing.expect(!mk.EngineArch.nemotron.supportsLossless());
    try testing.expectEqualStrings("mkkv", mk.EngineArch.gemma4.formatName());
    try testing.expectEqualStrings("", mk.EngineArch.qwen4.formatName());
    try testing.expectEqualStrings("", mk.EngineArch.nemotron.formatName());
    try testing.expect(!mk.EngineArch.qwen4.isHybrid());
    try testing.expect(!mk.EngineArch.nemotron.isHybrid());

    var hex_out: [64]u8 = undefined;
    try testing.expect(mk.normalizeHex64("ABCDEF0123456789abcdef0123456789ABCDEF0123456789abcdef0123456789", &hex_out));
    try testing.expect(!mk.normalizeHex64("short", &hex_out));
    try testing.expectError(error.NumericInvalid, mk.f32ToBf16Finite(std.math.nan(f32)));
    try testing.expectError(error.NumericInvalid, mk.f32ToBf16Finite(std.math.inf(f32)));
    const one_bf = try mk.f32ToBf16Finite(1.0);
    try testing.expectEqual(@as(u16, 0x3F80), one_bf);
    try testing.expectEqual(@as(f32, 1.0), mk.bf16ToF32(one_bf));
}

test "mongrelkv: C11 ABI struct sizes match <mongrelkv.h> when enabled, and fail closed when disabled" {
    if (comptime !mk.build_enabled) {
        var diag: mk.Diag = .{};
        try mk.validateStartupConfig(testing.allocator, .{}, &diag);
        try testing.expectError(error.InvalidRequest, mk.validateStartupConfig(testing.allocator, .{ .require_base_fingerprint = true }, &diag));
        try testing.expectError(error.Disabled, mk.validateStartupConfig(testing.allocator, .{ .allow_inline = true }, &diag));
        try testing.expectError(error.Disabled, mk.loadAndStage(testing.allocator, .{ .allow_inline = true }, .{ .page_b64 = "AAAA" }, &diag));
        return;
    }
    var c_sizes: [15]usize = @splat(0);
    mk.c.mk_tf_abi_sizes(&c_sizes);
    const zig_sizes = [_]usize{
        @sizeOf(mk.c.mk_sha256_ctx_t),
        @sizeOf(mk.c.mk_mkkv_layer_view_t),
        @sizeOf(mk.c.mk_mkkv_page_t),
        @sizeOf(mk.c.mk_mkkv_layer_input_t),
        @sizeOf(mk.c.mk_hybrid_envelope_t),
        @sizeOf(mk.c.mk_mhsp_header_t),
        @sizeOf(mk.c.mk_mhsp_layer_row_t),
        @sizeOf(mk.c.mk_mhsp_layer_t),
        @sizeOf(mk.c.mk_mhsp_page_t),
        @sizeOf(mk.c.mk_chsp_header_t),
        @sizeOf(mk.c.mk_chsp_page_t),
        @sizeOf(mk.c.mk_rope_params_t),
        @sizeOf(mk.c.mk_manifest_t),
        @sizeOf(mk.c.mk_bundle_policy_t),
        @sizeOf(mk.c.mk_confined_bundle_t),
    };
    try testing.expectEqualSlices(usize, &c_sizes, &zig_sizes);
}

test {
    _ = @import("test_conformance.zig");
    _ = @import("test_layouts.zig");
    _ = @import("test_parity.zig");
    _ = @import("test_parity_hybrid.zig");
    _ = @import("test_wave2.zig");
    _ = @import("test_wave2_cache.zig");
}
