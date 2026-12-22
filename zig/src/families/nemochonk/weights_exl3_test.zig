//! Host unit tests for NemoChonk Metal EXL3 loader validation, bounds, NAX gating, and scheduling scope.
const std = @import("std");
const config = @import("config.zig");
const backend = @import("backend.zig");
const kernels_exl3 = @import("kernels_exl3.zig");
const weights_exl3 = @import("weights_exl3.zig");

const t = std.testing;

fn leI32(v: i32) [4]u8 {
    var b: [4]u8 = undefined;
    std.mem.writeInt(i32, &b, v, .little);
    return b;
}

test "nemochonk metal EXL3 validateFfnPair rejects both mixed EXL3/BF16 orders" {
    try weights_exl3.validateFfnPair(false, false);
    try weights_exl3.validateFfnPair(true, true);
    try t.expectError(error.MixedExl3FfnPair, weights_exl3.validateFfnPair(true, false));
    try t.expectError(error.MixedExl3FfnPair, weights_exl3.validateFfnPair(false, true));
}

test "nemochonk metal EXL3 validateSuhBytes requires non-empty identical transform bytes" {
    const a = [_]u8{ 0x00, 0x3c, 0x00, 0xbc, 0x00, 0x3c, 0x00, 0xbc };
    const b = [_]u8{ 0x00, 0x3c, 0x00, 0xbc, 0x00, 0x3c, 0x00, 0xbc };
    const diff = [_]u8{ 0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c, 0x00, 0xbc };
    try weights_exl3.validateSuhBytes(&a, &b);
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.validateSuhBytes(&a, &diff));
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.validateSuhBytes(&a, a[0..6]));
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.validateSuhBytes(&.{}, &.{}));
}

test "nemochonk metal EXL3 validateActiveI enforces sign, moe_inter ceiling, and 128-wide padding" {
    // Valid boundary points across 0..4096.
    const v0 = try weights_exl3.validateActiveI(&leI32(0), 4096);
    try t.expectEqual(@as(u32, 0), v0.active);
    try t.expectEqual(@as(u32, 128), v0.padded);

    const v127 = try weights_exl3.validateActiveI(&leI32(127), 4096);
    try t.expectEqual(@as(u32, 127), v127.active);
    try t.expectEqual(@as(u32, 128), v127.padded);

    const v128 = try weights_exl3.validateActiveI(&leI32(128), 4096);
    try t.expectEqual(@as(u32, 128), v128.active);
    try t.expectEqual(@as(u32, 128), v128.padded);

    const v129 = try weights_exl3.validateActiveI(&leI32(129), 4096);
    try t.expectEqual(@as(u32, 129), v129.active);
    try t.expectEqual(@as(u32, 256), v129.padded);

    const vmax = try weights_exl3.validateActiveI(&leI32(4096), 4096);
    try t.expectEqual(@as(u32, 4096), vmax.active);
    try t.expectEqual(@as(u32, 4096), vmax.padded);

    // Negative values, above moe_inter (e.g. 4097 -> 4224), i32 overflow, and invalid moe_inter must fail.
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(-1), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(std.math.minInt(i32)), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(4097), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(std.math.maxInt(i32)), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(128), 0));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(128), 192));
}

test "nemochonk metal EXL3 checkedExpertSlabBytes validates alignment and prevents overflow" {
    // 4bpw: latent=768 (48 tiles), padded=128 (8 tiles), tile_b=128 -> 2*(48*8*128) + 2*(128*2) + 768*2 = 100352
    const sz4 = try weights_exl3.checkedExpertSlabBytes(768, 128, 128);
    try t.expectEqual(@as(usize, 100352), sz4);
    // 3bpw: tile_b=96 -> 2*(48*8*96) + 2*256 + 1536 = 75776
    const sz3 = try weights_exl3.checkedExpertSlabBytes(768, 128, 96);
    try t.expectEqual(@as(usize, 75776), sz3);

    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(0, 128, 128));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(768, 64, 128));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(768, 128, 0));
    try t.expectError(error.Overflow, weights_exl3.checkedExpertSlabBytes(768, 4096, std.math.maxInt(usize)));
    try t.expectError(error.Overflow, weights_exl3.checkedAlign16(std.math.maxInt(usize)));
}

test "nemochonk metal EXL3 requires Metal 4 tensor units and rejects incomplete NAX pipelines" {
    try weights_exl3.requireTensorUnits(true);
    try t.expectError(error.Exl3RequiresMetal4Nax, weights_exl3.requireTensorUnits(false));

    var p = kernels_exl3.Pipelines{
        .rot_in = undefined,
        .rot_out = undefined,
        .rot_out_relu2_rot_in = undefined,
        .xp_bucket = undefined,
        .xp_gather_x = undefined,
        .xp_w2_out = undefined,
        .xp_combine_norm_bf16 = undefined,
    };
    try t.expect(!p.hasNax());
}

test "nemochonk metal EXL3 prefillRowsEx keeps ordinary BF16/MXFP4 checkpoints at 2048" {
    const flash = config.Config{ .hidden = 5632 };
    try t.expectEqual(@as(u32, 2048), backend.prefillRows(&flash));
    try t.expectEqual(@as(u32, 2048), backend.prefillRowsEx(&flash, false));
}

test "nemochonk metal EXL3 useSk4 depends only on matrix geometry (row-invariant)" {
    try t.expect(kernels_exl3.Pipelines.useSk4(3072, 3072));
    try t.expect(kernels_exl3.Pipelines.useSk4(3072, 12288));
    try t.expect(kernels_exl3.Pipelines.useSk4(768, 3072));
    try t.expect(!kernels_exl3.Pipelines.useSk4(12288, 3072));
    try t.expect(!kernels_exl3.Pipelines.useSk4(3072, 768));
}

test "nemochonk metal EXL3 weights.zig upload checks cb.failure and guards MXFP4 expert table" {
    const exl3_src = @embedFile("weights_exl3.zig");
    try t.expect(std.mem.indexOf(u8, exl3_src, "if (cb.failure())") != null);
    try t.expect(std.mem.indexOf(u8, exl3_src, "loadValidatedSharedSuh") != null);
    try t.expect(std.mem.indexOf(u8, exl3_src, "loadValidatedExpertSuh") != null);

    const w_src = @embedFile("weights.zig");
    try t.expect(std.mem.indexOf(u8, w_src, "errdefer if (table) |tb| tb.deinit();") != null);
    try t.expect(std.mem.indexOf(u8, w_src, "validateFfnPair(w1_exl3 != null, w2_exl3 != null)") != null);
    try t.expect(std.mem.indexOf(u8, w_src, "validateFfnPair(sw1_exl3 != null, sw2_exl3 != null)") != null);
}
