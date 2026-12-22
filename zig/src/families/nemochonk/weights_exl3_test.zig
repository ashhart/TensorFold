//! Host unit tests for NemoChonk Metal EXL3 loader validation, bounds, NAX gating, and upload error propagation.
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

const FakeSuhEntry = struct {
    name: []const u8,
    dim: u32,
    data: []const u8,
};

const FakeSuhReader = struct {
    entries: []const FakeSuhEntry,

    pub fn get(r: FakeSuhReader, name: []const u8, dim: u32) ![]const u8 {
        for (r.entries) |entry| {
            if (std.mem.eql(u8, entry.name, name)) {
                if (entry.dim != dim) return error.TensorShape;
                return entry.data;
            }
        }
        return error.MissingTensor;
    }

    pub fn bytes(_: FakeSuhReader, data: []const u8) []const u8 {
        return data;
    }
};

const FakeCmdBuf = struct {
    committed: bool = false,
    waited: bool = false,
    err_msg: ?[]const u8 = null,

    pub fn commit(cb: *FakeCmdBuf) void {
        cb.committed = true;
    }

    pub fn wait(cb: *FakeCmdBuf) void {
        cb.waited = true;
    }

    pub fn failure(cb: *const FakeCmdBuf) ?[]const u8 {
        return cb.err_msg;
    }
};

test "nemochonk metal EXL3 rejects mixed EXL3/BF16 FFN pairs and fused groups in all orders" {
    try weights_exl3.validateFfnPair(false, false);
    try weights_exl3.validateFfnPair(true, true);
    try t.expectError(error.MixedExl3FfnPair, weights_exl3.validateFfnPair(true, false));
    try t.expectError(error.MixedExl3FfnPair, weights_exl3.validateFfnPair(false, true));

    try t.expect(!(try weights_exl3.checkFusedTrellisGroup(&.{ false, false, false })));
    try t.expect(try weights_exl3.checkFusedTrellisGroup(&.{ true, true, true, true }));
    try t.expectError(error.TensorShape, weights_exl3.checkFusedTrellisGroup(&.{}));
    try t.expectError(error.MixedExl3FusedGroup, weights_exl3.checkFusedTrellisGroup(&.{ false, true, false }));
    try t.expectError(error.MixedExl3FusedGroup, weights_exl3.checkFusedTrellisGroup(&.{ true, false, true }));
    try t.expectError(error.MixedExl3FusedGroup, weights_exl3.checkFusedTrellisGroup(&.{ true, true, false }));
}

test "nemochonk metal EXL3 enforces positive 128-element FWHT tile multiples on dense and fused projections" {
    try weights_exl3.validateDenseDims(128, 128);
    try weights_exl3.validateDenseDims(3072, 12288);
    for ([_][2]u32{
        .{ 0, 128 },
        .{ 128, 0 },
        .{ 64, 128 },
        .{ 128, 64 },
        .{ 144, 128 },
        .{ 128, 144 },
        .{ 144, 144 },
        .{ 3072, 192 },
    }) |nk| {
        try t.expectError(error.TensorShape, weights_exl3.validateDenseDims(nk[0], nk[1]));
    }

    // Fused projection dims must each be positive multiples of 128 and not overflow sum_n.
    try t.expectEqual(@as(u32, 4608), try weights_exl3.validateFusedDenseDims(&.{ 4096, 256, 256 }, 3072));
    try t.expectEqual(@as(u32, 18432), try weights_exl3.validateFusedDenseDims(&.{ 3072, 9216, 4608, 1536 }, 3072));
    try t.expectError(error.TensorShape, weights_exl3.validateFusedDenseDims(&.{}, 3072));
    try t.expectError(error.TensorShape, weights_exl3.validateFusedDenseDims(&.{ 144, 112 }, 3072));
    try t.expectError(error.TensorShape, weights_exl3.validateFusedDenseDims(&.{ 256, 144 }, 3072));
    try t.expectError(error.TensorShape, weights_exl3.validateFusedDenseDims(&.{ 256, 256 }, 144));
    try t.expectError(error.Overflow, weights_exl3.validateFusedDenseDims(&.{ 0xFFFF_FF80, 128 }, 128));

    // Trellis shape validation enforces rank-3 [K/16, N/16, 64|48] on 128-aligned dims only.
    try t.expectEqual(@as(u8, 4), try weights_exl3.validateTrellisShape(3, .{ 192, 256, 64, 1 }, 4096, 3072));
    try t.expectEqual(@as(u8, 3), try weights_exl3.validateTrellisShape(3, .{ 192, 256, 48, 1 }, 4096, 3072));
    try t.expectError(error.TensorShape, weights_exl3.validateTrellisShape(3, .{ 9, 9, 64, 1 }, 144, 144));
    try t.expectError(error.TensorShape, weights_exl3.validateTrellisShape(2, .{ 192, 256, 64, 1 }, 4096, 3072));
    try t.expectError(error.TensorShape, weights_exl3.validateTrellisShape(3, .{ 192, 256, 32, 1 }, 4096, 3072));
    try t.expectError(error.TensorShape, weights_exl3.validateTrellisShape(3, .{ 191, 256, 64, 1 }, 4096, 3072));
}

test "nemochonk metal EXL3 validates shared .suh presence and bit equality across fused stems and experts" {
    const suh_a = [_]u8{ 0x00, 0x3c, 0x00, 0xbc, 0x00, 0x3c, 0x00, 0xbc };
    const suh_b = [_]u8{ 0x00, 0x3c, 0x00, 0xbc, 0x00, 0x3c, 0x00, 0xbc };
    const suh_diff = [_]u8{ 0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c, 0x00, 0xbc };
    try weights_exl3.validateSuhBytes(&suh_a, &suh_b);
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.validateSuhBytes(&suh_a, &suh_diff));
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.validateSuhBytes(&suh_a, suh_a[0..6]));
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.validateSuhBytes(&.{}, &.{}));

    const stems = [_][]const u8{ "layers.0.attention.wq", "layers.0.attention.wk", "layers.0.attention.wv" };
    const fused_ok = FakeSuhReader{ .entries = &.{
        .{ .name = "layers.0.attention.wq.suh", .dim = 128, .data = &suh_a },
        .{ .name = "layers.0.attention.wk.suh", .dim = 128, .data = &suh_b },
        .{ .name = "layers.0.attention.wv.suh", .dim = 128, .data = &suh_a },
    } };
    const got = try weights_exl3.loadSharedSuhChecked([]const u8, fused_ok, &stems, 128);
    try t.expectEqualSlices(u8, &suh_a, got);

    const fused_missing = FakeSuhReader{ .entries = &.{
        .{ .name = "layers.0.attention.wq.suh", .dim = 128, .data = &suh_a },
        .{ .name = "layers.0.attention.wk.suh", .dim = 128, .data = &suh_b },
    } };
    try t.expectError(error.MissingTensor, weights_exl3.loadSharedSuhChecked([]const u8, fused_missing, &stems, 128));

    const fused_mismatch = FakeSuhReader{ .entries = &.{
        .{ .name = "layers.0.attention.wq.suh", .dim = 128, .data = &suh_a },
        .{ .name = "layers.0.attention.wk.suh", .dim = 128, .data = &suh_b },
        .{ .name = "layers.0.attention.wv.suh", .dim = 128, .data = &suh_diff },
    } };
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.loadSharedSuhChecked([]const u8, fused_mismatch, &stems, 128));

    const xp_ok = FakeSuhReader{ .entries = &.{
        .{ .name = "layers.5.experts.0.w1.suh", .dim = 768, .data = &suh_a },
        .{ .name = "layers.5.experts.1.w1.suh", .dim = 768, .data = &suh_b },
        .{ .name = "layers.5.experts.2.w1.suh", .dim = 768, .data = &suh_a },
    } };
    const got_xp = try weights_exl3.loadExpertSuhChecked([]const u8, xp_ok, "layers.5", 3, 768);
    try t.expectEqualSlices(u8, &suh_a, got_xp);

    const xp_missing = FakeSuhReader{ .entries = &.{
        .{ .name = "layers.5.experts.0.w1.suh", .dim = 768, .data = &suh_a },
        .{ .name = "layers.5.experts.1.w1.suh", .dim = 768, .data = &suh_b },
    } };
    try t.expectError(error.MissingTensor, weights_exl3.loadExpertSuhChecked([]const u8, xp_missing, "layers.5", 3, 768));

    const xp_mismatch = FakeSuhReader{ .entries = &.{
        .{ .name = "layers.5.experts.0.w1.suh", .dim = 768, .data = &suh_a },
        .{ .name = "layers.5.experts.1.w1.suh", .dim = 768, .data = &suh_diff },
        .{ .name = "layers.5.experts.2.w1.suh", .dim = 768, .data = &suh_a },
    } };
    try t.expectError(error.Exl3TransformMismatch, weights_exl3.loadExpertSuhChecked([]const u8, xp_mismatch, "layers.5", 3, 768));
}

test "nemochonk metal EXL3 validates MoE dims, signed active_i, padded widths, and slab sizing" {
    try weights_exl3.validateMoeDims(512, 10, 768, 4096);
    try weights_exl3.validateMoeDims(512, 16, 1536, 7168);
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateMoeDims(0, 10, 768, 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateMoeDims(513, 10, 768, 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateMoeDims(512, 0, 768, 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateMoeDims(512, 17, 768, 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateMoeDims(512, 10, 144, 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateMoeDims(512, 10, 2176, 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateMoeDims(512, 10, 768, 192));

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

    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(-1), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(std.math.minInt(i32)), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(4097), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(std.math.maxInt(i32)), 4096));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(128), 0));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.validateActiveI(&leI32(128), 192));

    // 4bpw: latent=768 (48 tiles), padded=128 (8 tiles), tile_b=128 -> 2*(48*8*128) + 2*(128*2) + 768*2 = 100352
    try t.expectEqual(@as(usize, 100352), try weights_exl3.checkedExpertSlabBytes(768, 128, 128));
    // 3bpw: tile_b=96 -> 2*(48*8*96) + 2*256 + 1536 = 75776
    try t.expectEqual(@as(usize, 75776), try weights_exl3.checkedExpertSlabBytes(768, 128, 96));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(0, 128, 128));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(768, 64, 128));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytes(768, 128, 0));
    try t.expectError(error.Overflow, weights_exl3.checkedExpertSlabBytes(768, 4096, std.math.maxInt(usize)));
    try t.expectError(error.Overflow, weights_exl3.checkedAlign16(std.math.maxInt(usize)));
}

test "nemochonk metal EXL3 commitWaitUpload propagates GPU upload failures" {
    var ok_cb = FakeCmdBuf{};
    try weights_exl3.commitWaitUpload(&ok_cb);
    try t.expect(ok_cb.committed);
    try t.expect(ok_cb.waited);

    var fail_cb = FakeCmdBuf{ .err_msg = "simulated command buffer fault" };
    try t.expectError(error.GpuFailed, weights_exl3.commitWaitUpload(&fail_cb));
    try t.expect(fail_cb.committed);
    try t.expect(fail_cb.waited);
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

test "nemochonk metal EXL3 keeps ordinary BF16/MXFP4 prefill cap and row-invariant SK4 selection" {
    const flash = config.Config{ .hidden = 5632 };
    try t.expectEqual(@as(u32, 2048), backend.prefillRows(&flash));
    try t.expectEqual(@as(u32, 2048), backend.prefillRowsEx(&flash, false));

    try t.expect(kernels_exl3.Pipelines.useSk4(3072, 3072));
    try t.expect(kernels_exl3.Pipelines.useSk4(3072, 12288));
    try t.expect(kernels_exl3.Pipelines.useSk4(768, 3072));
    try t.expect(!kernels_exl3.Pipelines.useSk4(12288, 3072));
    try t.expect(!kernels_exl3.Pipelines.useSk4(3072, 768));
}

test "nemochonk metal EXL3 loader wiring preserves upload error check and MXFP4 expert table errdefer" {
    const exl3_src = @embedFile("weights_exl3.zig");
    try t.expect(std.mem.indexOf(u8, exl3_src, "try commitWaitUpload(cb);") != null);
    try t.expect(std.mem.indexOf(u8, exl3_src, "loadValidatedSharedSuh") != null);
    try t.expect(std.mem.indexOf(u8, exl3_src, "loadValidatedExpertSuh") != null);

    const w_src = @embedFile("weights.zig");
    try t.expect(std.mem.indexOf(u8, w_src, "errdefer if (table) |tb| tb.deinit();") != null);
    try t.expect(std.mem.indexOf(u8, w_src, "errdefer if (mmoe_table_owned) if (mmoe.table) |tb| tb.deinit();") != null);
    try t.expect(std.mem.indexOf(u8, w_src, "validateFfnPair(w1_exl3 != null, w2_exl3 != null)") != null);
    try t.expect(std.mem.indexOf(u8, w_src, "validateFfnPair(sw1_exl3 != null, sw2_exl3 != null)") != null);
}
