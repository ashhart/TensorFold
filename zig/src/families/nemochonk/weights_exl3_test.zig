//! Host unit tests for NemoChonk Metal EXL3 loader validation, bounds, NAX gating, and upload error propagation.
const std = @import("std");
const config = @import("config.zig");
const backend = @import("backend.zig");
const kernels_exl3 = @import("kernels_exl3.zig");
const round = @import("round.zig");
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
        .fq2_rot_out = undefined,
        .fq2_rot_out_relu2_rot_in = undefined,
        .xp_bucket = undefined,
        .xp_gather_x = undefined,
        .xp_w2_out = undefined,
        .xp_fq2_w2_out = undefined,
        .xp_combine_norm_bf16 = undefined,
    };
    try t.expect(!p.hasNax());
}

test "nemochonk metal FITQ 2.0 validates fq3/fq2p5 shapes, mixed fused groups, word pairing, and slab sizing" {
    try t.expectEqual(weights_exl3.StemKind.none, try weights_exl3.checkFusedStemKinds(&.{ .none, .none }));
    try t.expectEqual(weights_exl3.StemKind.exl3, try weights_exl3.checkFusedStemKinds(&.{ .exl3, .exl3 }));
    try t.expectEqual(weights_exl3.StemKind.fq2, try weights_exl3.checkFusedStemKinds(&.{ .fq2, .fq2, .fq2 }));
    try t.expectError(error.TensorShape, weights_exl3.checkFusedStemKinds(&.{}));
    try t.expectError(error.MixedExl3FusedGroup, weights_exl3.checkFusedStemKinds(&.{ .exl3, .fq2 }));
    try t.expectError(error.MixedExl3FusedGroup, weights_exl3.checkFusedStemKinds(&.{ .fq2, .none }));

    try t.expectEqual(@as(u8, 103), try weights_exl3.validateFq2StreamShape(3, .{ 192, 256, 24, 1 }, 4096, 3072, false));
    try t.expectEqual(@as(u8, 125), try weights_exl3.validateFq2StreamShape(3, .{ 48, 8, 20, 1 }, 128, 768, true));
    try t.expectError(error.TensorShape, weights_exl3.validateFq2StreamShape(3, .{ 192, 256, 20, 1 }, 4096, 3072, false));
    try t.expectError(error.TensorShape, weights_exl3.validateFq2StreamShape(3, .{ 48, 8, 24, 1 }, 128, 768, true));
    try t.expectError(error.TensorShape, weights_exl3.validateFq2StreamShape(3, .{ 9, 9, 24, 1 }, 144, 144, false));

    // fq2p5 MoE slab: tile_b=80, sv_elem_b=4 -> 2*(48*8*80) + 128*4 + 128*2 + 768*4 = 65280
    try t.expectEqual(@as(usize, 65280), try weights_exl3.checkedExpertSlabBytesEx(768, 128, 80, 4));
    try t.expectError(error.InvalidExl3ActiveInter, weights_exl3.checkedExpertSlabBytesEx(768, 128, 80, 3));

    // Verify lossless word pairing for fq3 (words=24, ring=16) and fq2p5 (words=20, ring=20).
    var src24: [24 * 4]u8 = undefined;
    var dst24: [24 * 4]u8 = undefined;
    for (0..24) |i| std.mem.writeInt(u32, src24[i * 4 ..][0..4], @intCast(i), .little);
    weights_exl3.pairWordsTile(&dst24, &src24, 24, 16);
    for (0..8) |i| {
        try t.expectEqual(@as(u32, @intCast(i)), std.mem.readInt(u32, dst24[(2 * i) * 4 ..][0..4], .little));
        try t.expectEqual(@as(u32, @intCast(8 + i)), std.mem.readInt(u32, dst24[(2 * i + 1) * 4 ..][0..4], .little));
    }
    for (0..4) |i| {
        try t.expectEqual(@as(u32, @intCast(16 + i)), std.mem.readInt(u32, dst24[(16 + 2 * i) * 4 ..][0..4], .little));
        try t.expectEqual(@as(u32, @intCast(20 + i)), std.mem.readInt(u32, dst24[(16 + 2 * i + 1) * 4 ..][0..4], .little));
    }

    var buf20: [40 * 4]u8 = undefined;
    for (0..40) |i| std.mem.writeInt(u32, buf20[i * 4 ..][0..4], @intCast(i), .little);
    weights_exl3.pairWordsBufferInPlace(&buf20, 20, 20);
    for (0..2) |ti| for (0..10) |i| {
        const base = ti * 20;
        try t.expectEqual(@as(u32, @intCast(base + i)), std.mem.readInt(u32, buf20[(base + 2 * i) * 4 ..][0..4], .little));
        try t.expectEqual(@as(u32, @intCast(base + 10 + i)), std.mem.readInt(u32, buf20[(base + 2 * i + 1) * 4 ..][0..4], .little));
    };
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

const FakeMetalRec = struct {
    fail_at: ?usize = null,
    created: usize = 0,
    destroyed: usize = 0,
    live: usize = 0,
    double_free: usize = 0,
    alive: [128]bool = @splat(false),
    sizes: [128]usize = @splat(0),

    const Buf = struct {
        rec: *FakeMetalRec,
        id: usize,
        bytes: usize,

        pub fn deinit(self: Buf) void {
            if (!self.rec.alive[self.id]) {
                self.rec.double_free += 1;
                return;
            }
            self.rec.alive[self.id] = false;
            self.rec.destroyed += 1;
            self.rec.live -= 1;
        }
    };

    const Pipe = struct {
        rec: *FakeMetalRec,
        id: usize,

        pub fn init(_: void, rec: *FakeMetalRec, _: []const u8, _: bool) !Pipe {
            if (rec.fail_at) |at| if (rec.created == at) return error.PipelineInitFailed;
            const id = rec.created;
            rec.alive[id] = true;
            rec.created += 1;
            rec.live += 1;
            return .{ .rec = rec, .id = id };
        }

        pub fn deinit(self: Pipe) void {
            if (!self.rec.alive[self.id]) {
                self.rec.double_free += 1;
                return;
            }
            self.rec.alive[self.id] = false;
            self.rec.destroyed += 1;
            self.rec.live -= 1;
        }
    };

    pub fn buffer(self: *FakeMetalRec, bytes: usize, _: usize) !Buf {
        if (self.fail_at) |at| if (self.created == at) return error.InjectedBufferFailure;
        const id = self.created;
        self.alive[id] = true;
        self.sizes[id] = bytes;
        self.created += 1;
        self.live += 1;
        return .{ .rec = self, .id = id, .bytes = bytes };
    }
};

const FakeScratchSink = struct {
    const Entry = struct { name: []const u8, buf: FakeMetalRec.Buf };
    entries: [128]Entry = undefined,
    count: usize = 0,

    pub fn setField(self: *FakeScratchSink, comptime name: []const u8, buf: FakeMetalRec.Buf) void {
        self.entries[self.count] = .{ .name = name, .buf = buf };
        self.count += 1;
    }

    pub fn deinitAll(self: *FakeScratchSink) void {
        for (self.entries[0..self.count]) |entry| entry.buf.deinit();
    }

    pub fn bytesOf(self: *const FakeScratchSink, name: []const u8) ?usize {
        for (self.entries[0..self.count]) |entry| {
            if (std.mem.eql(u8, entry.name, name)) return entry.buf.bytes;
        }
        return null;
    }
};

test "nemochonk metal EXL3 dense scratch sizes cover shared-expert moe_inter, DSA, and GDP projections" {
    // Repro 1: dense_inter=128 < default moe_inter=4096 -> shared W1 prefill needs rows * moe_inter * 2 bytes.
    const cfg_small_dense = try config.parse(t.allocator, "{\"hidden_dim\":128,\"n_layers\":2,\"hybrid_layer_pattern\":\"ME\",\"gdp\":{}}");
    try t.expectEqual(@as(u32, 128), cfg_small_dense.dense_inter);
    try t.expectEqual(@as(u32, 4096), cfg_small_dense.moe_inter);
    {
        var rec = FakeMetalRec{};
        var sink = FakeScratchSink{};
        try round.Scratch.allocAll(FakeMetalRec.Buf, &rec, &cfg_small_dense, 2048, 4096, true, &sink);
        defer sink.deinitAll();
        try t.expect(sink.bytesOf("exl3_sums").? >= @as(usize, 2048) * 4096 * 2);
        try t.expect(sink.bytesOf("exl3_x_rot").? >= @as(usize, 2048) * 4096 * 2);
        try t.expect(sink.bytesOf("exl3_deq_w").? >= @as(usize, cfg_small_dense.gdpQkvgDim()) * cfg_small_dense.hidden * 2);
    }

    // Repro 2: admitted moe_inter=32768 -> shared W1/W2 prefill deq_w and sums must both cover moe_inter.
    const cfg_wide_moe = try config.parse(
        t.allocator,
        "{\"hidden_dim\":128,\"n_layers\":2,\"hybrid_layer_pattern\":\"ME\",\"gdp\":{},\"moe\":{\"expert_hidden_dim\":32768}}",
    );
    try weights_exl3.validateMoeDims(cfg_wide_moe.experts, cfg_wide_moe.topk, cfg_wide_moe.latent, cfg_wide_moe.moe_inter);
    {
        var rec = FakeMetalRec{};
        var sink = FakeScratchSink{};
        try round.Scratch.allocAll(FakeMetalRec.Buf, &rec, &cfg_wide_moe, 2048, 4096, true, &sink);
        defer sink.deinitAll();
        try t.expect(sink.bytesOf("exl3_deq_w").? >= @as(usize, 32768) * cfg_wide_moe.hidden * 2);
        try t.expect(sink.bytesOf("exl3_sums").? >= @as(usize, 2048) * 32768 * 2);
        try t.expect(sink.bytesOf("exl3_x_rot").? >= @as(usize, 2048) * 32768 * 2);
    }
    // Decode-only rows_max=1 still sizes exl3_sums for 4-split * 32 rows * moe_inter fp32.
    {
        var rec = FakeMetalRec{};
        var sink = FakeScratchSink{};
        try round.Scratch.allocAll(FakeMetalRec.Buf, &rec, &cfg_wide_moe, 1, 4096, true, &sink);
        defer sink.deinitAll();
        try t.expect(sink.bytesOf("exl3_sums").? >= @as(usize, 128) * 32768 * 4);
    }

    // Wide DSA QKV and wide GDP output projections stay bounded across all 8 dense EXL3 projections.
    const cfg_wide_attn = try config.parse(
        t.allocator,
        "{\"dim\":512,\"hidden_dim\":128,\"n_layers\":2,\"hybrid_layer_pattern\":\"ME\",\"n_heads\":64,\"n_kv_heads\":4,\"head_dim\":256,\"gdp\":{\"n_qk_heads\":32,\"n_v_heads\":32,\"qk_head_dim\":128,\"v_head_dim\":256,\"num_householder\":1},\"moe\":{\"expert_hidden_dim\":128}}",
    );
    {
        var rec = FakeMetalRec{};
        var sink = FakeScratchSink{};
        try round.Scratch.allocAll(FakeMetalRec.Buf, &rec, &cfg_wide_attn, 64, 4096, true, &sink);
        defer sink.deinitAll();
        try t.expect(sink.bytesOf("exl3_deq_w").? >= @as(usize, cfg_wide_attn.dsaQkvDim()) * cfg_wide_attn.hidden * 2);
        try t.expect(sink.bytesOf("exl3_sums").? >= @as(usize, 128) * cfg_wide_attn.dsaQkvDim() * 4);
        try t.expect(sink.bytesOf("exl3_x_rot").? >= @as(usize, 64) * cfg_wide_attn.gdpOutDim() * 2);
    }

    // Non-EXL3 checkpoints keep minimal 16-byte placeholders.
    {
        var rec = FakeMetalRec{};
        var sink = FakeScratchSink{};
        try round.Scratch.allocAll(FakeMetalRec.Buf, &rec, &cfg_wide_moe, 2048, 4096, false, &sink);
        defer sink.deinitAll();
        try t.expectEqual(@as(usize, 16), sink.bytesOf("exl3_x_rot").?);
        try t.expectEqual(@as(usize, 16), sink.bytesOf("exl3_sums").?);
        try t.expectEqual(@as(usize, 16), sink.bytesOf("exl3_deq_w").?);
    }
}

test "nemochonk metal EXL3 Pipelines.loadRequired cleans up partial prefix on failure" {
    for (0..10) |fail_at| {
        var rec = FakeMetalRec{ .fail_at = fail_at };
        try t.expectError(error.PipelineInitFailed, kernels_exl3.Pipelines.loadRequired(FakeMetalRec.Pipe, {}, &rec));
        try t.expectEqual(fail_at, rec.created);
        try t.expectEqual(fail_at, rec.destroyed);
        try t.expectEqual(@as(usize, 0), rec.live);
        try t.expectEqual(@as(usize, 0), rec.double_free);
    }
    var ok_rec = FakeMetalRec{};
    const pipes = try kernels_exl3.Pipelines.loadRequired(FakeMetalRec.Pipe, {}, &ok_rec);
    try t.expectEqual(@as(usize, 10), ok_rec.created);
    try t.expectEqual(@as(usize, 10), ok_rec.live);
    for (pipes) |pl| pl.deinit();
    try t.expectEqual(@as(usize, 0), ok_rec.live);
    try t.expectEqual(@as(usize, 10), ok_rec.destroyed);
    try t.expectEqual(@as(usize, 0), ok_rec.double_free);
}

test "nemochonk metal EXL3 Scratch.allocAll cleans up all earlier buffers on every partial failure" {
    const c = config.Config{};
    var probe_rec = FakeMetalRec{};
    var probe_sink = FakeScratchSink{};
    try round.Scratch.allocAll(FakeMetalRec.Buf, &probe_rec, &c, 64, 4096, true, &probe_sink);
    const total = probe_rec.created;
    try t.expect(total > 80);
    probe_sink.deinitAll();
    try t.expectEqual(@as(usize, 0), probe_rec.live);
    try t.expectEqual(@as(usize, 0), probe_rec.double_free);

    for (0..total) |fail_at| {
        var rec = FakeMetalRec{ .fail_at = fail_at };
        var sink = FakeScratchSink{};
        try t.expectError(error.InjectedBufferFailure, round.Scratch.allocAll(FakeMetalRec.Buf, &rec, &c, 64, 4096, true, &sink));
        try t.expectEqual(fail_at, rec.created);
        try t.expectEqual(fail_at, rec.destroyed);
        try t.expectEqual(@as(usize, 0), rec.live);
        try t.expectEqual(@as(usize, 0), rec.double_free);
    }
}
