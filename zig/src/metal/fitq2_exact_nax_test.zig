//! Host ABI, validation, MockEnc zero-call, and symbol-boundary tests for fitq2_exact_nax.
const std = @import("std");
const exact = @import("fitq2_exact_nax_metal.zig");
const fitq = @import("fitq");
const sources = @import("kernel_sources");
const records = @import("exact_records");

const Grid = struct { width: usize, height: usize, depth: usize };

const MockEnc = struct {
    calls: usize = 0,
    dispatches: usize = 0,
    barriers: usize = 0,

    pub fn setPipeline(self: *MockEnc, _: usize) void {
        self.calls += 1;
    }
    pub fn setBuffer(self: *MockEnc, _: usize, _: usize, _: usize) void {
        self.calls += 1;
    }
    pub fn setBytes(self: *MockEnc, _: []const u8, _: usize) void {
        self.calls += 1;
    }
    pub fn memoryBarrierBuffers(self: *MockEnc) void {
        self.barriers += 1;
    }
    pub fn dispatchThreadgroups(self: *MockEnc, _: Grid, _: Grid) void {
        self.dispatches += 1;
    }
    pub fn dispatchThreads(self: *MockEnc, _: Grid, _: Grid) void {
        self.dispatches += 1;
    }
};

test "FITQ2 EXACT NAX ABI layout and weightBytes" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(exact.ExactArgs));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(exact.RowMeta));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(exact.MoeExactArgs));
    for (exact.code_w_words, 0..) |w, i| try std.testing.expectEqual(@as(u32, (@as(fitq.Code2, @fromBackingInt(@intCast(i)))).spec().W), w);
    try std.testing.expectEqual(@as(usize, 112), try exact.weightBytes(16, 16, exact.fq3p5_code));
    try std.testing.expectEqual(@as(usize, 160), try exact.weightBytes(16, 16, exact.fq5_code));
    try std.testing.expectEqual(@as(usize, 192), try exact.weightBytes(16, 16, exact.fq6_code));
    try std.testing.expectEqual(@as(usize, 256), try exact.weightBytes(16, 16, exact.plain8_code));
    try std.testing.expectError(exact.Error.InvalidCode, exact.weightBytes(16, 16, 16));
    try std.testing.expectError(exact.Error.InvalidShape, exact.weightBytes(15, 16, 12));
}

test "FITQ2 EXACT NAX MockEnc zero-call rejections and valid paths" {
    var enc = MockEnc{};
    const bad_sk = exact.ExactArgs{ .m = 1, .n = 64, .k = 128, .code = 12, .slices = 3, .split_k = 0, .top_k = 1, .flags = 0 };
    try std.testing.expectError(exact.Error.InvalidSplitK, exact.encodeDenseDecode(&enc, 1, 2, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, 0x70000, 0x80000, bad_sk));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);

    const bad_k_nax = exact.ExactArgs{ .m = 128, .n = 64, .k = 64, .code = 12, .slices = 3, .split_k = 1, .top_k = 1, .flags = 0 };
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeDenseNax(&enc, 1, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, bad_k_nax));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);

    const alias_a = exact.ExactArgs{ .m = 1, .n = 64, .k = 128, .code = 12, .slices = 3, .split_k = 4, .top_k = 1, .flags = 0 };
    try std.testing.expectError(exact.Error.AliasedBuffer, exact.encodeDenseDecode(&enc, 1, 2, 0x10000, 0x10010, 0x30000, 0x40000, 0x50000, 0x60000, 0x70000, 0x80000, alias_a));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);

    const bad_slices = exact.ExactArgs{ .m = 1, .n = 64, .k = 128, .code = 12, .slices = 2, .split_k = 1, .top_k = 1, .flags = 0 };
    try std.testing.expectError(exact.Error.InvalidSlices, exact.encodeRows(&enc, 1, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, bad_slices));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);

    const ok_d = exact.ExactArgs{ .m = 1, .n = 64, .k = 128, .code = 12, .slices = 3, .split_k = 4, .top_k = 1, .flags = 0 };
    try exact.encodeDenseDecode(&enc, 1, 2, 0x100000, 0x200000, 0x300000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, ok_d);
    try std.testing.expectEqual(@as(usize, 2), enc.dispatches);
    try std.testing.expectEqual(@as(usize, 1), enc.barriers);

    var menc = MockEnc{};
    const bad_tk = exact.MoeExactArgs{ .m = 1, .n = 64, .k = 128, .top_k = 11, .num_experts = 10, .slices = 3, .split_k = 1, .flags = 0 };
    try std.testing.expectError(exact.Error.InvalidTopK, exact.encodeMoeDecode(&menc, 1, 2, 0x100000, 0x200000, 0x300000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0x900000, bad_tk));
    try std.testing.expectEqual(@as(usize, 0), menc.calls);

    const ok_m = exact.MoeExactArgs{ .m = 64, .n = 64, .k = 128, .top_k = 2, .num_experts = 4, .slices = 3, .split_k = 1, .flags = 0 };
    try exact.encodeMoeNax(&menc, 1, 0x100000, 0x200000, 0x300000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0x900000, 4, 32, 32, ok_m);
    try std.testing.expectEqual(@as(usize, 1), menc.dispatches);
}

test "FITQ2 EXACT NAX huge u32 dimensions reject with InvalidShape" {
    var enc = MockEnc{};
    const huge_d = exact.ExactArgs{
        .m = std.math.maxInt(u32),
        .n = std.math.maxInt(u32) - 15,
        .k = std.math.maxInt(u32) - 127,
        .code = exact.plain8_code,
        .slices = 3,
        .split_k = 64,
        .top_k = 1,
        .flags = 0,
    };
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeRows(&enc, 1, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, huge_d));
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeDenseDecode(&enc, 1, 2, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, 0x70000, 0x80000, huge_d));
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeDenseNax(&enc, 1, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, huge_d));
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeDenseKulisch(&enc, 1, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, huge_d));
    const huge_m = exact.MoeExactArgs{
        .m = std.math.maxInt(u32),
        .n = std.math.maxInt(u32) - 15,
        .k = std.math.maxInt(u32) - 127,
        .top_k = 1,
        .num_experts = std.math.maxInt(u32),
        .slices = 3,
        .split_k = 64,
        .flags = 0,
    };
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeMoeDecode(&enc, 1, 2, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, 0x70000, 0x80000, 0x90000, huge_m));
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeMoeNax(&enc, 1, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, 0x70000, 0x80000, 0x90000, 1, 1, 32, huge_m));
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeMoeKulisch(&enc, 1, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, huge_m));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);
}

test "FITQ2 EXACT NAX dense split-K reduction count overflow rejects before dispatch" {
    var enc = MockEnc{};
    const a = exact.ExactArgs{ .m = 4, .n = 1 << 30, .k = 16, .code = exact.plain8_code, .slices = 3, .split_k = 2, .top_k = 1, .flags = 0 };
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeDenseDecode(&enc, 1, 2, 0x10000, 0x20000, 0x30000, 0x40000, 0x50000, 0x60000, 0x70000, 0x80000, a));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);
}

test "FITQ2 EXACT NAX MoE split-K reduction count overflow rejects before dispatch" {
    var enc = MockEnc{};
    const a = exact.MoeExactArgs{ .m = 4, .n = 1 << 30, .k = 16, .top_k = 4, .num_experts = 4, .slices = 3, .split_k = 2, .flags = 0 };
    try std.testing.expectError(exact.Error.InvalidShape, exact.encodeMoeDecode(&enc, 1, 2, 0x100000, 0x200000, 0x300000, 0x400000, 0x500000, 0x600000, 0x700000, 0x800000, 0x900000, a));
    try std.testing.expectEqual(@as(usize, 0), enc.calls);
}

test "FITQ2 EXACT NAX shader symbol boundary and negative mutations" {
    const dsrc = sources.core_fitq2_exact_nax;
    const msrc = sources.core_fitq2_exact_nax_moe;
    for (exact.dense_symbols) |s| try std.testing.expect(exact.hasKernelSymbol(dsrc, s));
    for (exact.dense_nax_symbols) |s| try std.testing.expect(exact.hasKernelSymbol(dsrc, s));
    for (exact.moe_symbols) |s| try std.testing.expect(exact.hasKernelSymbol(msrc, s));
    for (exact.moe_nax_symbols) |s| try std.testing.expect(exact.hasKernelSymbol(msrc, s));

    // Negative mutations: suffix/prefix/comment fakes must NOT match!
    try std.testing.expect(!exact.hasKernelSymbol(dsrc, "tf_fq2_exact_dec_fq5_broken"));
    try std.testing.expect(!exact.hasKernelSymbol(dsrc, "fake_tf_fq2_exact_dec_fq5"));
    try std.testing.expect(!exact.hasKernelSymbol("// void tf_fq2_exact_dec_fq5(void)", "tf_fq2_exact_dec_fq5"));
    try std.testing.expect(!exact.hasKernelSymbol("void tf_fq2_exact_dec_fq5_extra()", "tf_fq2_exact_dec_fq5"));

    // Every Gate 5 record must name a real shader symbol in its corresponding source.
    for (records.metal) |rec| {
        const idx = std.mem.lastIndexOfScalar(u8, rec.name, ' ').?;
        const fn_name = rec.name[idx + 1 ..];
        const is_moe = std.mem.indexOf(u8, rec.name, " MOE ") != null;
        const src = if (is_moe) msrc else dsrc;
        try std.testing.expect(exact.hasKernelSymbol(src, fn_name));
    }
    try std.testing.expectEqualStrings("tf_fq2_exact_dec_fq5", exact.pickDenseDecodeKernel(12));
    try std.testing.expectEqualStrings("tf_fq2_nax_fq6_s4_8sg", exact.pickDenseNaxKernel(14, 4));
    try std.testing.expectEqualStrings("tf_fq2_nax_moe_64x64_s3", exact.pickMoeNaxKernel(40, 3));
    try std.testing.expectEqualStrings("tf_fq2_nax_moe_32x64_s3", exact.pickMoeNaxKernel(10, 3));
}
