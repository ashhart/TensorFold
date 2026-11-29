//! CPU admission and layout controls for the GLM routed-TFQ3 tensor-parallel path.
const std = @import("std");
const core = @import("core");
const tp = @import("cuda_tfq3_tp.zig");
const residual = @import("cuda_tfq3_residual.zig");
const Config = @import("config.zig").Config;
const t = std.testing;

test "CUDA TFQ3: TP admits the routed Flash layout and names unsupported rank or dense layouts" {
    var c = Config{};
    try tp.admit(&c, 1, true);
    try tp.admit(&c, 2, false);
    try tp.admit(&c, 4, false);
    try t.expectError(error.UnsupportedTfq3World, tp.admit(&c, 3, false));
    try t.expectError(error.UnsupportedTfq3DensePartition, tp.admit(&c, 4, true));
    c.dsa = true;
    try t.expectError(error.UnsupportedTfq3Architecture, tp.admit(&c, 4, false));
}

test "CUDA TFQ3: TP residual admission requires declared group-64 affine metadata" {
    try t.expectEqual(@as(usize, 0), try tp.residualConfig(t.allocator, "{}"));
    try t.expectEqual(@as(usize, 64), try tp.residualConfig(t.allocator, "{\"quantization\":{\"bits\":8,\"group_size\":64}}"));
    try t.expectEqual(@as(usize, 64), try tp.residualConfig(t.allocator, "{\"quantization_config\":{\"bits\":4,\"group_size\":64}}"));
    for ([_][]const u8{
        "{\"quantization\":{\"bits\":8,\"group_size\":32}}",
        "{\"quantization\":{\"bits\":3,\"group_size\":64}}",
        "{\"quantization\":{\"bits\":8}}",
    }) |bad| try t.expectError(error.UnsupportedTfq3Residual, tp.residualConfig(t.allocator, bad));
}

test "CUDA TFQ3: TP absorbed DSA keys transpose exactly the rank's selected heads" {
    var values: [4 * 8 * 4]u16 = undefined;
    for (&values, 0..) |*v, i| v.* = @intCast(i);
    const eq: core.checkpoint.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 4, 8, 4, 0, 0 }, .bytes = std.mem.sliceAsBytes(&values) };
    const out = try tp.absorbedKeys(t.allocator, eq, 4, 8, 4, 1, 3);
    defer t.allocator.free(out);
    for (0..2) |h| for (0..4) |r| for (0..8) |col| try t.expectEqual(values[((h + 1) * 8 + col) * 4 + r], out[(h * 4 + r) * 8 + col]);
    try t.expectError(error.UnexpectedTensor, tp.absorbedKeys(t.allocator, eq, 4, 8, 4, 3, 5));
}

test "CUDA TFQ3: TP residual geometry preserves rank-three head axes and refuses mismatched metadata" {
    var words: [32]u32 = @splat(0);
    var scales: [2]u16 = @splat(0x3f80);
    const w: core.checkpoint.Tensor = .{ .dtype = .u32, .rank = 3, .shape = .{ 1, 2, 16, 0, 0 }, .bytes = std.mem.sliceAsBytes(&words) };
    var sc: core.checkpoint.Tensor = .{ .dtype = .bf16, .rank = 3, .shape = .{ 1, 2, 1, 0, 0 }, .bytes = std.mem.sliceAsBytes(&scales) };
    const g = try residual.geometry(w, sc, sc);
    try t.expectEqual(@as(usize, 2), g.rows);
    try t.expectEqual(@as(usize, 64), g.cols);
    sc.shape[1] = 1;
    try t.expectError(error.UnexpectedTensor, residual.geometry(w, sc, sc));
}

test "CUDA TFQ3: TP sidecar content and membership bind rank and cache identity without a folder-name dependency" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = "synthetic table identity" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = "synthetic expert identity" });
    const before = try tp.fingerprint(t.allocator, t.io, dir, @splat(0));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = "SYNTHETIC expert identity" });
    const after = try tp.fingerprint(t.allocator, t.io, dir, @splat(0));
    try t.expect(!std.mem.eql(u8, &before, &after));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_04.tffpw", .data = "another expert identity" });
    const added = try tp.fingerprint(t.allocator, t.io, dir, @splat(0));
    try t.expect(!std.mem.eql(u8, &added, &after));
}

test "CUDA TFQ3: TP prompt pairing preserves other formats and single-rank behavior" {
    try t.expect(!tp.paired(true, 4, true));
    try t.expect(!tp.paired(true, 2, true));
    try t.expect(tp.paired(true, 1, true));
    try t.expect(tp.paired(false, 4, true));
    try t.expect(!tp.paired(false, 4, false));
}

fn configureTfq4(a: std.mem.Allocator, path: []const u8, world: usize) !void {
    var c = Config{};
    const result: anyerror!void = tp.configure(a, t.io, path, &c, world, "{}");
    result catch |err| switch (err) {
        error.UnsupportedTfq4Partition => return,
        else => return err,
    };
    return error.TestUnexpectedResult;
}

test "CUDA TFQ3: TP configure refuses pure TFQ4 and releases host allocations while TP1 stays unchanged" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v4_e8p_tables.bin", .data = "table marker" });
    var expert: [16]u8 = @splat(0);
    const fmt = @import("cuda").tfq3_format;
    std.mem.writeInt(u32, expert[0..4], fmt.magic_tfpw, .little);
    std.mem.writeInt(u32, expert[4..8], fmt.format_version, .little);
    std.mem.writeInt(u32, expert[12..16], 1, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &expert });
    try t.expect(@import("cuda_tfq3.zig").isTfq3(t.allocator, t.io, path));
    var c = Config{};
    for ([_]usize{ 2, 4 }) |world| {
        try t.expectError(error.UnsupportedTfq4Partition, tp.configure(t.allocator, t.io, path, &c, world, "{}"));
        try t.checkAllAllocationFailures(t.allocator, configureTfq4, .{ path, world });
    }
    const before = c;
    try tp.configure(t.allocator, t.io, path, &c, 1, "{}");
    try t.expectEqualDeep(before, c);
    var d: @import("cuda").Driver = .{ .lib = undefined, .api = undefined };
    try t.expectEqual(@as(?*@import("cuda_tfq3.zig").Store, null), try tp.open(t.allocator, t.io, &d, path, &c, try @import("cuda_shard.zig").Share.of(&c, 0, 1)));
}
