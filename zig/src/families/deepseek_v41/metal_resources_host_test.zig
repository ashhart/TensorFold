//! Resource regressions over production constructors with a host Metal trace.
const std = @import("std");
const t = std.testing;
const mtl = @import("metal");
const ix = @import("metal/index.zig");
const cp = @import("metal/compress.zig");
const kv = @import("metal/kv.zig");
const Config = @import("dsv41").config.Config;

test "exact keys: unset handoff keeps ordinary constructor resources" {
    mtl.reset();
    var index = try ix.Pipelines.load(.{});
    defer index.deinit();
    var compress = try cp.Pipelines.load(.{});
    defer compress.deinit();
    try t.expectEqual(@as(usize, 9), mtl.created);
    try t.expectEqual(@as(usize, 2), mtl.libraries);
    const names = [_][]const u8{
        "tf_dsv41_ix_scores",    "tf_dsv41_ix_scores_dec", "tf_dsv41_ix_scores_dec_segs",
        "tf_dsv41_c_pool2",      "tf_dsv41_c_fp4rt",       "tf_dsv41_c_fp4pack",
        "tf_dsv41_c_pool2_segs", "tf_dsv41_c_fp4rt_segs",  "tf_dsv41_c_fp4pack_segs",
    };
    for (names, mtl.names[0..mtl.created]) |want, got| try t.expectEqualStrings(want, got);
    const main_sources = [_][]const u8{ "20cfcec17ba832aa150aaff7f2f1e3585f3898b799609c4e5884882a54bdf8e9", "26b756472ca01dc2d7f69692d0720fb6433e8eb2af5be3bf246bac98fe9a00e0" };
    for (main_sources, mtl.hashes[0..mtl.libraries]) |want, got| {
        try t.expectEqualStrings(want, &std.fmt.bytesToHex(got, .lower));
    }
    const c: Config = .{ .layers = 1, .kv_sources = .of(&.{0}), .compress_ratios = .of(&.{2}), .dspark_targets = .of(&.{}) };
    var slot = try kv.Slot.init(t.allocator, .{}, &c, 8);
    defer slot.deinit();
    try t.expectEqual(@as(u32, 68), slot.regions[0].key_bytes);
    try t.expect(slot.exactKeys() == null);
    try t.expectEqual(@as(usize, 9), mtl.created);
    try t.expectEqual(@as(usize, 2), mtl.libraries);
}

fn config() Config {
    return .{ .layers = 1, .kv_sources = .of(&.{0}), .compress_ratios = .of(&.{2}), .dspark_targets = .of(&.{}) };
}

fn freed() !void {
    try t.expectEqual(@as(usize, 0), mtl.live_buffers);
    try t.expectEqual(@as(usize, 0), mtl.live_libraries);
    try t.expectEqual(@as(usize, 0), mtl.live_pipelines);
}

test "exact keys: selected layout owns four pipelines and routes single and segmented dispatch" {
    mtl.reset();
    var slot = try kv.Slot.initExactKeys(t.allocator, .{}, &config(), 8);
    defer slot.deinit();
    const p = slot.exactKeys().?;
    try t.expectEqual(@as(usize, 4), mtl.created);
    try t.expectEqual(@as(usize, 2), mtl.libraries);
    try t.expectEqual(@as(u32, 256), slot.regions[0].key_bytes);
    try t.expectEqual(@as(usize, 5 * 256), slot.regions[0].keys.?.length());
    var ordinary = try ix.Pipelines.load(.{});
    defer ordinary.deinit();
    const r: ix.Ref = .{ .buf = slot.regions[0].keys.? };
    const c: ix.Call = .{ .rows = 1, .keys = 1, .ik_stride = 256, .exact = p };
    try ix.encode(&ordinary, .{}, r, r, r, r, r, r, c);
    try t.expectEqual(p.dec_bf16.id, mtl.selected.?.id);
    try ix.encodeDecode(&ordinary, .{}, r, r, r, r, r, r, c);
    try t.expectEqual(p.dec_bf16.id, mtl.selected.?.id);
    try ix.encodeDecodeSegs(&ordinary, .{}, r, r, r, r, r, r, r, 1, c);
    try t.expectEqual(p.dec_segs_bf16.id, mtl.selected.?.id);
    const cr: cp.Ref = .{ .buf = r.buf };
    cp.copyBf16(p, .{}, cr, cr, cr, 1, 128);
    try t.expectEqual(p.copy_bf16.id, mtl.selected.?.id);
    cp.copyBf16Segs(p, .{}, cr, cr, cr, cr, 1, 128);
    try t.expectEqual(p.copy_bf16_segs.id, mtl.selected.?.id);
    try ix.encodeDecode(&ordinary, .{}, r, r, r, r, r, r, .{ .rows = 1, .keys = 1, .exact = p });
    try t.expectEqual(ordinary.dec.id, mtl.selected.?.id);
    try t.expectError(error.MissingExactKeys, ix.encodeDecode(&ordinary, .{}, r, r, r, r, r, r, .{ .rows = 1, .keys = 1, .ik_stride = 256 }));
}

test "exact keys: completed slots and every partial pipeline or library load release resources" {
    mtl.reset();
    var slot = try kv.Slot.initExactKeys(t.allocator, .{}, &config(), 8);
    slot.deinit();
    try freed();
    for (0..4) |n| {
        mtl.reset();
        mtl.fail_pipeline = n;
        try t.expectError(error.PlantedPipelineFailure, kv.Slot.initExactKeys(t.allocator, .{}, &config(), 8));
        try freed();
    }
    for (0..2) |n| {
        mtl.reset();
        mtl.fail_library = n;
        try t.expectError(error.PlantedLibraryFailure, kv.Slot.initExactKeys(t.allocator, .{}, &config(), 8));
        try freed();
    }
}
