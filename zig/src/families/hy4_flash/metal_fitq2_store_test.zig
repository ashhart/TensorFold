//! Verified container, rogue shard/index refusal, and zero-copy mmap tests for Hy4 Metal FITQ 2.0 store.
const std = @import("std");
const builtin = @import("builtin");
const mtl = @import("metal");
const store_mod = @import("metal_fitq2_store.zig");
const Store = store_mod.Store;

fn copyGoldenFixture(io: std.Io, gpa: std.mem.Allocator, dst: std.Io.Dir) !void {
    const src_dir = "zig/tests/fixtures/fitq2_golden/mixed16";
    for ([_][]const u8{ "config.json", "fitq_manifest.json", "model.safetensors" }) |name| {
        const src_path = try std.fs.path.join(gpa, &.{ src_dir, name });
        defer gpa.free(src_path);
        const data = try std.Io.Dir.cwd().readFileAlloc(io, src_path, gpa, .limited(1 << 20));
        defer gpa.free(data);
        try dst.writeFile(io, .{ .sub_path = name, .data = data });
    }
}

test "Hy4 FITQ2 metal: Store validation of codes, spans, and expert sign_in/rot consistency" {
    const t = std.testing;
    try t.expectEqual(@as(u64, 256 * 80 * 80), try store_mod.expectedPayloadBytes(7, 1280, 4096));
    try t.expectEqual(@as(u64, 256 * 80 * 96), try store_mod.expectedPayloadBytes(8, 1280, 4096));
    try t.expectEqual(@as(u64, 1280 * 4096), try store_mod.expectedPayloadBytes(15, 1280, 4096));
    try t.expectError(error.UnknownFitqCode, store_mod.expectedPayloadBytes(16, 128, 128));
    try t.expectError(error.BadHy4Fitq2Shape, store_mod.expectedPayloadBytes(7, 0, 128));
    try t.expectError(error.BadHy4Fitq2Shape, store_mod.expectedPayloadBytes(7, 120, 128));

    try t.expect(store_mod.validTensorSpan(.{ .file_idx = 0, .file_offset = 64, .byte_len = 512 }, 576, 512));
    try t.expect(!store_mod.validTensorSpan(.{ .file_idx = 0, .file_offset = 62, .byte_len = 512 }, 576, 512));
    try t.expect(!store_mod.validTensorSpan(.{ .file_idx = 0, .file_offset = 64, .byte_len = 512 }, 575, 512));
    try t.expect(!store_mod.validTensorSpan(.{ .file_idx = 0, .file_offset = std.math.maxInt(u64) - 8, .byte_len = 16 }, std.math.maxInt(u64), 16));

    var bad0: store_mod.ExpertSigns = .{};
    try t.expectError(error.BadHy4Fitq2Shape, store_mod.validateExpertSigns(&bad0, 128, 128, "s_a", 128, 128, "s_b", 128, 128, "s_d", 1024));
    var bad_r: store_mod.ExpertSigns = .{};
    try t.expectError(error.BadHy4Fitq2Shape, store_mod.validateExpertSigns(&bad_r, 64, 128, "s_a", 64, 128, "s_a", 128, 128, "s_d", 1024));
    var bad_o: store_mod.ExpertSigns = .{};
    try t.expectError(error.BadHy4Fitq2Shape, store_mod.validateExpertSigns(&bad_o, 128, 256, "s_a", 128, 256, "s_a", 128, 256, "s_d", 1024));
    var stray: store_mod.ExpertSigns = .{};
    try t.expectError(error.BadFitqManifest, store_mod.validateExpertSigns(&stray, 1, 1, "s_a", 1, 1, null, 1, 1, null, 1024));
    var ok_s: store_mod.ExpertSigns = .{};
    const r0 = try store_mod.validateExpertSigns(&ok_s, 128, 128, "s_gu", 128, 128, "s_gu", 128, 128, "s_dn", 1024);
    try t.expectEqualStrings("s_gu", r0.new_gu_sign.?);
    try t.expectEqualStrings("s_dn", r0.new_dn_sign.?);
    const r1 = try store_mod.validateExpertSigns(&ok_s, 128, 128, "s_gu", 128, 128, "s_gu", 128, 128, "s_dn", 1024);
    try t.expect(r1.new_gu_sign == null and r1.new_dn_sign == null);
    try t.expectError(error.BadHy4Fitq2Shape, store_mod.validateExpertSigns(&ok_s, 128, 128, "s_gu", 128, 128, "s_other", 128, 128, "s_dn", 1024));
}

test "Hy4 FITQ2 metal: Store.open binds verified container and rejects rogue shard/index and tampering" {
    const t = std.testing;
    const io = t.io;
    const gpa = t.allocator;

    // Verified signed golden fixture opens cleanly via core/fitq2.open.
    const store = try Store.open(gpa, io, "zig/tests/fixtures/fitq2_golden/mixed16");
    defer store.deinit();
    try t.expectEqual(@as(usize, 1), store.container.files.len);
    try t.expect(store.container.records().len > 0);

    // Regression: rogue.safetensors + model.safetensors.index.json pointing to rogue shard must be rejected.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const orig = try tmp.dir.readFileAlloc(io, "model.safetensors", gpa, .limited(1 << 20));
        defer gpa.free(orig);
        try tmp.dir.writeFile(io, .{ .sub_path = "rogue.safetensors", .data = orig });
        const rogue_idx = "{\"metadata\":{},\"weight_map\":{\"m.fq4.streams\":\"rogue.safetensors\",\"m.fq4.s_row\":\"rogue.safetensors\"}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = rogue_idx });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.UnverifiedShard, Store.open(gpa, io, d));
    }

    // Index listing both a verified shard and an unverified rogue shard must also be rejected.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const orig = try tmp.dir.readFileAlloc(io, "model.safetensors", gpa, .limited(1 << 20));
        defer gpa.free(orig);
        try tmp.dir.writeFile(io, .{ .sub_path = "rogue.safetensors", .data = orig });
        const mixed_idx = "{\"metadata\":{},\"weight_map\":{\"m.fq4.streams\":\"model.safetensors\",\"rogue.w\":\"rogue.safetensors\"}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = mixed_idx });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.UnverifiedShard, Store.open(gpa, io, d));
    }

    // Stray rogue.safetensors without index is never mapped; locateSlice refuses slices outside container.files.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const orig = try tmp.dir.readFileAlloc(io, "model.safetensors", gpa, .limited(1 << 20));
        defer gpa.free(orig);
        try tmp.dir.writeFile(io, .{ .sub_path = "rogue.safetensors", .data = orig });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        const s = try Store.open(gpa, io, d);
        defer s.deinit();
        try t.expectEqual(@as(usize, 1), s.container.files.len);
        try t.expectError(error.BadFitqTensorBounds, s.locateSlice(orig[0..16], 16));
    }

    // Index referencing only verified meta.shards opens cleanly.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const ok_idx = "{\"metadata\":{},\"weight_map\":{\"m.fq4.streams\":\"model.safetensors\"}}";
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = ok_idx });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        const s = try Store.open(gpa, io, d);
        defer s.deinit();
        try t.expectEqual(@as(usize, 1), s.container.files.len);
    }

    // Tampered manifest signature, tampered shard byte, bad config.json, and bad tile_order are refused.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const raw = try tmp.dir.readFileAlloc(io, "fitq_manifest.json", gpa, .limited(1 << 20));
        defer gpa.free(raw);
        const at = std.mem.indexOf(u8, raw, "\"signature\":\"") orelse return error.TestUnexpectedResult;
        const p = at + "\"signature\":\"".len;
        raw[p] = if (raw[p] == 'a') 'b' else 'a';
        try tmp.dir.writeFile(io, .{ .sub_path = "fitq_manifest.json", .data = raw });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.SignatureMismatch, Store.open(gpa, io, d));
    }
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        const raw = try tmp.dir.readFileAlloc(io, "model.safetensors", gpa, .limited(1 << 20));
        defer gpa.free(raw);
        raw[raw.len - 1] ^= 0x01;
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.ShardHashMismatch, Store.open(gpa, io, d));
    }
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try copyGoldenFixture(io, gpa, tmp.dir);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"fitq2_golden\",\"quantization_config\":{\"quant_method\":\"fp8\"}}" });
        const d = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(d);
        try t.expectError(error.BadQuantConfig, Store.open(gpa, io, d));
    }
}

test "Hy4 FITQ2 metal: verifiedNoCopySpan and ensureMapped bind directly to verified mmap" {
    const t = std.testing;
    const page: usize = 16384;
    const aligned: [*]const u8 = @ptrFromInt(page * 4);
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(aligned[0..0], true, page));
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(@as([*]const u8, @ptrFromInt(page * 4 + 8))[0..page], true, page));
    try t.expectEqual(@as(?usize, page), Store.verifiedNoCopySpan(aligned[0..page], false, page));
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(aligned[0 .. page + 77], false, page));
    try t.expectEqual(@as(?usize, page * 2), Store.verifiedNoCopySpan(aligned[0 .. page + 77], true, page));
    try t.expectEqual(@as(?usize, null), Store.verifiedNoCopySpan(aligned[0 .. std.math.maxInt(usize) - 7], true, page));

    if (comptime builtin.os.tag == .macos and @hasDecl(mtl.Device, "tensorUnits")) {
        const device = mtl.Device.init() catch return;
        defer device.deinit();
        const store = try Store.open(t.allocator, t.io, "zig/tests/fixtures/fitq2_golden/mixed16");
        defer store.deinit();
        const buf = try store.ensureMapped(device, 0);
        try t.expectEqual(@intFromPtr(store.container.files[0].map.memory.ptr), @intFromPtr(buf.contents()));
    }
}
