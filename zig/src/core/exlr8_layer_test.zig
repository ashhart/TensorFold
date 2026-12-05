//! The real Qwen4 index dimensions drive sparse synthetic files through the production expert loader.
const std = @import("std");
const ex = @import("exlr8_experts.zig");
const codec = @import("exlr8_codec.zig");
const fixture = @import("exlr8_layer_fixture.zig");
const a = std.testing.allocator;
const io = std.testing.io;

test "EXLR8 expert layers: Qwen4 hidden 2048, width 512, 256 experts loads mul1 and pmcgx without GLM metadata" {
    if (comptime @hasField(ex.Layer, "shape")) try qwen() else return error.MissingExlr8DynamicExperts;
}
fn qwen() !void {
    for ([_]codec.Trellis.Book{ .mul1, .pmcgx }) |book| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        try fixture.layer(arena.allocator(), tmp.dir, 2048, 512, 256, try codec.Trellis.init(8, book));
        const root = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());
        var layer = try ex.Layer.open(a, io, root, 0);
        defer layer.close(io);
        try std.testing.expectEqual(@as(usize, 2048), layer.shape.hidden);
        try std.testing.expectEqual(@as(usize, 512), layer.shape.intermediate);
        try std.testing.expectEqual(@as(usize, 256), layer.shape.experts);
        for (0..256) |e| for (0..4) |u| {
            const entry = try layer.entry(e, .gate, u, 4);
            try std.testing.expectEqual(@as(usize, 131072), entry.len);
        };
        const document = try @import("exlr8_manifest.zig").Document.parse(arena.allocator(), "{\"format\":\"exlr8-v2-manifest\",\"name\":\"k4\",\"layers\":{\"0\":{\"gate\":4,\"up\":4,\"down\":4}}}");
        try std.testing.expectEqual(book, (try layer.selected(document, 255, .down, 3)).trellis.book);
        for ([_]ex.Proj{ .gate, .up, .down }) |p| {
            const half = try layer.half(0, p, 0, 4);
            try std.testing.expect(half.verify());
            var packed_weights = @import("exlr8_pack.zig").Pack.init(a);
            defer packed_weights.deinit();
            _ = try packed_weights.half(half);
            try std.testing.expectEqual(@as(usize, 16), half.block.len);
            try std.testing.expectEqual(@as(usize, 128), half.chan.len);
            try std.testing.expectEqual(book, half.book);
            const t = try half.spec();
            var values: [256]f32 = undefined;
            try t.decode(half.trellis[0..t.tileBytes()], &values, 16);
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(&values), &digest, .{});
            const want = if (book == .mul1) "e24c0798dc46e799" else "e407108ab19f224c";
            try std.testing.expectEqualStrings(want, std.fmt.bytesToHex(digest, .lower)[0..16]);
            try std.testing.expect((try layer.half(255, p, 3, 4)).verify());
        }
    }
}
test "EXLR8 expert layers: half widths and unrounded integer codebooks pass through the same unit reader" {
    if (comptime @hasField(ex.Layer, "shape")) try widths() else return error.MissingExlr8ExpertWidths;
}
fn widths() !void {
    for ([_]u8{ 1, 3, 5, 7, 9, 11, 12 }) |h| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const t = try codec.Trellis.init(h, .pmul1x_f16);
        try fixture.layer(arena.allocator(), tmp.dir, 128, 128, 2, t);
        const root = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());
        var layer = try ex.Layer.open(a, io, root, 0);
        defer layer.close(io);
        const unit = try layer.unit(0, .up, 0, .{ .trellis = h });
        try std.testing.expectEqual(h, (try unit.trellis.spec()).halves);
        try std.testing.expectEqual(codec.Trellis.Book.pmul1x_f16, unit.trellis.book);
        try std.testing.expect(unit.trellis.verify());
    }
}

test "EXLR8 expert layers: first use rejects a corrupt unit and an offset into another projection" {
    if (comptime @hasField(ex.Layer, "shape")) try corruption() else return error.MissingExlr8UnitValidation;
}
fn corruption() !void {
    for ([_]bool{ false, true }) |wrong_projection| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        try fixture.layer(arena.allocator(), tmp.dir, 128, 128, 2, try codec.Trellis.init(8, .pmcgx));
        const root = try tmp.dir.realPathFileAlloc(io, ".", arena.allocator());
        var position: usize = undefined;
        var next_projection: usize = undefined;
        {
            var layer = try ex.Layer.open(a, io, root, 0);
            defer layer.close(io);
            const entry = try layer.entry(0, .gate, 0, 4);
            next_projection = (try layer.entry(0, .up, 0, 4)).off;
            const pairs = layer.index.get("k4.index").?;
            position = if (wrong_projection) @intFromPtr(pairs.bytes.ptr) - @intFromPtr(layer.index.map.memory.ptr) else entry.off;
        }
        const path = if (wrong_projection) "experts/exlr8-layer-000.index.safetensors" else "experts/exlr8-layer-000.k4.safetensors";
        const file = try tmp.dir.openFile(io, path, .{ .mode = .read_write });
        defer file.close(io);
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, next_projection, .little);
        try file.writePositionalAll(io, if (wrong_projection) &bytes else &.{0xff}, position);
        var layer = try ex.Layer.open(a, io, root, 0);
        defer layer.close(io);
        if (wrong_projection) {
            try std.testing.expectError(error.BadExlr8Offset, layer.half(0, .gate, 0, 4));
        } else try std.testing.expectError(error.Exlr8ChecksumMismatch, layer.half(0, .gate, 0, 4));
    }
}
test "EXLR8 expert files: mixed ids bind the full reader checksum and native stores ignore trellis padding" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.layerBooks(gpa, tmp.dir, 128, 128, 2, try codec.Trellis.init(8, .mcg), true);
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    var id_offset: usize = undefined;
    {
        var layer = try ex.Layer.open(a, io, root, 0);
        defer layer.close(io);
        try std.testing.expectEqual(codec.Trellis.Book.mcg, (try layer.half(0, .gate, 0, 4)).book);
        try std.testing.expectEqual(codec.Trellis.Book.pmcgx, (try layer.half(1, .down, 0, 4)).book);
        const selection = layer.selections[8][0][0].?;
        id_offset = @intFromPtr(selection.ids.?.ptr) - @intFromPtr(layer.files[8].?.map.memory.ptr);
    }
    const file = try tmp.dir.openFile(io, "experts/exlr8-layer-000.k4.safetensors", .{ .mode = .read_write });
    defer file.close(io);
    try file.writePositionalAll(io, &.{1}, id_offset);
    var corrupt = try ex.Layer.open(a, io, root, 0);
    defer corrupt.close(io);
    try std.testing.expectError(error.Exlr8ChecksumMismatch, corrupt.half(0, .gate, 0, 4));
    for ([_]@import("exlr8_metadata.zig").Store{ .mxfp4, .fp8b32 }) |store| {
        var native_tmp = std.testing.tmpDir(.{});
        defer native_tmp.cleanup();
        try fixture.native(gpa, native_tmp.dir, store);
        const native_root = try native_tmp.dir.realPathFileAlloc(io, ".", gpa);
        var native_layer = try ex.Layer.open(a, io, native_root, 0);
        defer native_layer.close(io);
        try std.testing.expectEqual(@as(usize, 0), native_layer.signs_in.len);
        for ([_]ex.Proj{ .gate, .up, .down }) |proj| try std.testing.expect((try native_layer.unit(1, proj, 0, store)).native.verify());
    }
}
