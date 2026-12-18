//! Published Engram metadata with sparse payloads and deterministic representative row bytes.
const std = @import("std");
const host = @import("dsv41");
const boot = @import("boot.zig");
const direct = @import("engram_safetensors.zig");
const t = std.testing;
const pk = host.pack;
const er = host.engram_rows;
const eh = host.engram_host;

pub const metadata = @embedFile("fixtures/engram-release-layout.json");
pub const layers = [_]u32{ 1, 14 };
pub const shard_names = [_][]const u8{ "model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors" };
pub const row_counts = [_]u64{ 384006168, 384016682 };
const suffixes = [_][]const u8{ "embed.weight", "embed.scale", "q_weight", "k_weight", "wkv.weight", "wkv.scale" };
const dtypes = [_]pk.DType{ .f8_e4m3, .f8_e8m0, .bf16, .bf16, .f8_e4m3, .f8_e8m0 };

fn rowBytes(layer: u32, row: u64, weights: *[256]u8, scales: *[8]u8) void {
    for (weights, 0..) |*v, j| v.* = @truncate(row * 37 + layer * 19 + j);
    for (scales, 0..) |*v, j| v.* = @truncate(row * 13 + layer + j * 31);
}

fn queryIds(li: usize) [5]i64 {
    return .{ 0, 1, @intCast(row_counts[li] / 2), @intCast(row_counts[li] - 1), 1 };
}

fn plantRow(io: std.Io, file: std.Io.File, data_start: u64, li: usize, row: u64) !void {
    var weights: [256]u8 = undefined;
    var scales: [8]u8 = undefined;
    rowBytes(layers[li], row, &weights, &scales);
    try file.writePositionalAll(io, &weights, data_start + row * 256);
    try file.writePositionalAll(io, &scales, data_start + row_counts[li] * 256 + row * 8);
}

pub fn writeCheckpoint(dir: std.Io.Dir) !void {
    const a = t.allocator;
    const io = t.io;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, metadata, .{});
    defer parsed.deinit();
    const layout = parsed.value.object.get("layout").?.object;
    const index = try std.json.Stringify.valueAlloc(a, .{ .weight_map = layout.get("engram_weight_map").? }, .{});
    defer a.free(index);
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index });
    for (shard_names, 0..) |name, li| {
        const tensors = layout.get("shard_headers").?.object.get(name).?.object;
        var header: std.Io.Writer.Allocating = .init(a);
        defer header.deinit();
        try header.writer.writeByte('{');
        var it = tensors.iterator();
        var end: u64 = 0;
        var count: usize = 0;
        while (it.next()) |entry| {
            const tensor = entry.value_ptr.object;
            const offsets = tensor.get("offsets").?.array.items;
            end = @max(end, @as(u64, @intCast(offsets[1].integer)));
            if (count > 0) try header.writer.writeByte(',');
            const json = try std.json.Stringify.valueAlloc(a, .{
                .dtype = tensor.get("dtype").?,
                .shape = tensor.get("shape").?,
                .data_offsets = tensor.get("offsets").?,
            }, .{});
            defer a.free(json);
            try header.writer.print("\"{s}\":{s}", .{ entry.key_ptr.*, json });
            count += 1;
        }
        try header.writer.writeByte('}');
        const file = try dir.createFile(io, name, .{ .read = true });
        defer file.close(io);
        var length: [8]u8 = undefined;
        std.mem.writeInt(u64, &length, header.written().len, .little);
        try file.writePositionalAll(io, &length, 0);
        try file.writePositionalAll(io, header.written(), 8);
        const data_start = 8 + header.written().len;
        try file.setLength(io, data_start + end);
        for (queryIds(li)) |row| try plantRow(io, file, data_start, li, @intCast(row));
    }
}

fn checkLayout(pack: *const pk.Pack) !void {
    try t.expectEqual(@as(u32, 0), pack.missing);
    try t.expectEqual(@as(usize, 12), pack.owner.count());
    for (layers, 0..) |layer, li| {
        for (suffixes, dtypes, 0..) |suffix, dtype, i| {
            var name: [96]u8 = undefined;
            const key = try std.fmt.bufPrint(&name, "layers.{d}.engram.{s}", .{ layer, suffix });
            const info = try pack.need(key);
            try t.expectEqual(dtype, info.dtype);
            try t.expectEqualStrings(shard_names[li], pack.owner.get(key).?);
            try t.expectEqualStrings(shard_names[li], pack.files.items[info.file]);
            const shape: []const usize = switch (i) {
                0 => &.{ @intCast(row_counts[li]), 256 },
                1 => &.{ @intCast(row_counts[li]), 8 },
                2, 3 => &.{ 4, 5120 },
                4 => &.{ 25600, 6144 },
                5 => &.{ 800, 192 },
                else => unreachable,
            };
            try t.expectEqualSlices(usize, shape, info.dims());
        }
    }
}

pub fn checkQueries(reader: *direct.SafetensorsRows, li: usize, ids: []const i64) !void {
    try reader.issue(li, ids);
    for ([_]usize{ 256, 64 }) |dim| {
        const got = try t.allocator.alloc(u16, ids.len * dim);
        defer t.allocator.free(got);
        try reader.rows(li, ids, dim, got);
        for (ids, 0..) |raw, k| {
            var weights: [256]u8 = undefined;
            var scales: [8]u8 = undefined;
            rowBytes(layers[li], @intCast(raw), &weights, &scales);
            var want: [256]u16 = undefined;
            try (er.Table{ .weights = &weights, .scales = &scales, .rows = 1 }).row(0, &want);
            try t.expectEqualSlices(u16, want[0..dim], got[k * dim ..][0..dim]);
        }
    }
}

pub fn checkRows(reader: *direct.SafetensorsRows) !void {
    for (0..layers.len) |li| try checkQueries(reader, li, &queryIds(li));
}

pub fn plantQueries(dir: std.Io.Dir, li: usize, ids: []const i64) !void {
    const file = try dir.openFile(t.io, shard_names[li], .{ .mode = .read_write });
    defer file.close(t.io);
    var length: [8]u8 = undefined;
    try t.expectEqual(@as(usize, 8), try file.readPositionalAll(t.io, &length, 0));
    const start = 8 + std.mem.readInt(u64, &length, .little);
    for (ids) |row| try plantRow(t.io, file, start, li, @intCast(row));
}

pub fn checkProfile(release: []const u8) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, metadata, .{});
    defer parsed.deinit();
    for (parsed.value.object.get("releases").?.array.items) |item| {
        if (std.mem.eql(u8, item.string, release)) break;
    } else return error.UnknownPublishedRelease;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try writeCheckpoint(tmp.dir);
    try t.expectError(error.FileNotFound, tmp.dir.access(t.io, "engram-manifest.json", .{}));
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    var pack = try pk.Pack.open(t.allocator, t.io, path);
    defer pack.deinit();
    try checkLayout(&pack);
    try t.expect(direct.hasIndexedEngram(&pack, &layers));
    for ([_]u32{ 0, 2 }) |workers| {
        const reader = try direct.SafetensorsRows.open(t.allocator, &pack, &layers, .{ .cache_slots = 64, .workers = workers });
        defer reader.close();
        try checkRows(reader);
    }
    try checkPackedRefusal(tmp.dir, path, &pack);
}

pub fn checkPackedRefusal(dir: std.Io.Dir, path: []const u8, pack: *const pk.Pack) !void {
    const a = t.allocator;
    const io = t.io;
    const ep = host.engram_pack;
    const em = host.engram_manifest;
    const plan = try ep.tableOf(pack, 1);
    const span: ep.Span = .{ .lo = 0, .hi = 2, .total = row_counts[0] };
    _ = try ep.pack(a, io, pack, dir, 1, span, 2, null);
    const manifest = try em.Manifest.build(a, io, path, pack, &.{plan}, &.{span}, 19);
    defer manifest.deinit();
    try manifest.write(a, io, path);
    const selected = try boot.selectEngramSource(a, io, path, pack, &layers, null, ".");
    defer selected.deinit(a);
    try t.expect(selected == .packed_rows);
    const checked = try em.check(a, io, path, selected.packed_rows, true);
    try t.expect(checked.samples > 0);
    try dir.deleteFile(io, manifest.tables[0].file);
    const broken = try boot.selectEngramSource(a, io, path, pack, &layers, null, ".");
    defer broken.deinit(a);
    try t.expect(broken == .packed_rows);
    try t.expectError(error.EngramShardCorrupt, em.check(a, io, path, broken.packed_rows, false));
    const raw = try direct.SafetensorsRows.open(a, pack, &layers, .{ .cache_slots = 64, .workers = 0 });
    defer raw.close();
    try checkRows(raw);
}
