//! Detect split TFQ routed-expert packs or TFQ3 records for `tensorfold info` without reading shard weights.
const std = @import("std");
const info = @import("info.zig");
const fmt = @import("tfq3_format");

const exlr8_manifest = "manifests/exlr8-manifest-home.json";

fn isSplitShardName(name: []const u8) bool {
    const prefix = "moe_L";
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    const suffix: []const u8 = if (std.mem.endsWith(u8, name, ".tffp6"))
        ".tffp6"
    else if (std.mem.endsWith(u8, name, ".tffp5"))
        ".tffp5"
    else
        return false;
    if (name.len <= prefix.len + suffix.len) return false;
    const layer = name[prefix.len .. name.len - suffix.len];
    return std.mem.indexOfNone(u8, layer, "0123456789") == null;
}

/// True when `path` holds split TFQ moe_L<digits>.tffp5/.tffp6 files and no EXLR8 home manifest.
pub fn hasSplitShards(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    const manifest: ?std.Io.File.Stat = dir.statFile(io, exlr8_manifest, .{}) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return false,
    };
    if (manifest != null) return false;

    var entries = dir.iterate();
    while (entries.next(io) catch return false) |entry| {
        if (!isSplitShardName(entry.name)) continue;
        const stat = dir.statFile(io, entry.name, .{}) catch continue;
        if (stat.kind == .file) return true;
    }
    return false;
}

fn isLayerRecordName(name: []const u8) bool {
    const prefix = "layer_";
    const suffix = ".tffpw";
    if (!std.mem.startsWith(u8, name, prefix) or !std.mem.endsWith(u8, name, suffix)) return false;
    if (name.len <= prefix.len + suffix.len) return false;
    const layer = name[prefix.len .. name.len - suffix.len];
    if (layer.len != 2) return false;
    return std.mem.indexOfNone(u8, layer, "0123456789") == null;
}

fn validTables(io: std.Io, dir: std.Io.Dir) bool {
    const stat = dir.statFile(io, "pw_v3_tables.bin", .{}) catch return false;
    if (stat.kind != .file or stat.size < @as(u64, fmt.tables_bytes)) return false;
    const file = dir.openFile(io, "pw_v3_tables.bin", .{}) catch return false;
    defer file.close(io);
    var head: [8]u8 = undefined;
    if ((file.readPositionalAll(io, &head, 0) catch return false) != head.len) return false;
    return std.mem.readInt(u32, head[0..4], .little) == fmt.magic_tables and
        std.mem.readInt(u32, head[4..8], .little) == fmt.format_version;
}

/// True when `name` resolves through symlinks to a regular file; other targets are refused before opening.
fn resolvedRegular(io: std.Io, dir: std.Io.Dir, name: []const u8) bool {
    const stat = dir.statFile(io, name, .{}) catch return false;
    return stat.kind == .file;
}

fn validRecord(comptime Header: type, io: std.Io, dir: std.Io.Dir, name: []const u8, magic: u32, count_offset: usize) bool {
    const file = dir.openFile(io, name, .{}) catch return false;
    defer file.close(io);
    var head: [@sizeOf(Header)]u8 = undefined;
    if ((file.readPositionalAll(io, &head, 0) catch return false) != head.len) return false;
    return std.mem.readInt(u32, head[0..4], .little) == magic and
        std.mem.readInt(u32, head[4..8], .little) == fmt.format_version and
        std.mem.readInt(u32, head[count_offset..][0..4], .little) != 0;
}

/// True for valid PWV3 tables plus a regular or symlinked TFPN nonmoe or TFPW layer v3 header with a nonzero count.
pub fn hasTfq3(io: std.Io, dir_path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    const manifest: ?std.Io.File.Stat = dir.statFile(io, exlr8_manifest, .{}) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return false,
    };
    if (manifest != null) return false;
    if (!validTables(io, dir)) return false;
    var entries = dir.iterate();
    while (entries.next(io) catch return false) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!resolvedRegular(io, dir, entry.name)) continue;
        if (std.mem.eql(u8, entry.name, "nonmoe.tffpw")) {
            if (validRecord(fmt.NonMoeHeader, io, dir, entry.name, fmt.magic_nonmoe, 8)) return true;
        } else if (isLayerRecordName(entry.name)) {
            if (validRecord(fmt.LayerHeader, io, dir, entry.name, fmt.magic_layer, 12)) return true;
        }
    }
    return false;
}

fn tablesFixture() [fmt.tables_file_bytes]u8 {
    var bytes: [fmt.tables_file_bytes]u8 = @splat(0);
    std.mem.writeInt(u32, bytes[0..4], fmt.magic_tables, .little);
    std.mem.writeInt(u32, bytes[4..8], fmt.format_version, .little);
    return bytes;
}

fn tfpnFixture() [192]u8 {
    var data: [192]u8 = @splat(0);
    std.mem.writeInt(u32, data[0..4], fmt.magic_nonmoe, .little);
    std.mem.writeInt(u32, data[4..8], fmt.format_version, .little);
    std.mem.writeInt(u32, data[8..12], 1, .little);
    std.mem.writeInt(u64, data[16..24], 64, .little);
    @memcpy(data[64..][0..7], "lm_head");
    std.mem.writeInt(u32, data[64 + 80 ..][0..4], 154880, .little);
    std.mem.writeInt(u32, data[64 + 84 ..][0..4], 4096, .little);
    std.mem.writeInt(u32, data[64 + 88 ..][0..4], 4, .little);
    return data;
}

fn tfpwFixture(count: u32) [@sizeOf(fmt.LayerHeader)]u8 {
    var head: [@sizeOf(fmt.LayerHeader)]u8 = @splat(0);
    std.mem.writeInt(u32, head[0..4], fmt.magic_layer, .little);
    std.mem.writeInt(u32, head[4..8], fmt.format_version, .little);
    std.mem.writeInt(u32, head[8..12], 3, .little);
    std.mem.writeInt(u32, head[12..16], count, .little);
    return head;
}

fn writeGlmConfig(tmp: *std.testing.TmpDir, model_type: []const u8) !void {
    var buf: [128]u8 = undefined;
    const text = try std.fmt.bufPrint(&buf, "{{\"model_type\":\"{s}\"}}", .{model_type});
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = text });
}

fn writeTables(tmp: *std.testing.TmpDir) !void {
    const bytes = tablesFixture();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "pw_v3_tables.bin", .data = &bytes });
}

fn writePullSnapshot(a: std.mem.Allocator, tmp: *std.testing.TmpDir, record_name: []const u8, record_bytes: []const u8) ![]const u8 {
    const io = std.testing.io;
    try tmp.dir.createDirPath(io, "blobs");
    try tmp.dir.createDirPath(io, "snapshots/abc");
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/config", .data = "{\"model_type\":\"glm5_next\"}" });
    try tmp.dir.symLink(io, "../../blobs/config", "snapshots/abc/config.json", .{});
    const tables = tablesFixture();
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/tables", .data = &tables });
    try tmp.dir.symLink(io, "../../blobs/tables", "snapshots/abc/pw_v3_tables.bin", .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/record", .data = record_bytes });
    var link_buf: [128]u8 = undefined;
    const link = try std.fmt.bufPrint(&link_buf, "snapshots/abc/{s}", .{record_name});
    try tmp.dir.symLink(io, "../../blobs/record", link, .{});
    return try tmp.dir.realPathFileAlloc(io, "snapshots/abc", a);
}

fn infoOf(a: std.mem.Allocator, dir: []const u8) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try info.run(a, std.testing.io, &out.writer, null, null, dir));
    return out.written();
}

fn has(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) != null) return true;
    std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

fn lacks(text: []const u8, needle: []const u8) bool {
    if (std.mem.indexOf(u8, text, needle) == null) return true;
    std.debug.print("unexpected \"{s}\" in:\n{s}\n", .{ needle, text });
    return false;
}

fn expectFullPrecision(a: std.mem.Allocator, dir: []const u8) !void {
    const out = try infoOf(a, dir);
    try std.testing.expect(has(out, "format: full precision\n"));
    try std.testing.expect(lacks(out, "format: TFQ3"));
}

fn expectFullPrecisionFor(tmp: *std.testing.TmpDir) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    try std.testing.expect(!hasTfq3(std.testing.io, dir));
    try expectFullPrecision(a, dir);
}

test "info prints family and TFQ format for split GLM-5.3 TFQ checkpoints" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"max_position_embeddings\":1048576}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v5_tables.bin", .data = "01234567" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "0123456789abcdef" });

    var out: std.Io.Writer.Allocating = .init(a);
    try t.expectEqual(@as(u8, 0), try info.run(a, t.io, &out.writer, null, null, dir));
    try t.expect(std.mem.indexOf(u8, out.written(), "glm_moe_dsa") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "format: TFQ\n") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "format: full precision") == null);
}

test "info prints family full precision when EXLR8 manifest or malformed TFQ names appear" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\"}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L.tffp5", .data = "" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01a.tffp6", .data = "" });
    try tmp.dir.createDirPath(t.io, "moe_L00.tffp5");
    try t.expect(!hasSplitShards(t.io, dir));

    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp5", .data = "" });
    try t.expect(hasSplitShards(t.io, dir));

    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = exlr8_manifest, .data = "{}" });
    try t.expect(!hasSplitShards(t.io, dir));
}

test "info prints family and TFQ3 format for GLM-5.3 Flash nonmoe records" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try writeGlmConfig(&tmp, "glm5_next");
    try writeTables(&tmp);
    const nonmoe = tfpnFixture();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &nonmoe });

    try t.expect(hasTfq3(t.io, dir));
    const out = try infoOf(a, dir);
    try t.expect(has(out, "family: GLM-5.3-Flash (glm5_next)"));
    try t.expect(has(out, "format: TFQ3\n"));
    try t.expect(has(out, "row signs: unmarked (no PWV3 TRS1 declaration; GLM refuses nonmoe.tffpw records over 16384 rows)\n"));
    try t.expect(has(out, "serve refuses: GLM TFQ3 nonmoe tensor lm_head (154880x4096) exceeds 16384 rows"));
    try t.expect(has(out, "weights: "));
    try t.expect(has(out, "memory floor: "));
    try t.expect(lacks(out, "format: full precision"));
}

test "info prints family and TFQ3 format for GLM-5.3 Flash layer records" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try writeGlmConfig(&tmp, "glm5_next");
    try writeTables(&tmp);
    const tfpw = tfpwFixture(1);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &tfpw });

    try t.expect(hasTfq3(t.io, dir));
    const out = try infoOf(a, dir);
    try t.expect(has(out, "family: GLM-5.3-Flash (glm5_next)"));
    try t.expect(has(out, "format: TFQ3\n"));
    try t.expect(has(out, "row signs: unmarked"));
    try t.expect(lacks(out, "serve refuses"));
    try t.expect(lacks(out, "format: full precision"));
}

test "info prints family full precision for missing, malformed, truncated or empty TFQ3 metadata" {
    const t = std.testing;

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        const tfpw = tfpwFixture(1);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &tfpw });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        try writeTables(&tmp);
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        const tfpw = tfpwFixture(1);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &tfpw });

        var tables = tablesFixture();
        std.mem.writeInt(u32, tables[0..4], 0x32565750, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        std.mem.writeInt(u32, tables[0..4], fmt.magic_tables, .little);
        std.mem.writeInt(u32, tables[4..8], fmt.format_version + 1, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = tables[0..8] });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        try writeTables(&tmp);

        var header = tfpnFixture();
        std.mem.writeInt(u32, header[4..8], fmt.format_version + 1, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &header });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        header = tfpnFixture();
        std.mem.writeInt(u32, header[0..4], fmt.magic_layer, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &header });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        header = tfpnFixture();
        std.mem.writeInt(u32, header[8..12], 0, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &header });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        header = tfpnFixture();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = header[0..16] });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        try writeTables(&tmp);

        var header = tfpwFixture(1);
        std.mem.writeInt(u32, header[4..8], fmt.format_version + 1, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &header });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        header = tfpwFixture(1);
        std.mem.writeInt(u32, header[0..4], fmt.magic_nonmoe, .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &header });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        header = tfpwFixture(0);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &header });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        header = tfpwFixture(1);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = header[0..16] });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);
    }
}

test "info prints family full precision for irregular TFQ3 names, nested records and directories" {
    const t = std.testing;
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        try writeTables(&tmp);
        const nonmoe = tfpnFixture();
        const tfpw = tfpwFixture(1);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw.bak", .data = &nonmoe });
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.TFFPW", .data = &nonmoe });
        for ([_][]const u8{ "layer_3.tffpw", "layer_003.tffpw", "layer_ab.tffpw", "layer_03.tffp5", "moe_L00.tffpw", "mtp_00.tffpw" }) |name| {
            try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = &tfpw });
        }
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);

        try tmp.dir.createDirPath(t.io, "sub");
        const nested = try std.fs.path.join(a, &.{ dir, "sub", "nonmoe.tffpw" });
        try tmp.dir.writeFile(t.io, .{ .sub_path = "sub/nonmoe.tffpw", .data = &nonmoe });
        try t.expect(!hasTfq3(t.io, dir));
        try t.expect(!hasTfq3(t.io, try std.fs.path.join(a, &.{ dir, "sub" })));
        try t.expect(!hasTfq3(t.io, nested));
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        try writeTables(&tmp);
        try tmp.dir.createDirPath(t.io, "nonmoe.tffpw");
        try tmp.dir.createDirPath(t.io, "layer_03.tffpw");
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);
    }
}

test "info prints family full precision when EXLR8 manifest accompanies TFQ3 evidence" {
    const t = std.testing;
    for ([_][]const u8{ "nonmoe.tffpw", "layer_03.tffpw" }) |record_name| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        try writeTables(&tmp);
        if (std.mem.eql(u8, record_name, "nonmoe.tffpw")) {
            const nonmoe = tfpnFixture();
            try tmp.dir.writeFile(t.io, .{ .sub_path = record_name, .data = &nonmoe });
        } else {
            const tfpw = tfpwFixture(1);
            try tmp.dir.writeFile(t.io, .{ .sub_path = record_name, .data = &tfpw });
        }
        try tmp.dir.createDirPath(t.io, "manifests");
        try tmp.dir.writeFile(t.io, .{ .sub_path = exlr8_manifest, .data = "{}" });
        try t.expect(!hasTfq3(t.io, dir));
        try expectFullPrecision(a, dir);
    }
}

test "info prints family TFQ3 only after existing format priorities and only for glm5_next" {
    const t = std.testing;
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm5_next\",\"quantization\":{\"bits\":4,\"group_size\":64}}" });
        try writeTables(&tmp);
        const nonmoe = tfpnFixture();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &nonmoe });
        try t.expect(hasTfq3(t.io, dir));
        const out = try infoOf(a, dir);
        try t.expect(has(out, "format: 4-bit, group 64\n"));
        try t.expect(lacks(out, "format: TFQ3"));
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm5_next\",\"quantization_config\":{\"quant_algo\":\"NVFP4\"}}" });
        try writeTables(&tmp);
        const tfpw = tfpwFixture(1);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "layer_03.tffpw", .data = &tfpw });
        try t.expect(hasTfq3(t.io, dir));
        const out = try infoOf(a, dir);
        try t.expect(has(out, "format: modelopt NVFP4\n"));
        try t.expect(lacks(out, "format: TFQ3"));
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm5_next");
        try writeTables(&tmp);
        const nonmoe = tfpnFixture();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &nonmoe });
        try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "0123456789abcdef" });
        try t.expect(hasSplitShards(t.io, dir));
        try t.expect(hasTfq3(t.io, dir));
        const out = try infoOf(a, dir);
        try t.expect(has(out, "format: TFQ\n"));
        try t.expect(lacks(out, "format: TFQ3"));
    }

    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
        try writeGlmConfig(&tmp, "glm_moe_dsa");
        try writeTables(&tmp);
        const nonmoe = tfpnFixture();
        try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &nonmoe });
        try t.expect(hasTfq3(t.io, dir));
        const out = try infoOf(a, dir);
        try t.expect(has(out, "glm_moe_dsa"));
        try t.expect(has(out, "format: full precision\n"));
        try t.expect(lacks(out, "format: TFQ3"));
    }
}

test "info prints family and TFQ3 format for pull-style symlink TFPN and TFPW records" {
    const t = std.testing;
    for ([_][]const u8{ "nonmoe.tffpw", "layer_03.tffpw" }) |name| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tfpn = tfpnFixture();
        const tfpw = tfpwFixture(1);
        const bytes: []const u8 = if (std.mem.eql(u8, name, "nonmoe.tffpw")) @as([]const u8, &tfpn) else @as([]const u8, &tfpw);
        const dir = try writePullSnapshot(a, &tmp, name, bytes);
        try t.expect(hasTfq3(t.io, dir));
        const out = try infoOf(a, dir);
        try t.expect(has(out, "family: GLM-5.3-Flash (glm5_next)"));
        try t.expect(has(out, "format: TFQ3\n"));
        try t.expect(has(out, "row signs: unmarked"));
        try t.expect(lacks(out, "format: full precision"));
        if (std.mem.eql(u8, name, "nonmoe.tffpw")) {
            try t.expect(has(out, "serve refuses: GLM TFQ3 nonmoe tensor lm_head (154880x4096) exceeds 16384 rows"));
        } else try t.expect(lacks(out, "serve refuses"));
    }
}

test "info prints family full precision for dangling, looping, directory and special symlink targets" {
    const t = std.testing;
    for ([_][]const u8{ "nonmoe.tffpw", "layer_03.tffpw" }) |name| {
        for ([_][]const u8{ "dangling", "loop", "directory", "special" }) |kind| {
            if (@import("builtin").os.tag == .windows and std.mem.eql(u8, kind, "special")) continue;
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            try writeGlmConfig(&tmp, "glm5_next");
            try writeTables(&tmp);
            if (std.mem.eql(u8, kind, "dangling")) {
                try tmp.dir.symLink(t.io, "missing-blob", name, .{});
            } else if (std.mem.eql(u8, kind, "loop")) {
                try tmp.dir.symLink(t.io, "loop_b", "loop_a", .{});
                try tmp.dir.symLink(t.io, "loop_a", "loop_b", .{});
                try tmp.dir.symLink(t.io, "loop_a", name, .{});
            } else if (std.mem.eql(u8, kind, "directory")) {
                try tmp.dir.createDirPath(t.io, "record_dir");
                try tmp.dir.symLink(t.io, "record_dir", name, .{ .is_directory = true });
            } else {
                try tmp.dir.symLink(t.io, "/dev/null", name, .{});
            }
            try expectFullPrecisionFor(&tmp);
        }
    }
}
