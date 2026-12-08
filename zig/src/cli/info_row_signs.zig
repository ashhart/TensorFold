//! The TFQ3 row-sign lines `info` prints.
const std = @import("std");
const signs = @import("tfq3_format").row_signs;

/// Prints the PWV3 row-sign declaration of a folder with TFQ3 tables, then any nonmoe.tffpw record GLM refuses for it.
pub fn report(io: std.Io, out: *std.Io.Writer, dir: []const u8) std.Io.Writer.Error!void {
    var path: [4096]u8 = undefined;
    const tables = std.fmt.bufPrint(&path, "{s}/pw_v3_tables.bin", .{dir}) catch return;
    std.Io.Dir.cwd().access(io, tables, .{}) catch return;
    const encoding = signs.readDirectory(io, dir) catch |e| return out.print("row signs: unreadable ({t})\n", .{e});
    switch (encoding) {
        .absolute => try out.writeAll("row signs: absolute (PWV3 TRS1 declared)\n"),
        .unmarked => try out.print("row signs: unmarked (no PWV3 TRS1 declaration; GLM refuses nonmoe.tffpw records over {d} rows)\n", .{signs.limit}),
    }
    const record = (signs.firstUndeclared(io, dir) catch |e| return out.print("nonmoe.tffpw: unreadable ({t})\n", .{e})) orelse return;
    try out.writeAll("serve refuses: ");
    try signs.describe(out, record.name(), record.rows, record.cols);
    try out.writeByte('\n');
}

fn infoOf(a: std.mem.Allocator, dir: []const u8) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    try std.testing.expectEqual(@as(u8, 0), try @import("info.zig").run(a, std.testing.io, &out.writer, null, null, dir));
    return out.written();
}

fn has(text: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, text, needle) != null;
}

test "TFQ3 row signs: info prints the declaration and the nonmoe record GLM serve refuses" {
    const t = std.testing;
    if (@import("hub.zig").family("glm5_next") == null) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm5_next\"}" });
    try t.expect(!has(try infoOf(a, dir), "row signs"));

    var tables: [40]u8 = @splat(0);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    var got = try infoOf(a, dir);
    try t.expect(has(got, "row signs: unmarked (no PWV3 TRS1 declaration; GLM refuses nonmoe.tffpw records over 16384 rows)\n"));
    try t.expect(!has(got, "serve refuses"));

    var nonmoe: [192]u8 = @splat(0);
    const f = @import("tfq3_format");
    const head: f.NonMoeHeader = .{ .magic = f.magic_nonmoe, .version = f.format_version, .num_tensors = 1, .pad0 = 0, .off_meta = 64, .off_scales = 0, .off_weights = 0, .total_scale_halfs = 0, .total_weight_words = 0, .pad1 = 0 };
    @memcpy(nonmoe[0..64], std.mem.asBytes(&head));
    @memcpy(nonmoe[64..][0..7], "lm_head");
    std.mem.writeInt(u32, nonmoe[64 + 80 ..][0..4], 154880, .little);
    std.mem.writeInt(u32, nonmoe[64 + 84 ..][0..4], 4096, .little);
    std.mem.writeInt(u32, nonmoe[64 + 88 ..][0..4], 4, .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "nonmoe.tffpw", .data = &nonmoe });
    try t.expect(has(try infoOf(a, dir), "serve refuses: GLM TFQ3 nonmoe tensor lm_head (154880x4096) exceeds 16384 rows"));
    try t.expectError(error.AmbiguousTfq3RowSigns, signs.glmNonMoeDirectory(t.io, dir));

    std.mem.writeInt(u32, tables[32..36], signs.magic, .little);
    std.mem.writeInt(u32, tables[36..40], @backingInt(signs.Encoding.absolute), .little);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    got = try infoOf(a, dir);
    try t.expect(has(got, "row signs: absolute (PWV3 TRS1 declared)\n"));
    try t.expect(!has(got, "serve refuses"));
    try signs.glmNonMoeDirectory(t.io, dir);

    tables[36] = 2;
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = &tables });
    try t.expect(has(try infoOf(a, dir), "row signs: unreadable (InvalidTfq3RowSigns)\n"));
}
