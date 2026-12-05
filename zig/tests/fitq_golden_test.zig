//! FITQ 1.0 golden files: every entry of `fitq-golden/1` EXPECTED.json plus planted controls.
const std = @import("std");
const golden = @import("fitq_golden.zig");
const options = @import("fitq_options");

const Io = std.Io;
const fixture_dir = "zig/tests/fixtures/fitq_golden";

test "FITQ 1.0 golden: reader decodes every FITQ 1.0 golden file as the converter expects" {
    var out: Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const bad = try golden.check(std.testing.allocator, std.testing.io, &out.writer, options.golden, null);
    if (bad != 0) std.debug.print("{s}", .{out.written()});
    try std.testing.expectEqual(@as(usize, 0), bad);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "check: 3 files, 0 failures\n") != null);
}

fn checkRespelled(gpa: std.mem.Allocator, tmp: anytype, text: []const u8, name: []const u8, from: []const u8, to: []const u8, out: *Io.Writer.Allocating) !usize {
    const io = std.testing.io;
    const needle = try std.fmt.allocPrint(gpa, "\"code\": \"{s}\"", .{from});
    defer gpa.free(needle);
    const with = try std.fmt.allocPrint(gpa, "\"code\": \"{s}\"", .{to});
    defer gpa.free(with);
    const respelled = try std.mem.replaceOwned(u8, gpa, text, needle, with);
    defer gpa.free(respelled);
    try tmp.dir.writeFile(io, .{ .sub_path = "EXPECTED.json", .data = respelled });
    const expected = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/EXPECTED.json", .{tmp.sub_path});
    defer gpa.free(expected);
    const file = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ fixture_dir, name });
    defer gpa.free(file);
    return golden.check(gpa, io, &out.writer, expected, file);
}

test "FITQ 1.0 golden: planted controls refuse unknown or retired code names" {
    const gpa = std.testing.allocator;
    const text = try Io.Dir.cwd().readFileAlloc(std.testing.io, fixture_dir ++ "/EXPECTED.json", gpa, .limited(1 << 30));
    defer gpa.free(text);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    for ([_][]const u8{ "t7", "t3", "sy_av4f4", "cu_x32", "v2_pd0102", "sd_es3m" }) |wrong| {
        var red: Io.Writer.Allocating = .init(gpa);
        defer red.deinit();
        try std.testing.expect(try checkRespelled(gpa, tmp, text, "rows.fitq", "t2", wrong, &red) > 0);
        try std.testing.expect(std.mem.indexOf(u8, red.written(), " code") != null);
    }
}
