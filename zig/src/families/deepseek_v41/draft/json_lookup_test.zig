const std = @import("std");
const Allocator = std.mem.Allocator;
const lanes = @import("lanes");
const costs_mod = @import("costs.zig");
const Planner = @import("lookup.zig").Planner;

const TestCodec = struct {
    fn codec(c: *@This()) lanes.proposer.TextCodec {
        return .{ .ctx = c, .decode = dec, .encode = enc };
    }
    fn enc(_: *anyopaque, a: Allocator, text: []const u8) anyerror![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(a);
        var i: usize = 0;
        while (i < text.len) {
            if (i + 1 < text.len and text[i] == '\\' and text[i + 1] == 'n') {
                try out.append(a, 500);
                i += 2;
            } else if (i + 1 < text.len and text[i] == '\\' and text[i + 1] == '"') {
                try out.append(a, 501);
                i += 2;
            } else if (i + 2 < text.len and std.mem.eql(u8, text[i .. i + 3], "\nfn")) {
                try out.append(a, 600);
                i += 3;
            } else {
                try out.append(a, text[i]);
                i += 1;
            }
        }
        return out.toOwnedSlice(a);
    }
    fn dec(_: *anyopaque, a: Allocator, ids: []const u32) anyerror![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (ids) |id| switch (id) {
            500 => try out.appendSlice(a, "\\n"),
            501 => try out.appendSlice(a, "\\\""),
            600 => try out.appendSlice(a, "\nfn"),
            else => try out.append(a, @intCast(id)),
        };
        return out.toOwnedSlice(a);
    }
};

test "lookup plan: wired JsonCopy drafts across JSON-escape splits and beats short raw matches" {
    const gpa = std.testing.allocator;
    var verify = [_]f64{ 42, 47, 52, 57, 62, 67, 72, 77, 82, 87, 92, 97, 102, 107, 112, 117 };
    const c: costs_mod.Costs = .{ .verify = &verify, .draft = 5.6 };
    const pl = Planner.init(.{ .plan = true, .copy_drafter = true, .min_match = 4 }, &c, true);
    var tc: TestCodec = .{};
    const prompt = try TestCodec.enc(&tc, gpa, "const msg = \"hi\";\nfn work_item() { return 1; }\n");
    defer gpa.free(prompt);
    const reply = try TestCodec.enc(&tc, gpa, "{\"code\":\"const msg = \\\"hi\\\";\\nfn work_");
    defer gpa.free(reply);
    const expected = try TestCodec.enc(&tc, gpa, "item() {");
    defer gpa.free(expected);

    var r = try pl.start(gpa, prompt);
    defer r.deinit();
    r.codec = tc.codec();
    try r.index.extend(reply);
    // Raw suffix only sees "work_" (5 tokens, < 8); JsonCopy matches the whole JSON-escaped line (> 8) and wins.
    const ds = try pl.window(&r, 100, true, &.{});
    try std.testing.expect(r.kind == .lookup and r.last_json);
    try std.testing.expect(ds.len > 0);
    try std.testing.expectEqualSlices(u32, expected[0..ds.len], ds);
    try pl.observe(&r, ds.len + 1, ds.len, expected[0..ds.len]);
    try std.testing.expect(!r.last_json);
}

test "a saturated JSON copy follows committed tokens and loses its cursor on divergence" {
    const a = std.testing.allocator;
    var codec: TestCodec = .{};
    // Each eight-token span contains an escape, so even a saturated copy beats its raw match.
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(a);
    for (0..60) |i| try source.print(a, "{d}\n", .{i});
    const prompt = try TestCodec.enc(&codec, a, source.items);
    defer a.free(prompt);
    const escaped = try lanes.json_copy.jsonEscape(a, source.items);
    defer a.free(escaped);
    const reply = try TestCodec.enc(&codec, a, escaped);
    defer a.free(reply);
    var verify = [_]f64{ 42, 47, 52, 57, 62, 67, 72, 77, 82, 87, 92, 97, 102, 107, 112, 117 };
    const costs: costs_mod.Costs = .{ .verify = &verify, .draft = 5.6 };
    const planner = Planner.init(.{ .copy_drafter = true }, &costs, true);
    var req = try planner.start(a, prompt);
    defer req.deinit();
    req.codec = codec.codec();
    try req.index.extend(reply[0..80]);
    const first = try planner.window(&req, 100, true, &.{});
    try std.testing.expect(first.len > 0 and req.last_json);
    try std.testing.expectEqualSlices(u32, reply[80..][0..first.len], first);
    try std.testing.expectEqual(@as(usize, 80), req.cursor.?.end);
    try planner.observe(&req, 4, 3, reply[80..84]);
    _ = try planner.window(&req, 100, true, &.{});
    try std.testing.expectEqual(@as(usize, 84), req.cursor.?.end);
    try req.index.extend(&.{ 'X', 'X', 'X' });
    _ = try planner.window(&req, 100, true, &.{});
    try std.testing.expect(req.cursor == null);
}
