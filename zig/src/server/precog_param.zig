//! Request-local PreCogKV splice and native capture JSON field parser for chat completions.
const std = @import("std");
const json = @import("json");
const api = @import("engine_api");

/// Populate `request.external_splice` from optional JSON request fields; ignores empty or malformed paths.
pub fn apply(f: json.Value, request: *api.Request) void {
    if (f.get("precog_splice_path")) |v| if (v == .string and v.string.len > 0) {
        request.external_splice.splice_path = v.string;
    };
    if (f.get("precog_capture_path")) |v| if (v == .string and v.string.len > 0) {
        request.external_splice.capture_path = v.string;
        if (f.get("precog_capture_begin")) |b| if (b.int64()) |n_b| if (n_b >= 0) {
            request.external_splice.capture_begin = @intCast(n_b);
        };
        if (f.get("precog_capture_cnt")) |c| if (c.int64()) |n_c| if (n_c > 0) {
            request.external_splice.capture_cnt = @intCast(n_c);
        };
        if (f.get("precog_capture_flags")) |fl| if (fl.int64()) |n_fl| if (n_fl >= 0) {
            request.external_splice.capture_flags = @intCast(n_fl);
        };
    };
}

test "precog_param parses splice and capture fields cleanly and defaults to disabled" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = try json.newObject(a);
    var req: api.Request = .{ .prompt = &.{ 1, 2, 3 }, .max_tokens = 8 };
    apply(.{ .object = body }, &req);
    try std.testing.expectEqualStrings("", req.external_splice.splice_path);
    try std.testing.expectEqualStrings("", req.external_splice.capture_path);
    try body.put(a, "precog_splice_path", .{ .string = "/tmp/sample.pckv" });
    try body.put(a, "precog_capture_path", .{ .string = "/tmp/cap.pckv" });
    try body.put(a, "precog_capture_begin", .{ .int = "64" });
    try body.put(a, "precog_capture_cnt", .{ .int = "512" });
    try body.put(a, "precog_capture_flags", .{ .int = "7" });
    apply(.{ .object = body }, &req);
    try std.testing.expectEqualStrings("/tmp/sample.pckv", req.external_splice.splice_path);
    try std.testing.expectEqualStrings("/tmp/cap.pckv", req.external_splice.capture_path);
    try std.testing.expectEqual(@as(u32, 64), req.external_splice.capture_begin);
    try std.testing.expectEqual(@as(u32, 512), req.external_splice.capture_cnt);
    try std.testing.expectEqual(@as(u32, 7), req.external_splice.capture_flags);
}
