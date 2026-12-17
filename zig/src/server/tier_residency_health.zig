//! Optional live `tier_residency` telemetry attachment for open GET /health responses.

const std = @import("std");
const json = @import("json");

const Allocator = std.mem.Allocator;

/// Callback interface emitting the `tier_residency` JSON object into open /health bodies.
pub const Provider = struct {
    ctx: *anyopaque,
    writeJson: *const fn (*anyopaque, Allocator, *std.Io.Writer) anyerror!void,
};

/// Renders `provider` into a JSON object and attaches it under `tier_residency` on `out`.
pub fn attach(a: Allocator, out: *json.Object, provider: Provider) !void {
    var buf: std.Io.Writer.Allocating = .init(a);
    defer buf.deinit();
    try provider.writeJson(provider.ctx, a, &buf.writer);
    const parsed = try json.parse(a, buf.written());
    switch (parsed) {
        .ok => |val| if (val == .object) try out.put(a, "tier_residency", val),
        .err => return error.BadTierResidencyJson,
    }
}

test "tier residency health: attaches valid JSON object under tier_residency and rejects malformed output" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const Good = struct {
        fn write(_: *anyopaque, _: Allocator, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{\"schema\":1,\"active\":true,\"model\":\"DeepSeek-V4.1-TFQ\"}");
        }
    };
    var dummy: u8 = 0;
    const obj = try json.newObject(a);
    try attach(a, obj, .{ .ctx = &dummy, .writeJson = Good.write });
    const attached = obj.get("tier_residency") orelse return error.MissingField;
    try std.testing.expect(attached == .object);
    try std.testing.expectEqualStrings("DeepSeek-V4.1-TFQ", attached.strField("model") orelse "");

    const Bad = struct {
        fn write(_: *anyopaque, _: Allocator, w: *std.Io.Writer) anyerror!void {
            try w.writeAll("{not-json");
        }
    };
    try std.testing.expectError(error.BadTierResidencyJson, attach(a, obj, .{ .ctx = &dummy, .writeJson = Bad.write }));
}
