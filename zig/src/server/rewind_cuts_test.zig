//! The rewind cut a prompt cache is sent: rendered for every engine that keeps one (issue #11277's second render).
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const prompt_mod = @import("prompt.zig");
const api = @import("engine_api");
const fakes = @import("compact_test.zig");

const gpa = std.testing.allocator;
const Eng = fakes.Eng;
const Text = fakes.Text;

test "a prompt cache that keeps no rewind cut pays no second render" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = (try json.parseText(a, "[{\"role\":\"user\",\"content\":\"first\"},{\"role\":\"assistant\",\"content\":\"reply\"},{\"role\":\"user\",\"content\":\"Alpha\"}]")).ok;
    const boundary = "user:first\nassistant:reply\nuser:".len;
    // the same cache, twice: the cut is rendered only when the store keeps one
    for ([_]bool{ true, false }) |cache| for ([_]api.RewindCuts{ .enabled, .disabled }) |cuts| {
        var eng: Eng = .{ .window = 256, .cache = cache, .rewind_cuts = cuts };
        var text: Text = .{};
        const srv = try fakes.start(&eng, &text, null, null, null);
        defer srv.deinit();
        var cx: errors.Cx = .{ .a = a };
        const got = try prompt_mod.prepare(srv, &cx, .{ .messages = messages, .fields = .null }, false, null);
        try std.testing.expectEqual(if (cache and cuts == .enabled) boundary else 0, got.rewind_len);
    };
}

test "an engine that says nothing about rewind cuts keeps them, as every family before this flag did" {
    // the default: a family that migrates nothing loses no edit/regenerate mark
    try std.testing.expect(@as(api.Info, .{}).rewind_cuts == .enabled);
    // the fake migrates nothing either: its store's cut is rendered
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = (try json.parseText(a, "[{\"role\":\"user\",\"content\":\"first\"},{\"role\":\"assistant\",\"content\":\"reply\"},{\"role\":\"user\",\"content\":\"Alpha\"}]")).ok;
    var eng: Eng = .{ .window = 256, .cache = true }; // no `rewind_cuts` here: the default is all it needs
    var text: Text = .{};
    const srv = try fakes.start(&eng, &text, null, null, null);
    defer srv.deinit();
    var cx: errors.Cx = .{ .a = a };
    const got = try prompt_mod.prepare(srv, &cx, .{ .messages = messages, .fields = .null }, false, null);
    try std.testing.expectEqual("user:first\nassistant:reply\nuser:".len, got.rewind_len);
}

test "rewind policy stays internal: /v1/models never lists rewind_cuts" {
    inline for (@typeInfo(api.Info.Capability).@"enum".field_names) |name|
        try std.testing.expect(!std.mem.eql(u8, name, "rewind_cuts"));
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var eng: Eng = .{ .window = 256, .cache = true, .rewind_cuts = .disabled };
    var text: Text = .{};
    const srv = try fakes.start(&eng, &text, null, null, null);
    defer srv.deinit();
    const models = try @import("models_input_types_test.zig").listed(a, srv);
    try std.testing.expect(models.len > 0);
    for (models) |model| {
        try std.testing.expect(model.object.get("capabilities").?.object.get("rewind_cuts") == null);
        try std.testing.expect(std.mem.indexOf(u8, try json.stringify(a, model, .{}), "rewind_cuts") == null);
    }
}
