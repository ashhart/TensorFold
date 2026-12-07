//! Real-socket auth-scope check for POST /v1/imprint/forget.
const std = @import("std");
const auth = @import("auth.zig");
const KeyFile = @import("auth_scope_test.zig").KeyFile;
const hmod = @import("auth_scope_http_test.zig");
const key_text = hmod.key_text;
const restricted = hmod.restricted;
const full_keys = hmod.full_keys;
const Engine = hmod.Engine;
const Harness = hmod.Harness;
const start = hmod.start;
const expectStatus = hmod.expectStatus;
const payload = hmod.payload;
const t = std.testing;

test "auth scopes HTTP: the conversation forget route needs a full key, a loopback caller's included" {
    var file = try KeyFile.init(key_text);
    defer file.deinit();
    var keys: auth.Store = undefined;
    var engine: Engine = .{};
    var h: Harness = .{};
    try start(&file, &keys, &engine, &h);
    defer keys.deinit();
    defer h.deinit();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const path = "/v1/imprint/forget";
    const body = "{\"messages\": [{\"role\": \"user\", \"content\": \"hi\"}]}";
    for (restricted) |key| {
        const denied = try h.ask(a, "POST", path, key, body);
        try expectStatus(denied, 403);
        try t.expect(std.mem.indexOf(u8, denied, "\"code\": \"insufficient_scope\"") != null);
    }
    try expectStatus(try h.ask(a, "POST", path, "", body), 401);
    try t.expectEqual(@as(u32, 0), engine.flushes.load(.monotonic));
    for (full_keys) |key| {
        const done = try h.ask(a, "POST", path, key, body);
        try expectStatus(done, 200);
        try t.expectEqualStrings("imprint.forget_conversation", (try payload(a, done)).strField("object").?);
    }
    try t.expectEqual(@as(u32, full_keys.len), engine.flushes.load(.monotonic));
}
