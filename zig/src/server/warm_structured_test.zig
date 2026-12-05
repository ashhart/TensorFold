//! A reply whose request carried a grammar warms no next turn on an engine whose strict replies keep their own states.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const late = @import("late_system_test.zig");
const Compile = @import("structure_field_test.zig").Compile;

const plain = "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]}";
const structured = "{\"model\":\"m\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]," ++
    "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"o\",\"schema\":{\"type\":\"object\"}}}}";

/// Whether a chat reply to `body` left its next turn a background pass, the engine keeping strict states as `states`.
fn warmed(body: []const u8, states: @FieldType(api.Info, "structured_states")) !bool {
    var backend: late.Capture = .{ .reply = "{}", .warm_turns = true };
    defer std.testing.allocator.free(backend.prompt);
    defer std.testing.allocator.free(backend.background_prompt);
    var text: late.DropLate = .{};
    const srv = try server.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var compile: Compile = .{};
    var compiler = compile.compiler();
    srv.info.structures = true;
    srv.grammars = &compiler;
    srv.info.structured_states = states;
    const got = try late.exchange(srv, "/v1/chat/completions", body);
    defer std.testing.allocator.free(got.body);
    try std.testing.expectEqual(@as(u16, 200), got.status);
    return backend.background_prompt.len > 0;
}

test "warm turns: a structured reply leaves no background pass where strict replies keep their own states" {
    try std.testing.expect(!try warmed(structured, .own));
    try std.testing.expect(try warmed(plain, .own)); // its plain replies warm as before
    try std.testing.expect(try warmed(structured, .shared)); // and other engines' structured replies too
}
