//! Host tests for server_request_shape.zig: the request bodies mlx_tf's HTTP handlers
//! used to dereference unchecked — non-object payloads, mis-shaped messages/prompt/
//! streams fields, and u32-wider sampling numbers — now refuse 400-shaped refusals or
//! clamp, mirroring what vulkan_tf's request layer already serves.
const std = @import("std");
const shape = @import("server_request_shape.zig");

fn checkCompletion(json: []const u8, is_chat: bool) !?shape.Refusal {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return "JSON body must be an object";
    return shape.checkCompletion(parsed.value.object, is_chat);
}

fn checkStream(json: []const u8) !?shape.Refusal {
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return "JSON body must be an object";
    return shape.checkStreamParallel(parsed.value.object);
}

fn expectRefusal(want: []const u8, got: ?shape.Refusal) !void {
    try std.testing.expect(got != null);
    try std.testing.expectEqualStrings(want, got.?);
}

test "chat: mis-shaped messages refuse instead of dereferencing" {
    try expectRefusal("messages must be an array", try checkCompletion("{\"messages\":\"x\"}", true));
    try expectRefusal("messages must be an array", try checkCompletion("{\"messages\":5}", true));
    try expectRefusal("each message must be an object", try checkCompletion("{\"messages\":[\"x\"]}", true));
    try expectRefusal("each message must be an object", try checkCompletion("{\"messages\":[5]}", true));
    try expectRefusal("message missing role", try checkCompletion("{\"messages\":[{}]}", true));
    try expectRefusal("message role must be a string", try checkCompletion("{\"messages\":[{\"role\":5}]}", true));
    try expectRefusal("message role must be a string", try checkCompletion("{\"messages\":[{\"role\":null}]}", true));
    // an absent messages field keeps the handler's own missing-messages 400
    try std.testing.expect((try checkCompletion("{}", true)) == null);
    // tolerated shapes stay tolerated: missing content, array content with non-text parts
    try std.testing.expect((try checkCompletion("{\"messages\":[{\"role\":\"user\"}]}", true)) == null);
    try std.testing.expect((try checkCompletion("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", true)) == null);
    try std.testing.expect((try checkCompletion("{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"},5]}]}", true)) == null);
}

test "completion: a non-string prompt refuses; a missing one keeps the handler's 400" {
    try expectRefusal("prompt must be a string", try checkCompletion("{\"prompt\":5}", false));
    try expectRefusal("prompt must be a string", try checkCompletion("{\"prompt\":[\"a\"]}", false));
    try expectRefusal("prompt must be a string", try checkCompletion("{\"prompt\":null}", false));
    try std.testing.expect((try checkCompletion("{\"prompt\":\"The capital\"}", false)) == null);
    try std.testing.expect((try checkCompletion("{}", false)) == null);
}

test "stream-parallel: mis-shaped streams refuse instead of dereferencing" {
    try expectRefusal("streams must be an array", try checkStream("{\"streams\":\"x\"}"));
    try expectRefusal("streams must be an array", try checkStream("{\"streams\":5}"));
    try expectRefusal("each stream must be an object", try checkStream("{\"streams\":[5]}"));
    try expectRefusal("stream id must be a string", try checkStream("{\"streams\":[{\"id\":5,\"delta_prompt\":\"x\"}]}"));
    try expectRefusal("delta_prompt must be a string", try checkStream("{\"streams\":[{\"delta_prompt\":5}]}"));
    try expectRefusal("delta_messages must be an array", try checkStream("{\"streams\":[{\"delta_messages\":\"x\"}]}"));
    try expectRefusal("each delta message must be an object", try checkStream("{\"streams\":[{\"delta_messages\":[5]}]}"));
    try expectRefusal("delta message missing role", try checkStream("{\"streams\":[{\"delta_messages\":[{}]}]}"));
    try expectRefusal("delta message role must be a string", try checkStream("{\"streams\":[{\"delta_messages\":[{\"role\":5}]}]}"));
    // absent streams keeps the handler's own missing-streams 400
    try std.testing.expect((try checkStream("{}")) == null);
    try std.testing.expect((try checkStream("{\"streams\":[{\"delta_prompt\":\"hi\"}]}")) == null);
    try std.testing.expect((try checkStream("{\"streams\":[{\"id\":\"s1\",\"delta_messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}]}")) == null);
}

test "stream-parallel: mis-shaped shared fields refuse" {
    try expectRefusal("shared_messages must be an array", try checkStream("{\"shared_messages\":\"x\",\"streams\":[{\"delta_prompt\":\"x\"}]}"));
    try expectRefusal("each shared message must be an object", try checkStream("{\"shared_messages\":[5]}"));
    try expectRefusal("shared message missing role", try checkStream("{\"shared_messages\":[{}]}"));
    try expectRefusal("shared message role must be a string", try checkStream("{\"shared_messages\":[{\"role\":5}]}"));
    try expectRefusal("shared_prompt must be a string", try checkStream("{\"shared_prompt\":5}"));
    try std.testing.expect((try checkStream("{\"shared_prompt\":\"intro\",\"shared_messages\":[{\"role\":\"system\",\"content\":\"s\"}]}")) == null);
}

test "numbers wider than u32 clamp; wrong types, negatives and absence fall back" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"top_k\":5000000000,\"seed\":42,\"sketchy\":\"x\",\"neg\":-5}", .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqual(std.math.maxInt(u32), shape.getJsonU32(o, "top_k", 0));
    try std.testing.expectEqual(@as(u32, 42), shape.getJsonU32(o, "seed", 0));
    try std.testing.expectEqual(@as(u32, 7), shape.getJsonU32(o, "sketchy", 7));
    try std.testing.expectEqual(@as(u32, 3), shape.getJsonU32(o, "neg", 3));
    try std.testing.expectEqual(@as(u32, 9), shape.getJsonU32(o, "absent", 9));
}

test {
    _ = @import("server_http_frame.zig");
}

test {
    _ = @import("server_wave_sse_test.zig");
}

test {
    _ = @import("server_http_read_test.zig");
}

test "security: chat image parts must be data: URIs; paths, file URIs and UNC names refuse before any open" {
    const refused = [_][]const u8{
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"/etc/hosts\"}}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":\"file:///etc/hosts\"}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"image\":\"a.png\"}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"image\":\"\\\\\\\\host\\\\share\\\\x.png\"}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"x\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"file:////host/share/x.png\"}}]}]}",
    };
    for (refused) |body| try expectRefusal("image_url must be a data: URI", try checkCompletion(body, true));
    const admitted = [_][]const u8{
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,SGVsbG8=\"}}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"image\":\"data:image/png;base64,SGVsbG8=\"}]}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"/etc/hosts\"},{\"image_url\":\"/etc/hosts\"},7]}]}",
    };
    for (admitted) |body| try std.testing.expect((try checkCompletion(body, true)) == null);
}
