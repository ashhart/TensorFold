//! Realtime voice sessions: admission, each client event's frames and actions, the bounds, and allocation failures.
const std = @import("std");
const rt = @import("realtime_voice.zig");
const t = std.testing;
const Allocator = std.mem.Allocator;

const caps: rt.Capabilities = .{ .voices = &.{ "aria", "basil" } };
const vad_caps: rt.Capabilities = .{ .voices = &.{"aria"}, .server_vad = true };

fn times(comptime c: u8, comptime n: usize) *const [n]u8 {
    const text: [n]u8 = @splat(c);
    return &text;
}

fn open(a: Allocator, c: rt.Capabilities, limits: rt.Limits) !rt.Session {
    return rt.Session.init(a, c, limits, 7, "org/voice-1");
}

/// The frame's JSON parsed back, so a test reads fields rather than bytes.
fn parsed(a: Allocator, frame: []const u8) !std.json.Value {
    return std.json.parseFromSliceLeaky(std.json.Value, a, frame, .{});
}

fn field(v: std.json.Value, path: []const []const u8) std.json.Value {
    var cur = v;
    for (path) |k| cur = cur.object.get(k) orelse return .null;
    return cur;
}

fn expectError(a: Allocator, out: rt.Outcome, code: []const u8) !void {
    try t.expect(out.action == .none);
    const v = try parsed(a, out.frame.?);
    try t.expectEqualStrings("error", field(v, &.{"type"}).string);
    try t.expectEqualStrings("invalid_request_error", field(v, &.{ "error", "type" }).string);
    if (!std.mem.eql(u8, code, field(v, &.{ "error", "code" }).string)) {
        std.debug.print("want {s}, got {s}\n", .{ code, out.frame.? });
        return error.TestUnexpectedResult;
    }
}

test "realtime admission: /v1/realtime with one safe model, and a speech engine to answer it" {
    try t.expectEqualStrings("org/voice-1", (rt.admit("/v1/realtime?model=org/voice-1", caps, .{})).ok);
    try t.expectEqualStrings("m:v2.0_x", (rt.admit("/v1/realtime?model=m:v2.0_x", caps, .{})).ok);
    const refused = [_]struct { target: []const u8, status: u16, code: []const u8 }{
        .{ .target = "/v1/realtimex?model=m", .status = 404, .code = "not_found" },
        .{ .target = "/v1/responses?model=m", .status = 404, .code = "not_found" },
        .{ .target = "/v1/realtime", .status = 400, .code = "missing_model" },
        .{ .target = "/v1/realtime?", .status = 400, .code = "unknown_parameter" },
        .{ .target = "/v1/realtime?model=", .status = 400, .code = "invalid_model" },
        .{ .target = "/v1/realtime?model=a%2Fb", .status = 400, .code = "invalid_model" },
        .{ .target = "/v1/realtime?model=../x y", .status = 400, .code = "invalid_model" },
        .{ .target = "/v1/realtime?model=a&model=b", .status = 400, .code = "duplicate_parameter" },
        .{ .target = "/v1/realtime?model=a&intent=x", .status = 400, .code = "unknown_parameter" },
    };
    for (refused) |r| {
        const got = rt.admit(r.target, caps, .{}).refused;
        try t.expectEqual(r.status, got.status);
        try t.expectEqualStrings(r.code, got.code);
    }
    const long = "/v1/realtime?model=" ++ comptime times('m', 129);
    try t.expectEqualStrings("invalid_model", rt.admit(long, caps, .{}).refused.code);
    try t.expectEqualStrings(comptime times('m', 128), rt.admit(long[0 .. long.len - 1], caps, .{}).ok);
    try t.expectEqualStrings("realtime_unavailable", rt.admit("/v1/realtime?model=m", .{ .voices = &.{} }, .{}).refused.code);
}

test "realtime session.created and session.updated: the settings as frames, and an update that applies whole or not at all" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try open(t.allocator, caps, .{});
    defer s.deinit();
    try t.expectEqualStrings(
        \\{"type":"session.created","event_id":"event_1","session":{"id":"sess_7","object":"realtime.session","model":"org/voice-1","modalities":["text","audio"],"voice":"aria","instructions":"","input_audio_format":"pcm16","output_audio_format":"pcm16","turn_detection":null}}
    , try s.opened(a));
    const updated = try s.handle(a, "{\"type\":\"session.update\",\"event_id\":\"c1\",\"session\":{\"voice\":\"basil\",\"modalities\":[\"text\"],\"instructions\":\"Be brief.\",\"input_audio_format\":\"g711_ulaw\",\"output_audio_format\":\"g711_alaw\",\"turn_detection\":null}}");
    try t.expect(updated.action == .none);
    try t.expectEqualStrings(
        \\{"type":"session.updated","event_id":"event_2","session":{"id":"sess_7","object":"realtime.session","model":"org/voice-1","modalities":["text"],"voice":"basil","instructions":"Be brief.","input_audio_format":"g711_ulaw","output_audio_format":"g711_alaw","turn_detection":null}}
    , updated.frame.?);
    const bad = [_]struct { body: []const u8, code: []const u8 }{
        .{ .body = "{\"voice\":\"aria\",\"modalities\":[\"audio\"]}", .code = "invalid_value" },
        .{ .body = "{\"voice\":\"aria\",\"modalities\":[\"text\",\"text\"]}", .code = "invalid_value" },
        .{ .body = "{\"voice\":\"nobody\"}", .code = "invalid_value" },
        .{ .body = "{\"voice\":3}", .code = "invalid_type" },
        .{ .body = "{\"voice\":\"aria\",\"input_audio_format\":\"mp3\"}", .code = "invalid_value" },
        .{ .body = "{\"voice\":\"aria\",\"temperature\":0.8}", .code = "unknown_parameter" },
        .{ .body = "{\"voice\":\"aria\",\"turn_detection\":{\"type\":\"server_vad\"}}", .code = "turn_detection_unsupported" },
        .{ .body = "[]", .code = "invalid_type" },
    };
    var small = try open(t.allocator, caps, .{ .max_instructions_bytes = 64 });
    defer small.deinit();
    for (bad) |b| {
        const msg = try std.fmt.allocPrint(a, "{{\"type\":\"session.update\",\"session\":{s}}}", .{b.body});
        try expectError(a, try small.handle(a, msg), b.code);
        try expectError(a, try s.handle(a, msg), b.code);
    }
    const long = "{\"type\":\"session.update\",\"session\":{\"voice\":\"basil\",\"instructions\":\"" ++ comptime times('x', 65) ++ "\"}}";
    try expectError(a, try small.handle(a, long), "invalid_value");
    try t.expectEqualStrings("basil", s.voice);
    try t.expectEqualStrings("aria", small.voice);
    try t.expectEqualStrings("", small.instructions);
    try t.expectEqual(rt.Modalities.text, s.modalities);
    try t.expectEqual(rt.Format.g711_ulaw, s.input_format);
}

test "realtime server_vad: accepted only when the driver segments turns, with its bounds checked" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try open(t.allocator, vad_caps, .{});
    defer s.deinit();
    const ok = try s.handle(a, "{\"type\":\"session.update\",\"session\":{\"turn_detection\":{\"type\":\"server_vad\",\"threshold\":1,\"silence_duration_ms\":800}}}");
    const turn = field(try parsed(a, ok.frame.?), &.{ "session", "turn_detection" });
    try t.expectEqualStrings("server_vad", turn.object.get("type").?.string);
    try t.expectEqual(@as(i64, 300), turn.object.get("prefix_padding_ms").?.integer);
    try t.expectEqual(@as(i64, 800), turn.object.get("silence_duration_ms").?.integer);
    try t.expectEqual(@as(f64, 1), s.turn.server_vad.threshold);
    for ([_][]const u8{ "{\"type\":\"server_vad\",\"threshold\":1.5}", "{\"type\":\"server_vad\",\"silence_duration_ms\":10001}", "{\"type\":\"server_vad\",\"prefix_padding_ms\":-1}", "{\"type\":\"semantic_vad\"}", "{\"type\":\"server_vad\",\"eagerness\":\"low\"}", "\"server_vad\"" }) |body| {
        const msg = try std.fmt.allocPrint(a, "{{\"type\":\"session.update\",\"session\":{{\"turn_detection\":{s}}}}}", .{body});
        const out = try s.handle(a, msg);
        try t.expectEqualStrings("error", field(try parsed(a, out.frame.?), &.{"type"}).string);
    }
    try t.expectEqual(@as(u32, 800), s.turn.server_vad.silence_duration_ms);
    _ = try s.handle(a, "{\"type\":\"session.update\",\"session\":{\"turn_detection\":null}}");
    try t.expect(s.turn == .none);
}

test "realtime input buffer: base64 audio appended within its cap, committed as items in order, and cleared" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try open(t.allocator, caps, .{ .max_buffer_bytes = 8 });
    defer s.deinit();
    try expectError(a, try s.handle(a, "{\"type\":\"input_audio_buffer.commit\"}"), "input_audio_buffer_commit_empty");
    try t.expectEqual(@as(?[]u8, null), (try s.handle(a, "{\"type\":\"input_audio_buffer.append\",\"audio\":\"AQIDBA==\"}")).frame);
    const refused = [_]struct { audio: []const u8, code: []const u8 }{
        .{ .audio = "\"AQID\"", .code = "invalid_audio" },
        .{ .audio = "\"AQIDBA\"", .code = "invalid_audio" },
        .{ .audio = "\"AQ ID\"", .code = "invalid_audio" },
        .{ .audio = "\"AQ*D\"", .code = "invalid_audio" },
        .{ .audio = "\"\"", .code = "invalid_audio" },
        .{ .audio = "12", .code = "invalid_type" },
        .{ .audio = "\"AQIDBAUG\"", .code = "input_audio_buffer_full" },
    };
    for (refused) |r| {
        const msg = try std.fmt.allocPrint(a, "{{\"type\":\"input_audio_buffer.append\",\"audio\":{s}}}", .{r.audio});
        try expectError(a, try s.handle(a, msg), r.code);
        try t.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, s.buffer.items);
    }
    _ = try s.handle(a, "{\"type\":\"input_audio_buffer.append\",\"audio\":\"BQYHCA==\"}");
    try t.expectEqual(@as(usize, 8), s.buffer.items.len);
    const first = try s.handle(a, "{\"type\":\"input_audio_buffer.commit\",\"event_id\":\"c9\"}");
    try t.expectEqualStrings("{\"type\":\"input_audio_buffer.committed\",\"event_id\":\"event_9\",\"previous_item_id\":null,\"item_id\":\"item_1\"}", first.frame.?);
    try t.expectEqualStrings("item_1", first.action.commit.item_id);
    try t.expectEqualSlices(u8, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, first.action.commit.audio);
    try t.expectEqual(rt.Format.pcm16, first.action.commit.format);
    try t.expectEqual(@as(usize, 0), s.buffer.items.len);
    _ = try s.handle(a, "{\"type\":\"session.update\",\"session\":{\"input_audio_format\":\"g711_alaw\"}}");
    _ = try s.handle(a, "{\"type\":\"input_audio_buffer.append\",\"audio\":\"AQID\"}");
    try expectError(a, try s.handle(a, "{\"type\":\"session.update\",\"session\":{\"input_audio_format\":\"pcm16\"}}"), "input_audio_buffer_not_empty");
    const second = try s.handle(a, "{\"type\":\"input_audio_buffer.commit\"}");
    try t.expectEqualStrings("item_1", field(try parsed(a, second.frame.?), &.{"previous_item_id"}).string);
    try t.expectEqualStrings("item_2", second.action.commit.item_id);
    try t.expectEqual(rt.Format.g711_alaw, second.action.commit.format);
    _ = try s.handle(a, "{\"type\":\"input_audio_buffer.append\",\"audio\":\"AQID\"}");
    const cleared = try s.handle(a, "{\"type\":\"input_audio_buffer.clear\"}");
    try t.expectEqualStrings("input_audio_buffer.cleared", field(try parsed(a, cleared.frame.?), &.{"type"}).string);
    try t.expectEqual(@as(usize, 0), s.buffer.items.len);
    try expectError(a, try s.handle(a, "{\"type\":\"input_audio_buffer.commit\"}"), "input_audio_buffer_commit_empty");
}

test "realtime responses: created with overrides, audio and transcript deltas, done, and one at a time" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try open(t.allocator, caps, .{ .max_delta_bytes = 6 });
    defer s.deinit();
    try t.expectError(error.NoActiveResponse, s.audioDelta(a, &.{ 1, 2 }));
    try t.expectError(error.NoActiveResponse, s.finish(a, .completed));
    try expectError(a, try s.handle(a, "{\"type\":\"response.cancel\"}"), "response_cancel_not_active");
    const created = try s.handle(a, "{\"type\":\"response.create\",\"response\":{\"voice\":\"basil\",\"instructions\":\"Say hi.\"}}");
    try t.expectEqualStrings("{\"type\":\"response.created\",\"event_id\":\"event_2\",\"response\":{\"id\":\"resp_1\",\"object\":\"realtime.response\",\"status\":\"in_progress\",\"output\":[]}}", created.frame.?);
    const r = created.action.respond;
    try t.expectEqualStrings("resp_1", r.response_id);
    try t.expectEqualStrings("item_1", r.item_id);
    try t.expectEqualStrings("basil", r.voice);
    try t.expectEqualStrings("Say hi.", r.instructions);
    try t.expectEqual(rt.Modalities.audio_text, r.modalities);
    try t.expectEqualStrings("aria", s.voice);
    try expectError(a, try s.handle(a, "{\"type\":\"response.create\"}"), "conversation_already_has_active_response");
    try expectError(a, try s.handle(a, "{\"type\":\"session.update\",\"session\":{\"voice\":\"basil\"}}"), "response_active");
    const delta = try s.audioDelta(a, &.{ 0, 1, 2, 3, 4, 5 });
    try t.expectEqualStrings("{\"type\":\"response.audio.delta\",\"event_id\":\"event_5\",\"response_id\":\"resp_1\",\"item_id\":\"item_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"AAECAwQF\"}", delta);
    var back: [6]u8 = undefined;
    try std.base64.standard.Decoder.decode(&back, field(try parsed(a, delta), &.{"delta"}).string);
    try t.expectEqualSlices(u8, &.{ 0, 1, 2, 3, 4, 5 }, &back);
    try t.expectError(error.OddPcm16, s.audioDelta(a, &.{ 1, 2, 3 }));
    try t.expectError(error.DeltaTooLarge, s.audioDelta(a, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }));
    try t.expectError(error.DeltaTooLarge, s.audioDelta(a, &.{}));
    try t.expectError(error.InvalidUtf8, s.transcriptDelta(a, "\xff"));
    const said = try parsed(a, try s.transcriptDelta(a, "héllo"));
    try t.expectEqualStrings("response.audio_transcript.delta", field(said, &.{"type"}).string);
    try t.expectEqualStrings("héllo", field(said, &.{"delta"}).string);
    try t.expectEqualStrings("{\"type\":\"response.done\",\"event_id\":\"event_7\",\"response\":{\"id\":\"resp_1\",\"object\":\"realtime.response\",\"status\":\"completed\",\"status_details\":null}}", try s.finish(a, .completed));
    try t.expectError(error.NoActiveResponse, s.transcriptDelta(a, "late"));
    const text_only = try s.handle(a, "{\"type\":\"response.create\",\"response\":{\"modalities\":[\"text\"]}}");
    try t.expectEqualStrings("resp_2", text_only.action.respond.response_id);
    try t.expectError(error.NotAudio, s.audioDelta(a, &.{ 1, 2 }));
    try t.expectEqualStrings("response.text.delta", field(try parsed(a, try s.transcriptDelta(a, "hi")), &.{"type"}).string);
    try expectError(a, try s.handle(a, "{\"type\":\"response.cancel\",\"response_id\":\"resp_1\"}"), "response_cancel_not_active");
    try expectError(a, try s.handle(a, "{\"type\":\"response.create\",\"response\":{\"voice\":\"nobody\"}}"), "invalid_value");
    const cancelled = try s.handle(a, "{\"type\":\"response.cancel\",\"response_id\":\"resp_2\"}");
    try t.expectEqualStrings("resp_2", cancelled.action.cancel.response_id);
    const done = try parsed(a, cancelled.frame.?);
    try t.expectEqualStrings("cancelled", field(done, &.{ "response", "status" }).string);
    try t.expectEqualStrings("client_cancelled", field(done, &.{ "response", "status_details", "reason" }).string);
    try t.expect(s.active == null);
    try expectError(a, try s.handle(a, "{\"type\":\"response.create\",\"response\":{\"output_audio_format\":\"pcm16\"}}"), "unknown_parameter");
}

test "realtime framing: oversized, malformed, unknown and binary events are error frames that echo the client's id" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try open(t.allocator, caps, .{ .max_event_bytes = 256 });
    defer s.deinit();
    const cases = [_]struct { msg: []const u8, code: []const u8 }{
        .{ .msg = "{\"type\":\"input_audio_buffer.clear\",\"pad\":\"" ++ comptime times('x', 256) ++ "\"}", .code = "event_too_large" },
        .{ .msg = "{\"type\":", .code = "invalid_json" },
        .{ .msg = "[1,2]", .code = "invalid_event" },
        .{ .msg = "{\"event_id\":\"c1\"}", .code = "missing_type" },
        .{ .msg = "{\"type\":7}", .code = "missing_type" },
        .{ .msg = "{\"type\":\"conversation.item.create\"}", .code = "unknown_event_type" },
        .{ .msg = "{\"type\":\"input_audio_buffer.clear\",\"extra\":1}", .code = "unknown_parameter" },
        .{ .msg = "{\"type\":\"input_audio_buffer.append\"}", .code = "missing_required_parameter" },
        .{ .msg = "{\"type\":\"session.update\"}", .code = "missing_required_parameter" },
        .{ .msg = "{\"type\":\"response.cancel\",\"response_id\":5}", .code = "response_cancel_not_active" },
        .{ .msg = "{\"type\":\"input_audio_buffer.clear\",\"event_id\":3}", .code = "invalid_type" },
        .{ .msg = "{\"type\":\"input_audio_buffer.clear\",\"event_id\":\"" ++ comptime times('e', 129) ++ "\"}", .code = "invalid_value" },
    };
    for (cases) |c| try expectError(a, try s.handle(a, c.msg), c.code);
    const echoed = try parsed(a, (try s.handle(a, "{\"type\":\"nope\",\"event_id\":\"client-42\"}")).frame.?);
    try t.expectEqualStrings("client-42", field(echoed, &.{ "error", "event_id" }).string);
    try t.expectEqualStrings("type", field(echoed, &.{ "error", "param" }).string);
    try t.expectEqualStrings("event_13", field(echoed, &.{"event_id"}).string);
    try expectError(a, try s.binaryRefused(a), "binary_frames_unsupported");
}

/// A whole conversation under one allocator, so every allocation in it can be made to fail.
fn conversation(gpa: Allocator) !void {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try open(gpa, vad_caps, .{});
    defer s.deinit();
    _ = try s.opened(a);
    for ([_][]const u8{
        "{\"type\":\"session.update\",\"session\":{\"instructions\":\"Be kind.\",\"turn_detection\":{\"type\":\"server_vad\",\"threshold\":0.25}}}",
        "{\"type\":\"session.update\",\"session\":{\"voice\":\"ghost\"}}",
        "{\"type\":\"input_audio_buffer.append\",\"audio\":\"AQIDBA==\"}",
        "{\"type\":\"input_audio_buffer.append\",\"audio\":\"AQID\"}",
        "{\"type\":\"input_audio_buffer.commit\"}",
        "{\"type\":\"input_audio_buffer.append\",\"audio\":\"AQIDBA==\"}",
        "{\"type\":\"input_audio_buffer.clear\"}",
        "{\"type\":\"response.create\",\"response\":{\"instructions\":\"Now.\"}}",
        "not json",
    }) |msg| _ = try s.handle(a, msg);
    _ = try s.audioDelta(a, &.{ 1, 2, 3, 4 });
    _ = try s.transcriptDelta(a, "ok");
    _ = try s.finish(a, .completed);
    _ = try s.handle(a, "{\"type\":\"response.create\"}");
    _ = try s.handle(a, "{\"type\":\"response.cancel\"}");
    _ = try s.binaryRefused(a);
    try t.expectEqualStrings("Be kind.", s.instructions);
}

test "realtime session: every allocation failure is OutOfMemory, with nothing leaked or half-applied" {
    try t.checkAllAllocationFailures(t.allocator, conversation, .{});
}

test "realtime session: a session.update that fails to allocate leaves the old settings in place" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    for (0..3) |fail_at| {
        var failing: std.testing.FailingAllocator = .init(t.allocator, .{ .fail_index = 3 + fail_at });
        var s = try open(failing.allocator(), caps, .{});
        defer s.deinit();
        const got = s.handle(failing.allocator(), "{\"type\":\"session.update\",\"session\":{\"voice\":\"basil\",\"instructions\":\"new\"}}");
        if (got) |out| {
            failing.allocator().free(out.frame.?);
            try t.expectEqualStrings("basil", s.voice);
        } else |e| {
            try t.expectEqual(error.OutOfMemory, e);
            try t.expectEqualStrings("aria", s.voice);
            try t.expectEqualStrings("", s.instructions);
            try t.expectEqual(@as(u64, 1), s.next_event);
        }
    }
}
