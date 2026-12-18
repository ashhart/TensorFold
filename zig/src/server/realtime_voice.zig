//! OpenAI-compatible Realtime voice sessions: bounded admission, client event checks, session state and server frames.
const std = @import("std");
const Allocator = std.mem.Allocator;
const J = std.json.Value;
const b64 = std.base64.standard;

/// Every size a client can push against; a session refuses what is larger and keeps its state.
pub const Limits = struct {
    /// The largest client text message, base64 audio included.
    max_event_bytes: usize = 4 << 20,
    /// The most decoded audio the input buffer holds before a commit or clear.
    max_buffer_bytes: usize = 15 << 20,
    /// The most raw audio one response.audio.delta carries; the driver sends longer audio in pieces.
    max_delta_bytes: usize = 64 << 10,
    max_instructions_bytes: usize = 64 << 10,
    max_name_bytes: usize = 128,
};

/// What the serving engines can do; a session offers nothing beyond it.
pub const Capabilities = struct {
    /// The voices a response may use, the first the default. Empty means no speech engine: admission refuses.
    voices: []const []const u8,
    /// Whether the driver segments turns itself; without it a client must commit and ask for each response.
    server_vad: bool = false,
};

pub const Format = enum { pcm16, g711_ulaw, g711_alaw };
pub const Modalities = enum { text, audio_text };
pub const Vad = struct { threshold: f64 = 0.5, prefix_padding_ms: u32 = 300, silence_duration_ms: u32 = 500 };
pub const TurnDetection = union(enum) { none, server_vad: Vad };
pub const max_vad_ms: u32 = 10_000;

/// A refusal before the upgrade: the HTTP status, a stable code and the reason.
pub const Refusal = struct { status: u16, code: []const u8, message: []const u8 };
pub const Admission = union(enum) { ok: []const u8, refused: Refusal };

/// Checks `/v1/realtime?model=...` before the upgrade: another path, or any other parameter, is refused.
pub fn admit(target: []const u8, caps: Capabilities, limits: Limits) Admission {
    const q = std.mem.indexOfScalar(u8, target, '?') orelse target.len;
    if (!std.mem.eql(u8, target[0..q], "/v1/realtime")) return refuse(404, "not_found", "no such route");
    if (caps.voices.len == 0) return refuse(404, "realtime_unavailable", "this server has no speech engine loaded");
    var model: ?[]const u8 = null;
    if (q < target.len) {
        var params = std.mem.splitScalar(u8, target[q + 1 ..], '&');
        while (params.next()) |p| {
            if (!std.mem.startsWith(u8, p, "model=")) return refuse(400, "unknown_parameter", "the only query parameter is model");
            if (model != null) return refuse(400, "duplicate_parameter", "model is given twice");
            model = p["model=".len..];
        }
    }
    const m = model orelse return refuse(400, "missing_model", "model is required");
    if (!safeName(m, limits)) return refuse(400, "invalid_model", "model must be 1 to 128 of A-Z a-z 0-9 . _ - : /");
    return .{ .ok = m };
}

fn refuse(status: u16, code: []const u8, message: []const u8) Admission {
    return .{ .refused = .{ .status = status, .code = code, .message = message } };
}

fn safeName(s: []const u8, limits: Limits) bool {
    if (s.len == 0 or s.len > limits.max_name_bytes) return false;
    for (s) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "._-:/", c) == null) return false;
    return true;
}

/// What the driver does after a client event: nothing, take committed audio, start a response, or stop one.
pub const Action = union(enum) {
    none,
    /// Audio the client committed as a user item, in the input format; owned by the call's allocator.
    commit: struct { item_id: []const u8, audio: []const u8, format: Format },
    /// A response to run; its settings are the session's with the request's overrides, owned by the call's allocator.
    respond: struct { response_id: []const u8, item_id: []const u8, modalities: Modalities, voice: []const u8, instructions: []const u8, format: Format },
    cancel: struct { response_id: []const u8 },
};

/// The server frame to send (null for an append that needs none) and what the driver does next.
pub const Outcome = struct { frame: ?[]u8, action: Action = .none };

/// A response in progress: the ids its frames carry and the settings it runs with.
const Active = struct { number: u64, item: u64, modalities: Modalities, format: Format };

/// One socket's realtime session; the settings and the input buffer are owned by ``gpa``.
pub const Session = struct {
    gpa: Allocator,
    limits: Limits,
    caps: Capabilities,
    number: u64,
    model: []u8,
    voice: []u8,
    instructions: []u8,
    modalities: Modalities = .audio_text,
    input_format: Format = .pcm16,
    output_format: Format = .pcm16,
    turn: TurnDetection = .none,
    buffer: std.ArrayList(u8) = .empty,
    next_event: u64 = 1,
    next_item: u64 = 1,
    next_response: u64 = 1,
    last_item: ?u64 = null,
    active: ?Active = null,

    /// A session for an admitted ``model``; ``number`` names it sess_<number> in its frames.
    pub fn init(gpa: Allocator, caps: Capabilities, limits: Limits, number: u64, model: []const u8) Allocator.Error!Session {
        std.debug.assert(caps.voices.len > 0);
        const m = try gpa.dupe(u8, model);
        errdefer gpa.free(m);
        const v = try gpa.dupe(u8, caps.voices[0]);
        errdefer gpa.free(v);
        return .{ .gpa = gpa, .limits = limits, .caps = caps, .number = number, .model = m, .voice = v, .instructions = try gpa.dupe(u8, "") };
    }

    pub fn deinit(s: *Session) void {
        s.buffer.deinit(s.gpa);
        for ([_][]u8{ s.model, s.voice, s.instructions }) |x| s.gpa.free(x);
    }

    /// The first frame a socket sends: session.created with the defaults.
    pub fn opened(s: *Session, a: Allocator) Allocator.Error![]u8 {
        return s.sessionFrame(a, "session.created");
    }

    /// One client text message: a frame and an action, or an error frame with the session left as it was.
    pub fn handle(s: *Session, a: Allocator, message: []const u8) Allocator.Error!Outcome {
        if (message.len > s.limits.max_event_bytes) return s.problem(a, "event_too_large", "the event is larger than the session allows", null, null);
        var arena: std.heap.ArenaAllocator = .init(a);
        defer arena.deinit();
        const root = std.json.parseFromSliceLeaky(J, arena.allocator(), message, .{}) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return s.problem(a, "invalid_json", "the event is not valid JSON", null, null),
        };
        if (root != .object) return s.problem(a, "invalid_event", "an event is a JSON object", null, null);
        const ev = root.object;
        const client_id: ?[]const u8 = switch (ev.get("event_id") orelse .null) {
            .null => null,
            .string => |id| if (id.len <= s.limits.max_name_bytes) id else return s.problem(a, "invalid_value", "event_id is too long", "event_id", null),
            else => return s.problem(a, "invalid_type", "event_id must be a string", "event_id", null),
        };
        const kind = switch (ev.get("type") orelse .null) {
            .string => |t| t,
            else => return s.problem(a, "missing_type", "an event needs a string type", "type", client_id),
        };
        const Kind = enum { @"session.update", @"input_audio_buffer.append", @"input_audio_buffer.commit", @"input_audio_buffer.clear", @"response.create", @"response.cancel" };
        const k = std.meta.stringToEnum(Kind, kind) orelse return s.problem(a, "unknown_event_type", "this event type is not supported", "type", client_id);
        const fields: []const []const u8 = switch (k) {
            .@"session.update" => &.{"session"},
            .@"input_audio_buffer.append" => &.{"audio"},
            .@"input_audio_buffer.commit", .@"input_audio_buffer.clear" => &.{},
            .@"response.create" => &.{"response"},
            .@"response.cancel" => &.{"response_id"},
        };
        for (ev.keys()) |key| {
            if (std.mem.eql(u8, key, "type") or std.mem.eql(u8, key, "event_id")) continue;
            for (fields) |f| {
                if (std.mem.eql(u8, f, key)) break;
            } else return s.problem(a, "unknown_parameter", "the event has a field this server does not take", key, client_id);
        }
        const c: Ctx = .{ .s = s, .a = a, .client = client_id };
        return switch (k) {
            .@"session.update" => c.update(ev.get("session") orelse return c.fail("missing_required_parameter", "session.update needs session", "session")),
            .@"input_audio_buffer.append" => c.append(ev.get("audio") orelse return c.fail("missing_required_parameter", "append needs audio", "audio")),
            .@"input_audio_buffer.commit" => c.commit(),
            .@"input_audio_buffer.clear" => c.clear(),
            .@"response.create" => c.create(ev.get("response") orelse .null),
            .@"response.cancel" => c.cancel(ev.get("response_id") orelse .null),
        };
    }

    /// The error frame for a binary message: the protocol is JSON text only.
    pub fn binaryRefused(s: *Session, a: Allocator) Allocator.Error!Outcome {
        return s.problem(a, "binary_frames_unsupported", "send events as JSON text frames", null, null);
    }

    /// One piece of the active response's audio, in the output format, as response.audio.delta.
    pub fn audioDelta(s: *Session, a: Allocator, audio: []const u8) error{ OutOfMemory, NoActiveResponse, NotAudio, DeltaTooLarge, OddPcm16 }![]u8 {
        const r = s.active orelse return error.NoActiveResponse;
        if (r.modalities != .audio_text) return error.NotAudio;
        if (audio.len == 0 or audio.len > s.limits.max_delta_bytes) return error.DeltaTooLarge;
        if (r.format == .pcm16 and audio.len % 2 != 0) return error.OddPcm16;
        const text = try a.alloc(u8, b64.Encoder.calcSize(audio.len));
        defer a.free(text);
        return s.deltaFrame(a, "response.audio.delta", r, b64.Encoder.encode(text, audio));
    }

    /// One piece of the active response's transcript (or text, for a text-only response) as UTF-8.
    pub fn transcriptDelta(s: *Session, a: Allocator, text: []const u8) error{ OutOfMemory, NoActiveResponse, DeltaTooLarge, InvalidUtf8 }![]u8 {
        const r = s.active orelse return error.NoActiveResponse;
        if (text.len == 0 or text.len > s.limits.max_delta_bytes) return error.DeltaTooLarge;
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        const name = if (r.modalities == .audio_text) "response.audio_transcript.delta" else "response.text.delta";
        return s.deltaFrame(a, name, r, text);
    }

    /// Ends the active response as completed or failed with response.done; the session takes the next one.
    pub fn finish(s: *Session, a: Allocator, status: enum { completed, failed }) error{ OutOfMemory, NoActiveResponse }![]u8 {
        const r = s.active orelse return error.NoActiveResponse;
        const frame = try s.doneFrame(a, r.number, @tagName(status));
        s.active = null;
        return frame;
    }

    fn deltaFrame(s: *Session, a: Allocator, name: []const u8, r: Active, delta: []const u8) Allocator.Error![]u8 {
        var ids: Ids = .{};
        const frame = try write(a, .{ .type = name, .event_id = ids.event(s), .response_id = ids.response(r.number), .item_id = ids.item(r.item), .output_index = @as(u32, 0), .content_index = @as(u32, 0), .delta = delta });
        s.next_event += 1;
        return frame;
    }

    fn doneFrame(s: *Session, a: Allocator, number: u64, status: []const u8) Allocator.Error![]u8 {
        var ids: Ids = .{};
        const Details = struct { type: []const u8, reason: []const u8 };
        const details: ?Details = if (std.mem.eql(u8, status, "cancelled")) .{ .type = "cancelled", .reason = "client_cancelled" } else null;
        const frame = try write(a, .{ .type = "response.done", .event_id = ids.event(s), .response = .{ .id = ids.response(number), .object = "realtime.response", .status = status, .status_details = details } });
        s.next_event += 1;
        return frame;
    }

    fn sessionFrame(s: *Session, a: Allocator, name: []const u8) Allocator.Error![]u8 {
        var ids: Ids = .{};
        const VadOut = struct { type: []const u8 = "server_vad", threshold: f64, prefix_padding_ms: u32, silence_duration_ms: u32 };
        const turn: ?VadOut = switch (s.turn) {
            .none => null,
            .server_vad => |v| .{ .threshold = v.threshold, .prefix_padding_ms = v.prefix_padding_ms, .silence_duration_ms = v.silence_duration_ms },
        };
        const modalities: []const []const u8 = if (s.modalities == .audio_text) &.{ "text", "audio" } else &.{"text"};
        const frame = try write(a, .{ .type = name, .event_id = ids.event(s), .session = .{
            .id = ids.session(s.number),
            .object = "realtime.session",
            .model = s.model,
            .modalities = modalities,
            .voice = s.voice,
            .instructions = s.instructions,
            .input_audio_format = @tagName(s.input_format),
            .output_audio_format = @tagName(s.output_format),
            .turn_detection = turn,
        } });
        s.next_event += 1;
        return frame;
    }

    fn problem(s: *Session, a: Allocator, code: []const u8, message: []const u8, param: ?[]const u8, client: ?[]const u8) Allocator.Error!Outcome {
        var ids: Ids = .{};
        const frame = try write(a, .{ .type = "error", .event_id = ids.event(s), .@"error" = .{ .type = "invalid_request_error", .code = code, .message = message, .param = param, .event_id = client } });
        s.next_event += 1;
        return .{ .frame = frame };
    }
};

/// Stack text for the ids one frame carries, so a frame costs one allocation.
const Ids = struct {
    bufs: [4][32]u8 = undefined,
    used: usize = 0,

    fn put(ids: *Ids, comptime prefix: []const u8, n: u64) []const u8 {
        defer ids.used += 1;
        return std.fmt.bufPrint(&ids.bufs[ids.used], prefix ++ "_{d}", .{n}) catch unreachable;
    }
    fn event(ids: *Ids, s: *const Session) []const u8 {
        return ids.put("event", s.next_event);
    }
    fn item(ids: *Ids, n: u64) []const u8 {
        return ids.put("item", n);
    }
    fn response(ids: *Ids, n: u64) []const u8 {
        return ids.put("resp", n);
    }
    fn session(ids: *Ids, n: u64) []const u8 {
        return ids.put("sess", n);
    }
};

fn write(a: Allocator, value: anytype) Allocator.Error![]u8 {
    return std.json.Stringify.valueAlloc(a, value, .{}) catch |e| switch (e) {
        error.OutOfMemory => error.OutOfMemory,
    };
}

/// Settings a session.update or response.create names, checked in full before any of them apply.
const Staged = struct {
    modalities: ?Modalities = null,
    voice: ?[]const u8 = null,
    instructions: ?[]const u8 = null,
    input_format: ?Format = null,
    output_format: ?Format = null,
    turn: ?TurnDetection = null,
};

const Bad = struct { code: []const u8, message: []const u8, param: []const u8 };

/// One client event's handling: the session, the call's allocator, and the client's event id for error frames.
const Ctx = struct {
    s: *Session,
    a: Allocator,
    client: ?[]const u8,

    fn fail(c: Ctx, code: []const u8, message: []const u8, param: ?[]const u8) Allocator.Error!Outcome {
        return c.s.problem(c.a, code, message, param, c.client);
    }

    fn update(c: Ctx, v: J) Allocator.Error!Outcome {
        const s = c.s;
        const allowed = &.{ "modalities", "voice", "instructions", "input_audio_format", "output_audio_format", "turn_detection" };
        const st = switch (stage(s, v, allowed)) {
            .ok => |st| st,
            .bad => |b| return c.fail(b.code, b.message, b.param),
        };
        if (s.active != null) return c.fail("response_active", "the session cannot change while a response runs; cancel it or wait for response.done", "session");
        if (st.input_format) |f| if (f != s.input_format and s.buffer.items.len > 0)
            return c.fail("input_audio_buffer_not_empty", "commit or clear the buffered audio before changing its format", "session.input_audio_format");
        const voice = if (st.voice) |x| try s.gpa.dupe(u8, x) else null;
        errdefer if (voice) |x| s.gpa.free(x);
        const instructions = if (st.instructions) |x| try s.gpa.dupe(u8, x) else null;
        errdefer if (instructions) |x| s.gpa.free(x);
        var next = s.*;
        if (voice) |x| next.voice = x;
        if (instructions) |x| next.instructions = x;
        if (st.modalities) |x| next.modalities = x;
        if (st.input_format) |x| next.input_format = x;
        if (st.output_format) |x| next.output_format = x;
        if (st.turn) |x| next.turn = x;
        const frame = try next.sessionFrame(c.a, "session.updated");
        if (voice != null) s.gpa.free(s.voice);
        if (instructions != null) s.gpa.free(s.instructions);
        s.* = next;
        return .{ .frame = frame };
    }

    fn append(c: Ctx, v: J) Allocator.Error!Outcome {
        const s = c.s;
        const text = switch (v) {
            .string => |t| t,
            else => return c.fail("invalid_type", "audio must be a base64 string", "audio"),
        };
        const n = b64.Decoder.calcSizeForSlice(text) catch return c.fail("invalid_audio", "audio is not standard padded base64", "audio");
        if (n == 0) return c.fail("invalid_audio", "audio is empty", "audio");
        if (s.input_format == .pcm16 and n % 2 != 0) return c.fail("invalid_audio", "pcm16 audio is whole 16-bit samples", "audio");
        if (n > s.limits.max_buffer_bytes - s.buffer.items.len) return c.fail("input_audio_buffer_full", "the input audio buffer is full; commit or clear it", "audio");
        try s.buffer.ensureUnusedCapacity(s.gpa, n);
        b64.Decoder.decode(s.buffer.unusedCapacitySlice()[0..n], text) catch return c.fail("invalid_audio", "audio is not standard padded base64", "audio");
        s.buffer.items.len += n;
        return .{ .frame = null };
    }

    fn commit(c: Ctx) Allocator.Error!Outcome {
        const s = c.s;
        if (s.buffer.items.len == 0) return c.fail("input_audio_buffer_commit_empty", "the input audio buffer is empty", null);
        var ids: Ids = .{};
        const item = ids.item(s.next_item);
        const previous = if (s.last_item) |p| ids.item(p) else null;
        const frame = try write(c.a, .{ .type = "input_audio_buffer.committed", .event_id = ids.event(s), .previous_item_id = previous, .item_id = item });
        errdefer c.a.free(frame);
        const item_id = try c.a.dupe(u8, item);
        errdefer c.a.free(item_id);
        const audio = try c.a.dupe(u8, s.buffer.items);
        s.next_event += 1;
        s.last_item = s.next_item;
        s.next_item += 1;
        s.buffer.clearAndFree(s.gpa);
        return .{ .frame = frame, .action = .{ .commit = .{ .item_id = item_id, .audio = audio, .format = s.input_format } } };
    }

    fn clear(c: Ctx) Allocator.Error!Outcome {
        const s = c.s;
        var ids: Ids = .{};
        const frame = try write(c.a, .{ .type = "input_audio_buffer.cleared", .event_id = ids.event(s) });
        s.next_event += 1;
        s.buffer.clearAndFree(s.gpa);
        return .{ .frame = frame };
    }

    fn create(c: Ctx, v: J) Allocator.Error!Outcome {
        const s = c.s;
        const st: Staged = switch (v) {
            .null => .{},
            else => switch (stage(s, v, &.{ "modalities", "voice", "instructions" })) {
                .ok => |st| st,
                .bad => |b| return c.fail(b.code, b.message, b.param),
            },
        };
        if (s.active != null) return c.fail("conversation_already_has_active_response", "a response is already running", null);
        const r: Active = .{ .number = s.next_response, .item = s.next_item, .modalities = st.modalities orelse s.modalities, .format = s.output_format };
        var ids: Ids = .{};
        const Created = struct { id: []const u8, object: []const u8 = "realtime.response", status: []const u8 = "in_progress", output: []const []const u8 = &.{} };
        const frame = try write(c.a, .{ .type = "response.created", .event_id = ids.event(s), .response = Created{ .id = ids.response(r.number) } });
        errdefer c.a.free(frame);
        const response_id = try c.a.dupe(u8, ids.response(r.number));
        errdefer c.a.free(response_id);
        const item_id = try c.a.dupe(u8, ids.item(r.item));
        errdefer c.a.free(item_id);
        const voice = try c.a.dupe(u8, st.voice orelse s.voice);
        errdefer c.a.free(voice);
        const instructions = try c.a.dupe(u8, st.instructions orelse s.instructions);
        s.next_event += 1;
        s.next_response += 1;
        s.next_item += 1;
        s.active = r;
        return .{ .frame = frame, .action = .{ .respond = .{ .response_id = response_id, .item_id = item_id, .modalities = r.modalities, .voice = voice, .instructions = instructions, .format = r.format } } };
    }

    fn cancel(c: Ctx, v: J) Allocator.Error!Outcome {
        const s = c.s;
        const r = s.active orelse return c.fail("response_cancel_not_active", "no response is running", null);
        var ids: Ids = .{};
        switch (v) {
            .null => {},
            .string => |id| if (!std.mem.eql(u8, id, ids.response(r.number))) return c.fail("response_cancel_not_active", "that response is not the one running", "response_id"),
            else => return c.fail("invalid_type", "response_id must be a string", "response_id"),
        }
        const frame = try s.doneFrame(c.a, r.number, "cancelled");
        errdefer c.a.free(frame);
        const response_id = try c.a.dupe(u8, ids.response(r.number));
        s.active = null;
        return .{ .frame = frame, .action = .{ .cancel = .{ .response_id = response_id } } };
    }
};

const StageResult = union(enum) { ok: Staged, bad: Bad };

fn bad(code: []const u8, message: []const u8, param: []const u8) StageResult {
    return .{ .bad = .{ .code = code, .message = message, .param = param } };
}

/// Reads session or response settings into a Staged; the first unknown field, wrong type or bad value refuses them.
fn stage(s: *const Session, v: J, comptime allowed: []const []const u8) StageResult {
    if (v != .object) return bad("invalid_type", "settings are a JSON object", "session");
    var st: Staged = .{};
    var it = v.object.iterator();
    while (it.next()) |e| {
        const key = e.key_ptr.*;
        const val = e.value_ptr.*;
        const known = inline for (allowed) |name| {
            if (std.mem.eql(u8, key, name)) {
                if (@field(Fields, name)(s, val, &st)) |b| return .{ .bad = b };
                break true;
            }
        } else false;
        if (!known) return bad("unknown_parameter", "this setting is not supported", key);
    }
    return .{ .ok = st };
}

/// One checker per setting, named as the field: null when the value is good and staged.
const Fields = struct {
    fn modalities(s: *const Session, v: J, st: *Staged) ?Bad {
        _ = s;
        const items = if (v == .array) v.array.items else return .{ .code = "invalid_type", .message = "modalities is an array of strings", .param = "modalities" };
        var text = false;
        var audio = false;
        for (items) |m| {
            const name = if (m == .string) m.string else return .{ .code = "invalid_type", .message = "modalities is an array of strings", .param = "modalities" };
            const seen = if (std.mem.eql(u8, name, "text")) &text else if (std.mem.eql(u8, name, "audio")) &audio else return .{ .code = "invalid_value", .message = "modalities are text and audio", .param = "modalities" };
            if (seen.*) return .{ .code = "invalid_value", .message = "a modality is named twice", .param = "modalities" };
            seen.* = true;
        }
        if (!text) return .{ .code = "invalid_value", .message = "modalities must include text: [\"text\"] or [\"text\", \"audio\"]", .param = "modalities" };
        st.modalities = if (audio) .audio_text else .text;
        return null;
    }

    fn voice(s: *const Session, v: J, st: *Staged) ?Bad {
        const name = if (v == .string) v.string else return .{ .code = "invalid_type", .message = "voice is a string", .param = "voice" };
        for (s.caps.voices) |known| if (std.mem.eql(u8, known, name)) {
            st.voice = name;
            return null;
        };
        return .{ .code = "invalid_value", .message = "the loaded speech engine has no such voice", .param = "voice" };
    }

    fn instructions(s: *const Session, v: J, st: *Staged) ?Bad {
        const text = if (v == .string) v.string else return .{ .code = "invalid_type", .message = "instructions is a string", .param = "instructions" };
        if (text.len > s.limits.max_instructions_bytes) return .{ .code = "invalid_value", .message = "instructions are longer than the session allows", .param = "instructions" };
        st.instructions = text;
        return null;
    }

    fn input_audio_format(s: *const Session, v: J, st: *Staged) ?Bad {
        _ = s;
        st.input_format = format(v) orelse return .{ .code = "invalid_value", .message = "audio formats are pcm16, g711_ulaw and g711_alaw", .param = "input_audio_format" };
        return null;
    }

    fn output_audio_format(s: *const Session, v: J, st: *Staged) ?Bad {
        _ = s;
        st.output_format = format(v) orelse return .{ .code = "invalid_value", .message = "audio formats are pcm16, g711_ulaw and g711_alaw", .param = "output_audio_format" };
        return null;
    }

    fn turn_detection(s: *const Session, v: J, st: *Staged) ?Bad {
        if (v == .null) {
            st.turn = .none;
            return null;
        }
        const p = "turn_detection";
        if (v != .object) return .{ .code = "invalid_type", .message = "turn_detection is null or an object", .param = p };
        const kind = v.object.get("type") orelse J.null;
        if (kind != .string or !std.mem.eql(u8, kind.string, "server_vad")) return .{ .code = "invalid_value", .message = "the turn detection type is server_vad", .param = p };
        if (!s.caps.server_vad) return .{ .code = "turn_detection_unsupported", .message = "this server does not detect turns; commit audio and send response.create", .param = p };
        var vad: Vad = .{};
        var it = v.object.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            const val = e.value_ptr.*;
            if (std.mem.eql(u8, key, "type")) continue;
            if (std.mem.eql(u8, key, "threshold")) {
                const t: f64 = switch (val) {
                    .float => |f| f,
                    .integer => |i| @floatFromInt(i),
                    else => return .{ .code = "invalid_type", .message = "threshold is a number", .param = p },
                };
                if (!(t >= 0 and t <= 1)) return .{ .code = "invalid_value", .message = "threshold is from 0 to 1", .param = p };
                vad.threshold = t;
            } else if (std.mem.eql(u8, key, "prefix_padding_ms") or std.mem.eql(u8, key, "silence_duration_ms")) {
                const ms = if (val == .integer and val.integer >= 0 and val.integer <= max_vad_ms) val.integer else return .{ .code = "invalid_value", .message = "turn detection times are whole milliseconds up to 10000", .param = p };
                if (key[0] == 'p') vad.prefix_padding_ms = @intCast(ms) else vad.silence_duration_ms = @intCast(ms);
            } else return .{ .code = "unknown_parameter", .message = "this turn detection setting is not supported", .param = p };
        }
        st.turn = .{ .server_vad = vad };
        return null;
    }

    fn format(v: J) ?Format {
        return if (v == .string) std.meta.stringToEnum(Format, v.string) else null;
    }
};
