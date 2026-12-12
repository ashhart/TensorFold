//! POST /v1/audio/music: synchronous ACE-Music-V1-Flash song generation returning stereo 48 kHz WAV or PCM.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const audio_out = @import("audio_out.zig");
const log = @import("log.zig");
const clock = @import("clock.zig");
const ids = @import("ids.zig");
const wait = @import("wait_reason.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Mailbox = @import("mailbox.zig").Mailbox;
const streaming = @import("speech_stream.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

const max_caption_bytes = 8 * 1024;
const max_lyrics_bytes = 32 * 1024;
const page = @embedFile("music_ui.html");

/// GET /music: serves the embedded ACE-Music Studio web UI.
pub fn view(_: *Server, c: *Conn, _: Allocator) void {
    c.startResponse(200, null) catch return;
    c.addHeader("Content-Type", "text/html; charset=utf-8") catch return;
    c.addHeader("Cache-Control", "no-store") catch return;
    var len: [24]u8 = undefined;
    c.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{page.len}) catch return) catch return;
    c.finish(page) catch {};
}

const Plan = struct {
    caption: []const u8,
    lyrics: []const u8 = "",
    duration: ?f64 = null,
    bpm: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    use_abc: bool = false,
    score: ?[]const u8 = null,
    seed: u64 = 42,
    steps: u32 = 15,
    sampler: api.MusicSampler = .ab3,
    loop_depth: u32 = 2,
    streaming: bool = true,
    use_drafter: bool = true,
    format: audio_out.Format = .wav,
};

pub fn post(srv: *Server, c: *Conn, a: Allocator) !void {
    const cap = srv.info.music orelse {
        _ = try http_body.read(c, a, http_body.limit);
        return routes.unknown(c, a);
    };
    var cx: Cx = .{ .a = a };
    const id = try ids.make(a, "music-", 32);
    c.id = id;
    const received = clock.nowNs(srv.io);
    const raw = http_body.readJson(c, &cx) catch |e| return refused(c, a, &cx, id, e);
    const plan = prepare(&cx, cap, raw) catch |e| return refused(c, a, &cx, id, e);

    var pcm: std.ArrayList(f32) = .empty;
    defer pcm.deinit(srv.gpa);
    var result: api.MusicResult = .{};
    const req: api.MusicRequest = .{
        .caption = plan.caption,
        .lyrics = plan.lyrics,
        .duration = plan.duration,
        .max_duration = @floatFromInt(cap.max_duration_s),
        .bpm = plan.bpm,
        .keyscale = plan.keyscale,
        .timesignature = plan.timesignature,
        .use_abc = plan.use_abc,
        .score = plan.score,
        .seed = plan.seed,
        .steps = plan.steps,
        .sampler = plan.sampler,
        .loop_depth = plan.loop_depth,
        .streaming = plan.streaming,
        .use_drafter = plan.use_drafter,
        .result = &result,
        .pcm = &pcm,
        .alloc = srv.gpa,
    };

    var box: Mailbox = .{ .io = srv.io, .gpa = srv.gpa };
    defer box.deinit();
    const engine_id = srv.next_id.fetchAdd(1, .monotonic);
    if (srv.keepalive) |k| k.begin();
    defer if (srv.keepalive) |k| k.end();

    srv.engine.submitMusic(engine_id, &req, .{ .ctx = &box, .event = Mailbox.onEvent }) catch |e| {
        const err_ret = switch (e) {
            error.Busy => blk: {
                srv.load.refused(.engine_busy);
                cx.code = wait.engine_busy;
                break :blk cx.fail(.capacity, "the music engine is busy; retry shortly", .{});
            },
            error.Closed => cx.fail(.other, "the scheduler is closed", .{}),
            error.InvalidRequest => cx.fail(.request, "invalid music generation parameters", .{}),
            error.Unsupported => cx.fail(.request, "this model does not support music generation", .{}),
        };
        return refused(c, a, &cx, id, err_ret);
    };

    if (streaming.settle(srv, c, &box, engine_id, null) == null) {
        return refused(c, a, &cx, id, cx.fail(.capacity, "the client left before the song was ready", .{}));
    }
    box.mutex.lockUncancelable(box.io);
    const reason = box.reason;
    box.mutex.unlock(box.io);
    if (reason == .failed) {
        const why = if (box.message.len > 0) a.dupe(u8, box.message) catch "music generation failed" else "music generation failed";
        return refused(c, a, &cx, id, cx.fail(.server, "{s}", .{why}));
    }
    if (reason == .cancelled) {
        return refused(c, a, &cx, id, cx.fail(.capacity, "music generation was cancelled", .{}));
    }

    const encoded = encodeStereo(a, pcm.items, cap.sample_rate, plan.format) catch {
        return refused(c, a, &cx, id, cx.fail(.server, "failed to encode stereo audio", .{}));
    };
    sendAudio(c, encoded, plan.format, plan.seed, &result);
    log.line(
        "music frames={d} dur={d:.2}s lm={d:.2}s dit={d:.2}s dec={d:.2}s total={d:.2}s",
        .{ result.music_frames, result.duration_seconds, result.lm_seconds, result.dit_seconds, result.decoder_seconds, clock.seconds(clock.nowNs(srv.io) - received) },
    );
}

fn prepare(cx: *Cx, cap: api.MusicInfo, raw: Value) errors.Refused!Plan {
    if (raw != .object) return cx.refuse("request body must be a JSON object");
    const cap_str = raw.strField("caption") orelse raw.strField("prompt") orelse return cx.refuse("caption or prompt must be a non-empty string");
    const trimmed = std.mem.trim(u8, cap_str, " \t\r\n");
    if (trimmed.len == 0 or trimmed.len > max_caption_bytes) return cx.refuse("caption must be 1..8192 bytes");
    if (!std.unicode.utf8ValidateSlice(trimmed)) return cx.refuse("caption must be valid UTF-8");

    var plan: Plan = .{
        .caption = trimmed,
        .steps = cap.default_steps,
        .loop_depth = cap.default_loop_depth,
        .use_drafter = cap.has_drafter,
    };
    if (raw.strField("lyrics")) |l| {
        if (l.len > max_lyrics_bytes or !std.unicode.utf8ValidateSlice(l)) return cx.refuse("lyrics must be valid UTF-8 under 32 KiB");
        plan.lyrics = l;
    }
    if (raw.field("duration") orelse raw.field("duration_s")) |v| if (v != .null) {
        const d = v.float64() orelse return cx.refuse("duration must be a number in seconds");
        if (!std.math.isFinite(d) or d <= 0 or d > @as(f64, @floatFromInt(cap.max_duration_s))) {
            return cx.refuse("duration out of range");
        }
        plan.duration = d;
    };
    if (raw.field("bpm")) |v| if (v != .null) {
        plan.bpm = switch (v) {
            .string => |s| s,
            .int => |s| s,
            .float => |f| try std.fmt.allocPrint(cx.a, "{d}", .{@as(i64, @intFromFloat(@round(f)))}),
            else => return cx.refuse("bpm must be a number or string"),
        };
    };
    if (raw.strField("keyscale")) |ks| plan.keyscale = ks;
    if (raw.strField("timesignature")) |ts| plan.timesignature = ts;
    if (raw.strField("score")) |sc| plan.score = sc;
    if (raw.field("abc") orelse raw.field("use_abc")) |v| {
        if (v != .bool) return cx.refuse("abc must be a boolean");
        plan.use_abc = v.bool;
    }
    if (raw.field("streaming")) |v| {
        if (v != .bool) return cx.refuse("streaming must be a boolean");
        plan.streaming = v.bool;
    }
    if (raw.field("draft") orelse raw.field("use_drafter")) |v| {
        if (v != .bool) return cx.refuse("draft must be a boolean");
        plan.use_drafter = v.bool;
    }
    if (raw.field("seed")) |v| if (v != .null) {
        const s = v.int64() orelse return cx.refuse("seed must be an integer");
        if (s < 0) return cx.refuse("seed must be non-negative");
        plan.seed = @intCast(s);
    };
    if (raw.field("steps")) |v| if (v != .null) {
        const n = v.int64() orelse return cx.refuse("steps must be an integer");
        if (n < 1 or n > 100) return cx.refuse("steps must be between 1 and 100");
        plan.steps = @intCast(n);
    };
    if (raw.field("loop_depth")) |v| if (v != .null) {
        const n = v.int64() orelse return cx.refuse("loop_depth must be 1, 2, or 3");
        if (n < 1 or n > 3) return cx.refuse("loop_depth must be 1, 2, or 3");
        plan.loop_depth = @intCast(n);
    };
    if (raw.strField("sampler")) |s| {
        if (std.mem.eql(u8, s, "ab3")) {
            plan.sampler = .ab3;
        } else if (std.mem.eql(u8, s, "euler")) {
            plan.sampler = .euler;
        } else {
            return cx.refuse("sampler must be ab3 or euler");
        }
    }
    if (raw.strField("response_format")) |f| {
        if (std.mem.eql(u8, f, "wav")) {
            plan.format = .wav;
        } else if (std.mem.eql(u8, f, "wav24")) {
            plan.format = .wav24;
        } else if (std.mem.eql(u8, f, "wav32f")) {
            plan.format = .wav32f;
        } else if (std.mem.eql(u8, f, "pcm")) {
            plan.format = .pcm;
        } else {
            return cx.refuse("response_format must be wav, wav24, wav32f, or pcm");
        }
    }
    return plan;
}

/// Encodes interleaved stereo FP32 PCM `[samples * 2]` into WAV (16/24/32f) or raw 16-bit PCM.
pub fn encodeStereo(a: Allocator, stereo: []const f32, rate: u32, format: audio_out.Format) ![]u8 {
    for (stereo) |x| if (!std.math.isFinite(x)) return error.NonFinite;
    const width: usize = switch (format) {
        .wav, .pcm => 2,
        .wav24 => 3,
        .wav32f => 4,
        else => return error.UnsupportedFormat,
    };
    const bytes = std.math.mul(usize, stereo.len, width) catch return error.TooLarge;
    if (bytes > std.math.maxInt(u32) - 36) return error.TooLarge;
    const head: usize = if (format == .pcm) 0 else 44;
    const out = try a.alloc(u8, head + bytes);
    if (head > 0) out[0..44].* = audio_out.wavHeader(rate, 2, @intCast(8 * width), format == .wav32f, @intCast(bytes));
    var at = head;
    for (stereo) |x| {
        switch (format) {
            .wav, .pcm => std.mem.writeInt(i16, out[at..][0..2], audio_out.quantize16(x), .little),
            .wav24 => std.mem.writeInt(i24, out[at..][0..3], audio_out.quantize24(x), .little),
            .wav32f => std.mem.writeInt(u32, out[at..][0..4], @bitCast(x), .little),
            else => unreachable,
        }
        at += width;
    }
    return out;
}

fn sendAudio(c: *Conn, body: []const u8, format: audio_out.Format, seed: u64, res: *const api.MusicResult) void {
    c.startResponse(200, null) catch return;
    c.addHeader("Content-Type", format.contentType()) catch return;
    var buf: [64]u8 = undefined;
    c.addHeader("Content-Length", std.fmt.bufPrint(&buf, "{d}", .{body.len}) catch return) catch return;
    c.addHeader("X-AceMusic-Seed", std.fmt.bufPrint(&buf, "{d}", .{seed}) catch return) catch return;
    c.addHeader("X-AceMusic-Frames", std.fmt.bufPrint(&buf, "{d}", .{res.music_frames}) catch return) catch return;
    c.addHeader("X-AceMusic-Duration", std.fmt.bufPrint(&buf, "{d:.2}", .{res.duration_seconds}) catch return) catch return;
    c.addHeader("X-AceMusic-Timing", std.fmt.bufPrint(&buf, "{d:.1}s / {d:.1}s / {d:.1}s", .{ res.lm_seconds, res.dit_seconds, res.decoder_seconds }) catch return) catch return;
    if (res.bpm_len > 0) c.addHeader("X-AceMusic-Bpm", res.bpmSlice()) catch return;
    if (res.keyscale_len > 0) c.addHeader("X-AceMusic-Keyscale", res.keyscaleSlice()) catch return;
    c.finish(body) catch {};
}

fn refused(c: *Conn, a: Allocator, cx: *Cx, id: []const u8, _: errors.Refused) void {
    log.refusedLine(id, cx.message);
    const err = openai.errorBody(a, cx, null) catch return;
    const wrapped = openai.wrapError(a, err) catch return;
    if (cx.kind == .capacity) return routes.sendDraining(c, json.stringify(a, wrapped, .{}) catch return);
    routes.sendValue(c, a, cx.status(), wrapped);
}
