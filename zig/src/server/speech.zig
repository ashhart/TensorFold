//! POST /v1/audio/speech: WAV, raw PCM or FLAC whole, or raw PCM chunks with stream; only complete synthesis is audio.
const std = @import("std");
const streaming = @import("speech_stream.zig");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const pyrepr = @import("pyrepr.zig");
const reply_text = @import("reply_text.zig");
const drama_prompt = @import("drama_prompt.zig");
const speech_sampling = @import("speech_sampling.zig");
const speech_redraw = @import("speech_redraw.zig");
const speech_register = @import("speech_register_log.zig");
const audio_out = @import("audio_out.zig");
const tempo = @import("speech_tempo.zig");
const drama_cfg = @import("drama_cfg.zig");
const ids = @import("ids.zig");
const log = @import("log.zig");
const clock = @import("clock.zig");
const wait = @import("wait_reason.zig");
const Mailbox = @import("mailbox.zig").Mailbox;
const gpu_turn = @import("gpu_turn.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// ``MAX_SPEECH_INPUT_CHARS``: the most characters (code points) one input may hold.
pub const max_input_chars = 4096;

/// The request fields served: the OpenAI ones (``speaker`` is ``voice``'s alias); ``stream*`` are checked apart.
const served_fields = [_][]const u8{ "model", "input", "voice", "speaker", "response_format" };

/// A voice as codes the caller encoded: frames of ten codec codes, a ZONOS3 reference prefix in place of `voice`.
const zonos_codes = "speaker_reference_codes";
/// A voice as a clip: a WAV file in base64, which a ZONOS3 engine encodes; other models refuse it.
const zonos_clip = "ref_audio";
/// ZONOS3's text normalization: the grammar's language (en_us when absent) and whether to run it.
const zonos_language = "language";
const zonos_normalize = "text_normalization";

/// The rest of the speech protocol's fields: synthesis modifiers and references this route does not honor.
const modifier_fields = [_][]const u8{ "task_type", "language", "instructions", "ref_audio", "ref_text", "references", "x_vector_only_mode", "stream_codec_output", "suppress_bootstrap_silence", "token_count", "duration_tokens", "initial_codec_chunk_frames", "max_new_tokens", "repetition_penalty", "stage_params" };

pub const Format = audio_out.Format;

/// `rate` and `channels` are the reply's: the model's own rate and mono unless the request asked otherwise.
pub const Plan = struct { input: []const u8, prompt: []const u32, frames: ?[]const [11]i32 = null, speaker: []const f32 = &.{}, reference_audio: []const f32 = &.{}, refs: []const @import("drama_prompt").Reference = &.{}, reference_rows: u32 = 0, sampling: speech_sampling.Options, format: Format, stream: bool, rate: u32 = 0, channels: u8 = 1, speed: f64 = 1, budget_s: ?f64 = null };

/// One whole take: its audio, why it ended, and whether it ended in a mid-utterance silence.
const Take = struct { pcm: []f32, reason: api.Reason, silence_mid: bool = false, trip: bool = false, jump: ?f64 = null };

const Metadata = @import("speech_metadata.zig").Metadata;

pub fn post(srv: *Server, c: *Conn, a: Allocator) !void {
    const sp = srv.info.speech orelse {
        // dropped, so it cannot reach the next request on this connection
        _ = try http_body.read(c, a, http_body.limit);
        return routes.unknown(c, a);
    };
    var cx: Cx = .{ .a = a };
    const id = try ids.make(a, "speech-", 32);
    c.id = id;
    const received = clock.nowNs(srv.io);
    var metadata: Metadata = .{ .enabled = srv.config.redraw.count() > 0, .register_on = srv.config.redraw.register.on() };
    const raw = http_body.readJson(c, &cx) catch |e| return refuse(c, &cx, id, metadata, e);
    var plan = prepare(srv, &cx, sp, raw) catch |e| return refuse(c, &cx, id, metadata, e);
    metadata.cfg_gamma = if (srv.config.cfg) |options| drama_cfg.gamma(options, c.header("X-Cfg-Gamma")) orelse
        return fail(c, &cx, id, metadata, .request, "X-Cfg-Gamma must be a number from 1 (unguided) to 5") else null;
    // only chunked framing tells a client that a stream which ends early is incomplete
    if (plan.stream and !std.mem.eql(u8, c.version, "HTTP/1.1")) return fail(c, &cx, id, metadata, .request, "stream=true requires HTTP/1.1");
    if (srv.config.redraw.count() > 0 or srv.config.redraw.register.on())
        plan.budget_s = speech_redraw.budget(srv.config.redraw.budget_s, c.header("X-Deadline-S")) catch
            return fail(c, &cx, id, metadata, .request, "X-Deadline-S must be a positive number of seconds");
    synthesize(srv, c, &cx, id, sp, plan, received, &metadata);
}

fn listed(names: []const []const u8, key: []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, name, key)) return true;
    return false;
}

const Takes = struct { inline_voices: bool = false, zonos: bool = false };

/// Refuses what this route would drop: unknown fields, set modifiers, non-strings, a bad ``stream``/``stream_format``.
fn checkFields(cx: *Cx, body: Value, takes: Takes) errors.Refused!void {
    for (body.object.keys(), body.object.values()) |key, value| {
        if (listed(&served_fields, key)) {
            if (value == .object and takes.inline_voices and std.mem.eql(u8, key, "voice")) continue; // an attested voice object
            if (value != .string) return cx.fail(.request, "{s} must be a string", .{key});
        } else if (std.mem.eql(u8, key, "stream")) {
            if (value != .bool and value != .null) return cx.refuse("stream must be a boolean");
        } else if (std.mem.eql(u8, key, "stream_format")) {
            if (value == .null or (value == .string and std.mem.eql(u8, value.string, "audio"))) continue;
            if (value == .string and std.mem.eql(u8, value.string, "sse")) return cx.refuse("stream_format sse is not supported by this model");
            return cx.refuse("stream_format must be one of: audio, sse");
        } else if (std.mem.eql(u8, key, "sample_rate") or std.mem.eql(u8, key, "channels")) {
            continue; // checked with the format and stream in prepare
        } else if (std.mem.eql(u8, key, "speed")) {
            continue; // checked with the flag and stream in prepare
        } else if (speech_sampling.isField(key) or (takes.zonos and (std.mem.eql(u8, key, zonos_codes) or std.mem.eql(u8, key, zonos_clip)))) {
            continue; // validated together before building the prompt
        } else if (takes.zonos and std.mem.eql(u8, key, zonos_language)) {
            if (value != .string and value != .null) return cx.refuse("language must be a string");
        } else if (takes.zonos and std.mem.eql(u8, key, zonos_normalize)) {
            if (value != .bool and value != .null) return cx.refuse("text_normalization must be a boolean");
        } else if (listed(&modifier_fields, key)) {
            if (value != .null) return cx.fail(.request, "{s} is not supported by this model", .{key});
        } else return cx.fail(.request, "unknown speech request field: {s}", .{key});
    }
}

/// ``response_format.strip().lower()``: WAV (16, 24-bit or float), raw PCM, FLAC, or MP3, Opus, AAC if a library loads.
fn responseFormat(cx: *Cx, value: []const u8) errors.Refused!Format {
    const name = reply_text.pyStrip(value);
    for (std.enums.values(Format)) |f| if (std.ascii.eqlIgnoreCase(name, @tagName(f))) return if (audio_out.unavailable(f, cx.a)) |why| cx.refuse(why) else f;
    return cx.refuse("response_format must be one of: aac, flac, mp3, opus, pcm, wav, wav24, wav32f");
}

/// ``sample_rate`` (one of audio_out.rates) and ``channels`` (1 or 2); a stream or lossy reply: the model's rate, mono.
pub fn output(cx: *Cx, raw: Value, sp: api.SpeechInfo, stream: bool, format: Format) errors.Refused!struct { u32, u8 } {
    var rate = sp.sample_rate;
    if (raw.get("sample_rate")) |value| if (value != .null) {
        const asked = value.int64() orelse 0;
        rate = for (audio_out.rates) |r| {
            if (asked == r) break r;
        } else return cx.refuse("sample_rate must be one of: " ++ rate_list);
    };
    var channels: u8 = 1;
    if (raw.get("channels")) |value| if (value != .null) {
        const asked = value.int64() orelse 0;
        if (asked != 1 and asked != 2) return cx.refuse("channels must be 1 or 2");
        channels = @intCast(asked);
    };
    if ((stream or format.lossy() != null) and (rate != sp.sample_rate or channels != 1)) return cx.refuse(if (stream) "stream=true requires the model's sample_rate and channels 1" else "response_format mp3, opus and aac take the model's sample_rate and channels 1");
    return .{ rate, channels };
}

const rate_list = list: {
    var text: []const u8 = "";
    for (audio_out.rates, 0..) |r, i| text = text ++ (if (i == 0) "" else ", ") ++ std.fmt.comptimePrint("{d}", .{r});
    break :list text;
};

/// Every check that can refuse the request, then its prompt ids, before anything reaches the engine.
fn prepare(srv: *Server, cx: *Cx, sp: api.SpeechInfo, raw: Value) errors.Refused!Plan {
    if (raw != .object) return cx.refuse("speech request body must be a JSON object");
    try checkFields(cx, raw, .{ .inline_voices = srv.config.voice.inline_voices, .zonos = srv.zonos != null });
    const zonos = @import("zonos_speech.zig");
    const sampling = if (srv.zonos != null) try speech_sampling.parseFrom(cx, raw, .{ .temperature = zonos.temperature, .top_p = zonos.top_p, .top_k = zonos.top_k }, zonos.max_top_k) else try speech_sampling.parse(cx, raw);
    const model = raw.strField("model") orelse return cx.fail(.request, "model is required: send {s}", .{srv.config.served_name});
    if (!listed(srv.config.model_ids, model))
        return cx.fail(.request, "model {s} is not served here: send {s}", .{ try pyrepr.repr(cx.a, .{ .string = model }), srv.config.served_name });
    const input = try @import("drama_allow.zig").filter(cx.a, srv.config.allowed_controls, raw.strField("input") orelse return cx.refuse("input must be a non-empty string"));
    if (!std.unicode.utf8ValidateSlice(input)) return cx.refuse("input must be valid UTF-8 text");
    if (reply_text.pyStrip(input).len == 0) return cx.refuse("input must be a non-empty string");
    if ((std.unicode.utf8CountCodepoints(input) catch unreachable) > max_input_chars)
        return cx.fail(.request, "input must be at most {d} characters", .{max_input_chars});
    const format = try responseFormat(cx, raw.strField("response_format") orelse "wav");
    const stream = if (raw.get("stream")) |s| s == .bool and s.bool else false;
    if (stream and format != .pcm) return cx.refuse("stream=true requires response_format='pcm'");
    const speed = try speedOf(srv, cx, raw.get("speed") orelse .null, stream);
    const voice = raw.strField("voice") orelse raw.strField("speaker") orelse "default";
    const codes = raw.field(zonos_codes);
    const clip = raw.field(zonos_clip);
    if (srv.zonos) |state| {
        const normalize: ?bool = if (raw.get(zonos_normalize)) |v| (if (v == .bool) v.bool else null) else null;
        const made = try zonos.plan(state, cx, srv.text, sp, input, voice, codes, clip, raw.strField(zonos_language), normalize);
        const rate, const channels = try output(cx, raw, sp, stream, format);
        return .{ .input = input, .prompt = made.prompt, .frames = made.frames, .reference_audio = made.reference_audio, .sampling = sampling, .format = format, .stream = stream, .rate = rate, .channels = channels, .speed = speed };
    }
    const refs = try voiceRefs(srv, cx, raw);
    const rate, const channels = try output(cx, raw, sp, stream, format);
    if (try @import("drama_voice.zig").requestPrompt(cx, srv.text, sp, input, refs)) |made| return .{ .input = input, .prompt = made.prompt, .frames = made.frames, .refs = refs, .reference_rows = made.reference_rows, .sampling = sampling, .format = format, .stream = stream, .rate = rate, .channels = channels, .speed = speed };
    const prompt = try promptOf(srv, cx, sp, input);
    return .{ .input = input, .prompt = prompt, .sampling = sampling, .format = format, .stream = stream, .rate = rate, .channels = channels, .speed = speed };
}

/// The request's references: an attested inline voice under --request-voices, else the named catalog voice's, copied.
fn voiceRefs(srv: *Server, cx: *Cx, raw: Value) errors.Refused![]const @import("drama_prompt").Reference {
    if (raw.get("voice")) |value| if (value == .object) {
        if (raw.get("speaker") != null) return cx.refuse("an inline voice object takes no speaker");
        return @import("drama_voice.zig").parseDoc(cx.a, value) catch |e| switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.MissingAttestation => cx.refuse("an inline voice needs source.kind synthetic, self or consented and a source.note"),
            else => cx.refuse("an inline voice is a drama3-http-voice/1 object with 1 to 4 references"),
        };
    };
    const voice = raw.strField("voice") orelse raw.strField("speaker") orelse "default";
    return srv.voices.select(cx.a, srv.config.voice.default, voice) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        const name = try pyrepr.repr(cx.a, .{ .string = voice });
        if (srv.config.voice.dir != null or srv.config.voice.manage)
            return cx.fail(.request, drama_prompt.error_prefix ++ " unknown voice {s}; see /v1/voices", .{name});
        return cx.fail(.request, drama_prompt.error_prefix ++ " unknown voice {s}; only the default voice is supported", .{name});
    };
}

/// ``speed``: absent, null or 1 leaves the take as synthesized; 0.25 to 4 needs --speech-speed and a whole reply.
fn speedOf(srv: *Server, cx: *Cx, value: Value, stream: bool) errors.Refused!f64 {
    if (value == .null) return 1;
    const speed = if (value == .int or value == .float) value.float64() orelse 0 else 0;
    if (!(speed >= tempo.min_speed and speed <= tempo.max_speed)) return cx.refuse("speed must be a number from 0.25 to 4");
    if (speed == 1) return 1;
    if (!srv.config.speech.speed) return cx.refuse("speed other than 1 needs the server's --speech-speed flag");
    if (stream) return cx.refuse("stream=true requires speed 1");
    return speed;
}

/// The prompt ids of a valid UTF-8 input, refused when it cannot be spoken or is too long.
fn promptOf(srv: *Server, cx: *Cx, sp: api.SpeechInfo, input: []const u8) errors.Refused![]const u32 {
    if (try drama_prompt.problem(cx.a, input)) |message| return cx.refuse(message);
    const counted = drama_prompt.encodeCounted(cx.a, srv.text, input) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Template => cx.other("the tokenizer cannot encode this prompt"),
    };
    try @import("drama_admission.zig").check(cx, counted.text_tokens, &.{}, counted.ids.len, sp.max_prompt_tokens);
    return counted.ids;
}

/// A synthesis' output lane and its GPU turn (renders on this GPU pause while it is held).
pub const Lane = struct { released: bool = false, turn: ?std.Io.File = null };

/// Errors, final replies and completed streams release the lane before client writes: a slow client blocks no one.
pub fn releaseLane(srv: *Server, lane: *Lane) void {
    if (lane.released) return;
    lane.released = true;
    gpu_turn.done(srv.io, lane.turn);
    _ = srv.speech_inflight.fetchSub(1, .acq_rel);
}

/// One synthesis: submit, then send the whole audio after the finished event, or stream it as the engine publishes it.
fn synthesize(srv: *Server, c: *Conn, cx: *Cx, id: []const u8, sp: api.SpeechInfo, plan: Plan, received: i96, metadata: *Metadata) void {
    var held = srv.speech_inflight.load(.acquire);
    while (true) {
        if (held >= @max(1, srv.info.lanes)) {
            srv.load.refused(.engine_busy);
            cx.code = wait.engine_busy;
            return fail(c, cx, id, metadata.*, .capacity, "speech output capacity is full");
        }
        if (srv.speech_inflight.cmpxchgWeak(held, held + 1, .acq_rel, .acquire)) |now| held = now else break;
    }
    // a render or benchmark on this GPU pauses at its next short command buffer until this voice's engine work ends
    var lane: Lane = .{ .turn = gpu_turn.speak(srv.io, srv.config.speech_lock) };
    defer releaseLane(srv, &lane);
    const pcm_len = std.math.mul(usize, sp.max_frames, sp.frame_length) catch 0;
    if (pcm_len == 0 or sp.sample_rate == 0 or sp.sample_rate > std.math.maxInt(u32) / 2) {
        releaseLane(srv, &lane);
        return fail(c, cx, id, metadata.*, .server, "the engine advertises no usable speech output");
    }
    const pcm = srv.gpa.alloc(f32, pcm_len) catch {
        releaseLane(srv, &lane);
        return fail(c, cx, id, metadata.*, .server, "out of memory");
    };
    defer srv.gpa.free(pcm);
    var result: api.SpeechResult = .{};
    const frames = plan.frames orelse drama_prompt.rows(cx.a, plan.prompt) catch |e| {
        releaseLane(srv, &lane);
        return switch (e) {
            error.OutOfMemory => fail(c, cx, id, metadata.*, .server, "out of memory"),
            error.InvalidToken => fail(c, cx, id, metadata.*, .request, "invalid speech token"),
        };
    };
    const guided = drama_cfg.guide(cx.a, srv.text, srv.config.cfg, metadata.cfg_gamma orelse 1, plan.input, plan.refs.len > 0) catch {
        releaseLane(srv, &lane);
        return fail(c, cx, id, metadata.*, .server, "the tokenizer cannot encode the unconditional prompt");
    };
    const request: api.SpeechRequest = .{
        .prompt = plan.prompt,
        .frames = frames,
        .pcm = pcm,
        .result = &result,
        .seed = plan.sampling.seedFor(plan.prompt, srv.config.seed_salt, 0),
        .max_frames = sp.max_frames,
        .temperature = plan.sampling.temperature,
        .top_p = plan.sampling.top_p,
        .top_k = plan.sampling.top_k,
        .stream = plan.stream,
        .reference_rows = plan.reference_rows,
        .unconditioned = guided.rows,
        .cfg_gamma = guided.gamma,
        .speaker = plan.speaker,
        .reference_audio = plan.reference_audio,
    };
    var box: Mailbox = .{ .io = srv.io, .gpa = srv.gpa };
    defer box.deinit();
    const engine_id = srv.next_id.fetchAdd(1, .monotonic);
    if (srv.keepalive) |k| k.begin();
    defer if (srv.keepalive) |k| k.end();
    const started = clock.nowNs(srv.io);
    srv.engine.submitSpeech(engine_id, &request, .{ .ctx = &box, .event = Mailbox.onEvent }) catch |e| {
        releaseLane(srv, &lane);
        return switch (e) {
            error.Busy => blk: {
                srv.load.refused(.engine_busy);
                cx.code = wait.engine_busy;
                break :blk fail(c, cx, id, metadata.*, .capacity, "the engine is busy; retry shortly");
            },
            error.Closed => fail(c, cx, id, metadata.*, .other, "the scheduler is closed"),
            error.InvalidRequest => blk: {
                srv.load.refused(.invalid_request);
                break :blk fail(c, cx, id, metadata.*, .request, "the engine refused this speech request's prompt, frame limit or sampling");
            },
            error.Unsupported => fail(c, cx, id, metadata.*, .request, "this model does not support speech synthesis"),
        };
    };
    // The engine holds request, prompt, pcm and result until finished; no path below returns before that.
    if (plan.stream) return streaming.streamReply(srv, c, cx, id, sp, plan, received, &box, engine_id, pcm, &result, metadata.*, &lane);
    if (streaming.settle(srv, c, &box, engine_id, null) == null) return streaming.left(srv, c, id, plan.prompt.len, received);
    if (streaming.why(&box, result.samples, pcm.len)) |message| {
        releaseLane(srv, &lane);
        return fail(c, cx, id, metadata.*, .server, message);
    }
    const take: Take = .{ .pcm = pcm[0..result.samples], .reason = box.reason, .silence_mid = result.silence_mid };
    var spare: []f32 = &.{};
    defer srv.gpa.free(spare);
    const sent = redraw(srv, c, cx, id, sp, plan, received, request, started, take, &spare, metadata) orelse return;
    releaseLane(srv, &lane);
    reply(srv, c, cx, id, sp, plan, received, sent, metadata.*);
}

fn redraw(srv: *Server, c: *Conn, cx: *Cx, id: []const u8, sp: api.SpeechInfo, plan: Plan, received: i96, first: api.SpeechRequest, started: i96, drawn: Take, spare: *[]f32, metadata: *Metadata) ?Take {
    const policy = srv.config.redraw;
    var next = first;
    var input = plan.input;
    var take = drawn;
    var held: ?Take = null;
    var start = started;
    var k: usize = 1;
    while (true) : (k += 1) {
        take.trip = policy.count() > 0 and policy.trips(take.reason, take.pcm.len, sp.sample_rate, input);
        const fallback = keep(take, held, srv.config.silence_guard);
        if (take.trip) {
            if (metadata.redraws == policy.count()) break;
            if (metadata.redraws == 0) if (policy.controls) |controls| {
                input = @import("speech_plain.zig").filter(cx.a, controls, plan.input) catch return unused(id, k, fallback, "out of memory");
                if (input.ptr != plan.input.ptr) {
                    const made = @import("drama_voice.zig").requestPrompt(cx, srv.text, sp, input, plan.refs) catch |e| return unused(id, k, fallback, if (e == error.OutOfMemory) "out of memory" else cx.message);
                    if (made) |voice| {
                        next.prompt = voice.prompt;
                        next.frames = voice.frames;
                        next.reference_rows = voice.reference_rows;
                    } else {
                        next.prompt = promptOf(srv, cx, sp, input) catch |e| return unused(id, k, fallback, if (e == error.OutOfMemory) "out of memory" else cx.message);
                        next.frames = drama_prompt.rows(cx.a, next.prompt) catch |e| return unused(id, k, fallback, @errorName(e));
                    }
                    const guided = drama_cfg.guide(cx.a, srv.text, srv.config.cfg, metadata.cfg_gamma orelse 1, input, plan.refs.len > 0) catch
                        return unused(id, k, fallback, "the tokenizer cannot encode the unconditional prompt");
                    next.unconditioned = guided.rows;
                    next.cfg_gamma = guided.gamma;
                }
            };
        } else {
            if (!policy.register.on()) break;
            take.jump = speech_register.jump(cx.a, id, take.pcm, sp.sample_rate, policy.register);
            if ((take.jump orelse 0) == 0) break;
            metadata.register_tripped = true;
            log.line("speech {f} register jump={d:.2}st", .{ log.Safe{ .text = id }, take.jump.? });
            if (metadata.register_redrawn) break;
            held = take;
        }
        const now = clock.nowNs(srv.io);
        if (!speech_redraw.fits(plan.budget_s, received, start, now)) return unused(id, k, fallback, "t + d exceeds the budget");
        const start_by = if (plan.budget_s) |s| s - clock.seconds(now - start) else null;
        start = now;
        if (spare.len == 0) spare.* = srv.gpa.alloc(f32, first.pcm.len) catch return unused(id, k, fallback, "out of memory");
        var result: api.SpeechResult = .{};
        // Once register holds a take, subsequent silence retries must never overwrite it.
        const preserved = if (held) |h| h.pcm.ptr else take.pcm.ptr;
        next.pcm = if (preserved == first.pcm.ptr) spare.* else first.pcm;
        next.result = &result;
        next.seed = plan.sampling.seedFor(next.prompt, srv.config.seed_salt, k);
        var box: Mailbox = .{ .io = srv.io, .gpa = srv.gpa };
        defer box.deinit();
        const engine_id = srv.next_id.fetchAdd(1, .monotonic);
        submitRedraw(srv, c, engine_id, &next, &box, received, start_by) catch |e| return unused(id, k, fallback, @errorName(e));
        if (take.trip) metadata.redraws += 1 else metadata.register_redrawn = true;
        if (streaming.settle(srv, c, &box, engine_id, null) == null) {
            streaming.left(srv, c, id, plan.prompt.len, received);
            return null;
        }
        if (streaming.why(&box, result.samples, next.pcm.len)) |message| return unused(id, k, fallback, message);
        take = .{ .pcm = next.pcm[0..result.samples], .reason = box.reason, .silence_mid = result.silence_mid };
        log.line("speech {f} redraw {d} finish={s}", .{ log.Safe{ .text = id }, k, @tagName(take.reason) });
    }
    const sent = keep(take, held, srv.config.silence_guard);
    if (held != null and sent.pcm.ptr == held.?.pcm.ptr)
        return unused(id, k - 1, sent, if (take.jump == null) "unmeasured" else "it ends worse or jumps no less");
    return sent;
}

fn keep(later: Take, held: ?Take, guard: bool) Take {
    const first = held orelse return later;
    if (later.pcm.ptr == first.pcm.ptr) return first;
    const better = !later.trip and later.reason != .silence and
        (if (later.jump) |value| value < first.jump.? else guard);
    return if (better) later else first;
}

fn submitRedraw(srv: *Server, c: *Conn, id: api.Id, request: *const api.SpeechRequest, box: *Mailbox, received: i96, start_by: ?f64) api.SpeechSubmitError!void {
    while (true) {
        if (start_by) |by| if (clock.seconds(clock.nowNs(srv.io) - received) > by) return error.Busy;
        srv.engine.submitSpeech(id, request, .{ .ctx = box, .event = Mailbox.onEvent }) catch |e| {
            if (e != error.Busy or start_by == null or c.peerGone()) return e;
            std.Io.sleep(srv.io, .fromMilliseconds(20), .awake) catch {};
            continue;
        };
        return;
    }
}

/// Logs why redraw `k` gave no take; `take` stays the reply.
fn unused(id: []const u8, k: usize, take: Take, why_not: []const u8) Take {
    log.line("speech {f} redraw {d} not used: {s}", .{ log.Safe{ .text = id }, k, why_not });
    return take;
}

/// Sends a whole take under its finish reason: WAV or PCM at the model's rate in place, any other output encoded.
fn reply(srv: *Server, c: *Conn, cx: *Cx, id: []const u8, sp: api.SpeechInfo, plan: Plan, received: i96, take: Take, metadata: Metadata) void {
    const pcm = if (plan.speed == 1) take.pcm else tempo.stretch(srv.gpa, take.pcm, sp.sample_rate, plan.speed) catch |e| return fail(c, cx, id, metadata, .server, if (e == error.OutOfMemory) "out of memory" else "the synthesized audio has non-finite samples");
    defer if (plan.speed != 1) srv.gpa.free(pcm);
    const in_place = (plan.format == .wav or plan.format == .pcm) and plan.rate == sp.sample_rate and plan.channels == 1;
    var encoded: []u8 = &.{};
    defer srv.gpa.free(encoded);
    if (!in_place) encoded = audio_out.encode(srv.gpa, pcm, sp.sample_rate, plan.rate, plan.channels, plan.format) catch |e|
        return fail(c, cx, id, metadata, .server, switch (e) {
            error.NonFinite => "the synthesized audio has non-finite samples",
            error.TooLarge => "the synthesized audio is too long for one reply",
            error.OutOfMemory => "out of memory",
            error.EncodeFailed => "the audio could not be encoded in the requested format",
        });
    const data = if (!in_place) encoded else quantizeInPlace(pcm) catch return fail(c, cx, id, metadata, .server, "the synthesized audio has non-finite samples");
    if (data.len > std.math.maxInt(u32) - 36) return fail(c, cx, id, metadata, .server, "the synthesized audio is too long for one reply");
    const header = if (in_place and plan.format == .wav) wavHeader(sp.sample_rate, @intCast(data.len)) else null;
    sendAudio(c, plan.format, plan.rate, header, data, take.reason, if (srv.config.silence_mid) @intFromBool(take.silence_mid) else null, metadata) catch {
        c.close = true; // a head already started or a client gone: nothing more can be sent on this connection
        return;
    };
    log.line("speech {f} prompt={d} samples={d} format={s} finish={s} seconds={d:.2}", .{ log.Safe{ .text = id }, plan.prompt.len, pcm.len, @tagName(plan.format), @tagName(take.reason), clock.seconds(clock.nowNs(srv.io) - received) });
}

fn refuse(c: *Conn, cx: *Cx, id: []const u8, metadata: Metadata, e: errors.Refused) void {
    if (e == error.OutOfMemory) {
        cx.kind = .server;
        cx.message = "out of memory";
    }
    send(c, cx, id, metadata);
}

pub fn fail(c: *Conn, cx: *Cx, id: []const u8, metadata: Metadata, kind: errors.Kind, message: []const u8) void {
    cx.kind = kind;
    cx.message = message;
    send(c, cx, id, metadata);
}

/// OpenAI's error object, logged first: the access line shows only the status.
fn send(c: *Conn, cx: *Cx, id: []const u8, metadata: Metadata) void {
    log.refusedLine(id, cx.message);
    const body = openai.errorBody(cx.a, cx, null) catch return;
    const text = json.stringify(cx.a, openai.wrapError(cx.a, body) catch return, .{}) catch return;
    c.startResponse(cx.status(), null) catch return;
    c.addHeader("Content-Type", "application/json") catch return;
    var len: [24]u8 = undefined;
    c.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{text.len}) catch unreachable) catch return;
    metadata.add(c) catch return;
    if (c.close) c.addHeader("Connection", "close") catch return;
    c.finish(text) catch {
        c.close = true;
    };
}

/// The head, then the WAV header and the samples where they lie: the audio is never copied to prepend a header.
fn sendAudio(c: *Conn, format: Format, rate: u32, header: ?[wav_header_len]u8, data: []const u8, reason: api.Reason, silence_mid: ?u8, metadata: Metadata) error{ Closed, OutOfMemory }!void {
    const header_len: usize = if (header != null) wav_header_len else 0;
    try c.startResponse(200, null);
    try c.addHeader("Content-Type", format.contentType());
    var len: [24]u8 = undefined;
    try c.addHeader("Content-Length", std.fmt.bufPrint(&len, "{d}", .{header_len + data.len}) catch unreachable);
    if (format == .pcm) try c.addHeader("X-Audio-Sample-Rate", std.fmt.bufPrint(&len, "{d}", .{rate}) catch unreachable);
    try c.addHeader("X-Finish-Reason", @tagName(reason));
    if (silence_mid) |trips| {
        var count: [3]u8 = undefined;
        try c.addHeader("X-Silence-Mid-Trips", std.fmt.bufPrint(&count, "{d}", .{trips}) catch unreachable);
    }
    try metadata.addWhole(c);
    if (c.close) try c.addHeader("Connection", "close");
    defer c.out.clearRetainingCapacity();
    @import("confidential_output.zig").flushAccess(c); // this head skips `finish`, which would write it
    if (!std.mem.eql(u8, c.version, "HTTP/0.9")) try c.out.appendSlice(c.gpa, "\r\n");
    if (header) |h| try c.out.appendSlice(c.gpa, &h);
    try c.writeAll(c.out.items);
    try c.writeAll(data);
    c.response_complete = true;
}

pub const wav_header_len = 44;

/// A canonical 44-byte RIFF/WAVE header for mono 16-bit PCM of ``data_bytes`` bytes.
pub fn wavHeader(sample_rate: u32, data_bytes: u32) [wav_header_len]u8 {
    return audio_out.wavHeader(sample_rate, 1, 16, false, data_bytes);
}

/// The reference's (clip(x, -1, 1) * 32767).astype(int16) as PCM16LE in place; each sample is read before written.
pub fn quantizeInPlace(pcm: []f32) error{NonFinite}![]u8 {
    const bytes = std.mem.sliceAsBytes(pcm);
    for (0..pcm.len) |i| {
        const x = pcm[i];
        if (!std.math.isFinite(x)) return error.NonFinite;
        const q: i16 = @intFromFloat(std.math.clamp(x, -1.0, 1.0) * 32767.0);
        std.mem.writeInt(i16, bytes[2 * i ..][0..2], q, .little);
    }
    return bytes[0 .. 2 * pcm.len];
}

test "fields: a ZONOS3 server takes a clip and reference codes, any other refuses both as before" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const body = (try json.parse(a, "{\"model\": \"m\", \"input\": \"hi\", \"ref_audio\": \"UklGRg==\", \"speaker_reference_codes\": [[1]]}")).ok;
    var cx: Cx = .{ .a = a };
    try checkFields(&cx, body, .{ .zonos = true });
    try std.testing.expectError(error.Refused, checkFields(&cx, body, .{}));
    try std.testing.expectEqualStrings("ref_audio is not supported by this model", cx.message);
    const codes = (try json.parse(a, "{\"model\": \"m\", \"input\": \"hi\", \"speaker_reference_codes\": [[1]]}")).ok;
    try std.testing.expectError(error.Refused, checkFields(&cx, codes, .{}));
    try std.testing.expectEqualStrings("unknown speech request field: speaker_reference_codes", cx.message);
}

test "fields: unknown ones are refused even when null, modifiers when set" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][2][]const u8{
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"voice\": \"default\", \"response_format\": \"wav\", \"speed\": null, \"references\": null}", "" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"stream_audio\": null}", "unknown speech request field: stream_audio" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"speed\": 1.0}", "" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"stream\": false, \"stream_format\": \"audio\"}", "" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"stream\": null, \"stream_format\": null}", "" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"stream\": \"yes\"}", "stream must be a boolean" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"stream_format\": \"sse\"}", "stream_format sse is not supported by this model" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"stream_format\": \"mp3\"}", "stream_format must be one of: audio, sse" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"ref_audio\": \"x.wav\"}", "ref_audio is not supported by this model" },
        .{ "{\"model\": \"m\", \"input\": 3}", "input must be a string" },
        .{ "{\"model\": null, \"input\": \"hi\"}", "model must be a string" },
        .{ "{\"model\": \"m\", \"input\": \"hi\", \"voice\": null}", "voice must be a string" },
    };
    for (cases) |case| {
        var cx: Cx = .{ .a = a };
        const body = (try json.parse(a, case[0])).ok;
        if (case[1].len == 0) {
            try checkFields(&cx, body, .{});
        } else {
            try std.testing.expectError(error.Refused, checkFields(&cx, body, .{}));
            try std.testing.expectEqualStrings(case[1], cx.message);
        }
    }
}

test "response_format names a WAV depth, PCM or FLAC, stripped and case-folded as Python does" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    try std.testing.expectEqual(Format.wav, try responseFormat(&cx, " WAV\n"));
    try std.testing.expectEqual(Format.pcm, try responseFormat(&cx, "\u{3000}Pcm\x1c"));
    try std.testing.expectEqual(Format.wav24, try responseFormat(&cx, "Wav24"));
    try std.testing.expectEqual(Format.wav32f, try responseFormat(&cx, " wav32f"));
    try std.testing.expectEqual(Format.flac, try responseFormat(&cx, "FLAC "));
    for ([_][]const u8{ "", "wave", "pcm16", "wav_24", "f32" }) |bad| {
        try std.testing.expectError(error.Refused, responseFormat(&cx, bad));
        try std.testing.expectEqualStrings("response_format must be one of: aac, flac, mp3, opus, pcm, wav, wav24, wav32f", cx.message);
    }
    try std.testing.expectError(error.Refused, responseFormat(&cx, " Ogg"));
    try std.testing.expectEqualStrings("response_format must be one of: aac, flac, mp3, opus, pcm, wav, wav24, wav32f", cx.message);
}

test "allowed controls filters before speech input validation" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var srv: Server = undefined;
    srv.config = .{ .served_name = "m", .model_ids = &.{"m"}, .allowed_controls = try @import("drama_allow.zig").parse("") };
    const sp: api.SpeechInfo = .{ .sample_rate = 44100, .frame_length = 2048, .max_frames = 1024, .max_prompt_tokens = 4096 };
    const long = try a.alloc(u8, max_input_chars + 1);
    @memset(long, 'x');
    const body = (try json.parse(a, try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"input\":\"[{s}]\"}}", .{long}))).ok;
    var cx: Cx = .{ .a = a };
    try std.testing.expectError(error.Refused, prepare(&srv, &cx, sp, body));
    try std.testing.expectEqualStrings("input must be at most 4096 characters", cx.message);
    const controls = (try json.parse(a, "{\"model\":\"m\",\"input\":\"[sighs]\"}")).ok;
    try std.testing.expectError(error.Refused, prepare(&srv, &cx, sp, controls));
    try std.testing.expectEqualStrings("input must be a non-empty string", cx.message);
    srv.config.allowed_controls = null;
    try std.testing.expectError(error.Refused, prepare(&srv, &cx, sp, body));
    try std.testing.expectEqualStrings("input must be at most 4096 characters", cx.message);
}

pub const Test = if (@import("builtin").is_test) struct {
    pub const redrawTake = redraw;
} else struct {};

test {
    _ = @import("speech_audio_test.zig");
    // The HTTP admission harness uses a Unix socket pair, unavailable on Windows.
    if (comptime @import("builtin").os.tag != .windows) _ = @import("drama_admission_test.zig");
}
