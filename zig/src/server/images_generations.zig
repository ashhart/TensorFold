//! POST /v1/images/generations: up to four serial pictures, returned only after their finished events.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const routes = @import("routes.zig");
const openai = @import("openai.zig");
const pyrepr = @import("pyrepr.zig");
const reply_text = @import("reply_text.zig");
const log = @import("log.zig");
const clock = @import("clock.zig");
const ids = @import("ids.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Mailbox = @import("mailbox.zig").Mailbox;
const streaming = @import("speech_stream.zig");
const progress = @import("images_progress.zig");
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

/// The most bytes one prompt may hold.
pub const max_prompt_bytes = 16 * 1024;
/// The API's own caps, which the engine's ``ImageInfo`` may only tighten.
pub const max_side: u16 = 1536;
pub const max_pixels: u32 = 1572864;
pub const max_steps: u32 = 200;
pub const default_side: u16 = 1024;
const default_steps: u32 = 50;
const default_guidance: f32 = 3;
/// The seed of a request that names none, as on main: picture i uses it plus i, so `n: 1` is unchanged.
pub const default_seed: u64 = 42;

/// The body fields this route answers; `quality` and every other key are refused by name.
const served_fields = [_][]const u8{ "model", "prompt", "n", "size", "response_format", "negative_prompt", "seed", "steps", "guidance", "stream", "preview_interval", "loras", "sampler", "teacache", "cfg_stop" };
/// The most runtime LoRAs one request stacks.
const max_loras = 8;

/// One checked request: exactly what the engine's image host needs.
pub const Plan = struct {
    prompt: []const u32,
    negative: []const u32,
    width: u16,
    height: u16,
    steps: u32,
    guidance: f32,
    seeds: [4]u64,
    count: u8,
    stream: bool,
    preview_interval: u32,
    loras: []const api.LoraPick = &.{},
    sampler: ?api.ImageSampler = null,
    teacache: ?f32 = null,
    cfg_stop: ?f32 = null,
};

/// `loras`: a list of adapter names, or of {"name": ..., "scale": ...} (scale 1 when left out).
fn lorasOf(cx: *Cx, cap: api.ImageInfo, raw: Value) errors.Refused![]const api.LoraPick {
    const v = raw.field("loras") orelse return &.{};
    if (!cap.loras) return cx.refuse("loras is not supported by this image engine");
    const message = "loras must be a list of adapter names or of {\"name\": ..., \"scale\": ...} objects";
    if (v != .array) return cx.refuse(message);
    if (v.array.len > max_loras) return cx.fail(.request, "loras takes at most {d} adapters", .{max_loras});
    const out = try cx.a.alloc(api.LoraPick, v.array.len);
    for (v.array, out) |item, *pick| {
        switch (item) {
            .string => |s| pick.* = .{ .name = s },
            .object => {
                const name = item.strField("name") orelse return cx.refuse(message);
                var scale: f32 = 1;
                if (item.field("scale")) |s| {
                    const given = s.float64() orelse return cx.refuse("a lora's scale must be a number");
                    if (!std.math.isFinite(given) or @abs(given) > 16) return cx.refuse("a lora's scale must be a finite number from -16 to 16");
                    scale = @floatCast(given);
                }
                pick.* = .{ .name = name, .scale = scale };
            },
            else => return cx.refuse(message),
        }
        // the server does not import the families: these are moss_image's lora.validName rules, which it checks again
        if (pick.name.len == 0 or pick.name.len > 128 or pick.name[0] == '.') return cx.refuse("a lora's name must be a file name in the server's LoRA folder");
        for (pick.name) |ch| if (!(std.ascii.isAlphanumeric(ch) or ch == '.' or ch == '_' or ch == '-'))
            return cx.refuse("a lora's name must be a file name in the server's LoRA folder (letters, digits, '.', '_' and '-')");
    }
    return out;
}

pub fn post(srv: *Server, c: *Conn, a: Allocator) !void {
    const cap = srv.info.image orelse {
        // dropped, so it cannot reach the next request on this connection
        _ = try http_body.read(c, a, http_body.limit);
        return routes.unknown(c, a);
    };
    var cx: Cx = .{ .a = a };
    const id = try ids.make(a, "images-", 32);
    c.id = id;
    const received = clock.nowNs(srv.io);
    var png: std.ArrayList(u8) = .empty;
    defer png.deinit(srv.gpa);
    const raw = http_body.readJson(c, &cx) catch |e| return refused(c, a, &cx, id, e);
    const plan = prepare(srv, &cx, cap, raw) catch |e| return refused(c, a, &cx, id, e);
    if (plan.stream) {
        var writer: progress.Writer = .{ .conn = c };
        for (0..plan.count) |index| {
            png.clearRetainingCapacity();
            var result: api.ImageResult = .{};
            const completed = progress.generate(srv, c, &cx, imageRequest(srv, plan, plan.seeds[index], &.{}, &result, &png), plan.preview_interval, index, &writer) catch |e| {
                if (writer.started) return writer.refused(&cx, id, e);
                return refused(c, a, &cx, id, e);
            };
            if (!completed) return;
        }
        writer.done();
        return log.line("images prompt={d} negative={d} count={d} stream seconds={d:.2}", .{ plan.prompt.len, plan.negative.len, plan.count, clock.seconds(clock.nowNs(srv.io) - received) });
    }
    const data = a.alloc(Value, plan.count) catch |e| return refused(c, a, &cx, id, e);
    for (data, 0..) |*item, index| {
        png.clearRetainingCapacity();
        var result: api.ImageResult = .{};
        generate(srv, c, &cx, plan, plan.seeds[index], &result, &png) catch |e| return refused(c, a, &cx, id, e);
        item.* = picture(a, plan.seeds[index], &result, png.items) catch |e| return refused(c, a, &cx, id, e);
    }
    reply(srv, c, &cx, received, &plan, data) catch |e| return refused(c, a, &cx, id, e);
}

pub fn listed(names: []const []const u8, key: []const u8) bool {
    for (names) |name| if (std.mem.eql(u8, name, key)) return true;
    return false;
}

/// The refusal an error left in `cx`: out of memory is the server's 500, not an empty request error.
pub fn refused(c: *Conn, a: Allocator, cx: *Cx, id: []const u8, e: errors.Refused) void {
    if (e == error.OutOfMemory) {
        cx.kind = .server;
        cx.message = "out of memory";
    }
    send(c, a, cx, id);
}

/// Refuses every key this route drops: an unserved field by its own sentence, the rest by the name they sent.
fn checkFields(cx: *Cx, body: Value) errors.Refused!void {
    for (body.object.keys()) |key| {
        if (listed(&served_fields, key)) continue;
        if (std.mem.eql(u8, key, "quality") or std.mem.eql(u8, key, "style") or std.mem.eql(u8, key, "user")) return cx.fail(.request, "{s} is not supported by this model", .{key});
        return cx.fail(.request, "unknown images request field: {s}", .{key});
    }
}

/// One side of `size`: a positive multiple of 16 within `most`, or the refusal naming the value and the limit.
pub fn sideOf(cx: *Cx, text: []const u8, most: u16) errors.Refused!u16 {
    const n = std.fmt.parseInt(u32, text, 10) catch {
        const sent = try pyrepr.repr(cx.a, .{ .string = text });
        return cx.fail(.request, "size {s} must be a positive multiple of 16", .{sent});
    };
    if (n == 0 or n % 16 != 0) return cx.fail(.request, "size {d} must be a positive multiple of 16", .{n});
    if (n > most) return cx.fail(.request, "size {d} is past the {d} limit a side", .{ n, most });
    return @intCast(n);
}

/// The ids of valid UTF-8 text, through the server's own tokenizer.
pub fn encode(cx: *Cx, srv: *Server, text: []const u8) errors.Refused![]const u32 {
    return srv.text.encodePlain(cx.a, text) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.Template => cx.other("the tokenizer cannot encode this prompt"),
    };
}

/// Every check that can refuse the request, then its prompt ids, before anything reaches the engine.
pub fn prepare(srv: *Server, cx: *Cx, cap: api.ImageInfo, raw: Value) errors.Refused!Plan {
    if (raw != .object) return cx.refuse("images request body must be a JSON object");
    try checkFields(cx, raw);
    const model = raw.strField("model") orelse return cx.fail(.request, "model is required: send {s}", .{srv.config.served_name});
    if (!listed(srv.config.model_ids, model))
        return cx.fail(.request, "model {s} is not served here: send {s}", .{ try pyrepr.repr(cx.a, .{ .string = model }), srv.config.served_name });
    const count = if (raw.get("n")) |v| v.int64() orelse return cx.refuse("n must be from 1 to 4") else 1;
    if (count < 1 or count > 4) return cx.refuse("n must be from 1 to 4");
    var width: u16 = default_side;
    var height: u16 = default_side;
    const most = @min(max_side, cap.max_side);
    const most_pixels = @min(max_pixels, cap.max_pixels);
    if (raw.get("size")) |v| {
        const text = v.str() orelse return cx.refuse("size must be a string like 1024x1024");
        const split = std.mem.indexOfScalar(u8, text, 'x') orelse return cx.fail(.request, "size {s} must be WIDTHxHEIGHT", .{try pyrepr.repr(cx.a, v)});
        width = try sideOf(cx, text[0..split], most);
        height = try sideOf(cx, text[split + 1 ..], most);
        const pixels = @as(u32, width) * @as(u32, height);
        if (pixels > most_pixels) return cx.fail(.request, "size {d}x{d} is past the {d} pixel limit", .{ width, height, most_pixels });
    } else if (default_side > most or @as(u32, default_side) * default_side > most_pixels) {
        return cx.fail(.request, "the default size {d}x{d} does not fit this model's limits of {d} a side and {d} pixels: send a smaller size", .{ default_side, default_side, most, most_pixels });
    }
    if (raw.get("response_format")) |v| {
        const name = reply_text.pyStrip(v.str() orelse "");
        if (!std.ascii.eqlIgnoreCase(name, "b64_json")) return cx.refuse("response_format must be one of: b64_json");
    }
    const negative: []const u8 = if (raw.get("negative_prompt")) |v| switch (v) {
        .string => |s| s,
        else => return cx.fail(.request, "negative_prompt must be a string", .{}),
    } else "";
    if (!std.unicode.utf8ValidateSlice(negative)) return cx.refuse("negative_prompt must be valid UTF-8 text");
    var seed: ?u64 = null;
    if (raw.get("seed")) |v| {
        const message = "seed must be an integer from 0 through 18446744073709551615";
        if (v != .int) return cx.refuse(message);
        seed = std.fmt.parseInt(u64, v.int, 10) catch return cx.refuse(message);
        if (seed.? > std.math.maxInt(u64) - @as(u64, @intCast(count - 1)))
            return cx.refuse("seed plus n - 1 must fit in an unsigned 64-bit integer");
    }
    var steps: u32 = cap.default_steps;
    const steps_most = @min(max_steps, cap.max_steps);
    if (raw.get("steps")) |v| {
        const given = v.int64() orelse return cx.refuse("steps must be an integer");
        if (given < 1 or given > steps_most) return cx.fail(.request, "steps must be from 1 to {d}", .{steps_most});
        steps = @intCast(given);
    } else if (steps > steps_most) return cx.fail(.request, "the default steps {d} exceeds this model's limit of {d}: send steps explicitly", .{ steps, steps_most });
    var stream = false;
    if (raw.get("stream")) |v| {
        if (v != .bool) return cx.refuse("stream must be a boolean");
        stream = v.bool;
    }
    if (stream and !cap.progress) return cx.refuse("stream is not supported: this image engine does not report step progress");
    var interval: u32 = 0;
    if (raw.get("preview_interval")) |v| {
        if (!stream) return cx.refuse("preview_interval requires stream: true");
        const n = v.int64() orelse return cx.refuse("preview_interval must be an integer from 1 through steps");
        if (n < 1 or n > steps) return cx.refuse("preview_interval must be an integer from 1 through steps");
        if (!cap.previews) return cx.refuse("preview_interval is not supported by this image engine");
        interval = @intCast(n);
    }
    var guidance: f32 = cap.default_guidance;
    if (raw.get("guidance")) |v| {
        const given = v.float64() orelse return cx.refuse("guidance must be a number");
        guidance = try parseGuidance(cx, cap, given);
    }
    const asked = raw.strField("prompt") orelse return cx.refuse("prompt must be a non-empty string");
    if (!std.unicode.utf8ValidateSlice(asked)) return cx.refuse("prompt must be valid UTF-8 text");
    const prompt = reply_text.pyStrip(asked);
    if (prompt.len == 0) return cx.refuse("prompt must be a non-empty string");
    if (prompt.len > max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{max_prompt_bytes});
    const prompt_ids = try encode(cx, srv, prompt);
    if (prompt_ids.len > cap.max_prompt_tokens)
        return cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ prompt_ids.len, cap.max_prompt_tokens });
    // the negative prompt is a second prompt, so it gets the prompt's limits and the prompt's sentences
    const excluded = reply_text.pyStrip(negative);
    try checkNegative(cx, cap, excluded);
    if (excluded.len > max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{max_prompt_bytes});
    const negative_ids = if (excluded.len == 0) &[_]u32{} else try encode(cx, srv, excluded);
    if (negative_ids.len > cap.max_prompt_tokens)
        return cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ negative_ids.len, cap.max_prompt_tokens });
    var seeds: [4]u64 = @splat(0);
    for (seeds[0..@intCast(count)], 0..) |*value, index| {
        value.* = (seed orelse default_seed) + @as(u64, @intCast(index));
    }
    const loras = try lorasOf(cx, cap, raw);
    var sampler: ?api.ImageSampler = null;
    if (raw.get("sampler")) |v| {
        if (!cap.fast_sampling) return cx.refuse("sampler is not supported by this image engine");
        const name = v.str() orelse return cx.refuse("sampler must be one of: euler, dpmpp_2m");
        if (std.mem.eql(u8, name, "euler")) sampler = .euler else if (std.mem.eql(u8, name, "dpmpp_2m")) sampler = .dpmpp_2m else return cx.refuse("sampler must be one of: euler, dpmpp_2m");
    }
    var teacache: ?f32 = null;
    if (raw.get("teacache")) |v| {
        if (!cap.fast_sampling) return cx.refuse("teacache is not supported by this image engine");
        const given = v.float64() orelse return cx.refuse("teacache must be a number from 0 to 1");
        if (!std.math.isFinite(given) or given < 0 or given > 1) return cx.refuse("teacache must be a number from 0 to 1");
        teacache = @floatCast(given);
    }
    var cfg_stop: ?f32 = null;
    if (raw.get("cfg_stop")) |v| {
        if (!cap.fast_sampling) return cx.refuse("cfg_stop is not supported by this image engine");
        const given = v.float64() orelse return cx.refuse("cfg_stop must be a number from 0 to 1");
        if (!std.math.isFinite(given) or given < 0 or given > 1) return cx.refuse("cfg_stop must be a number from 0 to 1");
        cfg_stop = @floatCast(given);
    }
    return .{ .prompt = prompt_ids, .negative = negative_ids, .width = width, .height = height, .steps = steps, .guidance = guidance, .seeds = seeds, .count = @intCast(count), .stream = stream, .preview_interval = interval, .loras = loras, .sampler = sampler, .teacache = teacache, .cfg_stop = cfg_stop };
}

fn imageRequest(srv: *Server, plan: Plan, seed: u64, refs: []const []const u8, result: *api.ImageResult, png: *std.ArrayList(u8)) api.ImageRequest {
    return .{
        .prompt = plan.prompt,
        .negative = plan.negative,
        .width = plan.width,
        .height = plan.height,
        .steps = plan.steps,
        .guidance = plan.guidance,
        .seed = seed,
        .result = result,
        .png = png,
        .alloc = srv.gpa,
        .loras = plan.loras,
        .reference_images = refs,
        .sampler = plan.sampler,
        .teacache = plan.teacache,
        .cfg_stop = plan.cfg_stop,
    };
}

/// Submits once and waits for ``finished``; nothing has been written to the connection when it returns.
pub fn generate(srv: *Server, c: *Conn, cx: *Cx, plan: Plan, seed: u64, result: *api.ImageResult, png: *std.ArrayList(u8)) errors.Refused!void {
    const engine_id = srv.next_id.fetchAdd(1, .monotonic);
    return generateSubmitted(srv, c, cx, plan, seed, engine_id, result, png);
}

/// Runs one already-numbered picture; background cancellation addresses that same engine id.
pub fn generateSubmitted(srv: *Server, c: *Conn, cx: *Cx, plan: Plan, seed: u64, engine_id: api.Id, result: *api.ImageResult, png: *std.ArrayList(u8)) errors.Refused!void {
    return generateWithRefs(srv, c, cx, plan, seed, engine_id, &.{}, result, png);
}

pub fn generateWithRefs(srv: *Server, c: *Conn, cx: *Cx, plan: Plan, seed: u64, engine_id: api.Id, refs: []const []const u8, result: *api.ImageResult, png: *std.ArrayList(u8)) errors.Refused!void {
    if (c.peerGone()) return cx.fail(.capacity, "the client left before the picture was ready", .{});
    const request = imageRequest(srv, plan, seed, refs, result, png);
    var box: Mailbox = .{ .io = srv.io, .gpa = srv.gpa };
    defer box.deinit();
    if (srv.keepalive) |k| k.begin();
    defer if (srv.keepalive) |k| k.end();
    srv.engine.submitImage(engine_id, &request, .{ .ctx = &box, .event = Mailbox.onEvent }) catch |e| return progress.submitRefused(srv, cx, e);
    // The engine holds request, png and result until finished: this thread writes nothing before that.
    _ = streaming.settle(srv, c, &box, engine_id, null) orelse return cx.fail(.capacity, "the client left before the picture was ready", .{});
    // the finished event is the last one: the reason it carried is the one the log and the refusals both read
    box.mutex.lockUncancelable(box.io);
    result.reason = box.reason;
    box.mutex.unlock(box.io);
    if (result.reason == .failed) {
        // the mailbox frees its own buffer as this function returns: the message is copied into the request's arena
        const why = if (box.message.len > 0) cx.a.dupe(u8, box.message) catch "the image generation failed" else "the image generation failed";
        return cx.fail(.server, "{s}", .{why});
    }
    if (result.reason == .cancelled) return cx.fail(.capacity, "the image generation was cancelled", .{});
}

/// One finished picture copied into the response arena before the next picture reuses its PNG buffer.
pub fn picture(a: Allocator, seed: u64, result: *const api.ImageResult, png: []const u8) !Value {
    const kept = png[0..@min(result.bytes, png.len)];
    const b64 = try a.alloc(u8, std.base64.standard.Encoder.calcSize(kept.len));
    const encoded = std.base64.standard.Encoder.encode(b64, kept);
    const item = try json.newObject(a);
    try item.put(a, "b64_json", .{ .string = encoded });
    try item.put(a, "seed", try json.intValue(a, seed));
    return .{ .object = item };
}

/// All requested pictures in index order; a failed sequence has never written a partial success reply.
pub fn reply(srv: *Server, c: *Conn, cx: *Cx, received: i96, plan: *const Plan, data: []Value) !void {
    const a = cx.a;
    const out = try json.newObject(a);
    try out.put(a, "created", try json.intValue(a, std.Io.Clock.real.now(srv.io).toSeconds()));
    try out.put(a, "data", .{ .array = data });
    routes.sendValue(c, a, 200, .{ .object = out });
    log.line("images prompt={d} negative={d} count={d} seconds={d:.2}", .{ plan.prompt.len, plan.negative.len, plan.count, clock.seconds(clock.nowNs(srv.io) - received) });
}

/// The API's error shape at the refusal's status, logged first; a capacity refusal also carries Retry-After.
fn send(c: *Conn, a: Allocator, cx: *Cx, id: []const u8) void {
    log.refusedLine(id, cx.message);
    const err = openai.errorBody(a, cx, null) catch return;
    const wrapped = openai.wrapError(a, err) catch return;
    if (cx.kind == .capacity) return routes.sendDraining(c, json.stringify(a, wrapped, .{}) catch return);
    routes.sendValue(c, a, cx.status(), wrapped);
}

/// Validate guidance in f64 before narrowing to f32, enforcing engine CFG support.
pub fn parseGuidance(cx: *Cx, cap: api.ImageInfo, given: f64) errors.Refused!f32 {
    if (!std.math.isFinite(given) or given < 1 or given > std.math.floatMax(f32)) return cx.refuse("guidance must be a finite number from 1");
    if (!cap.supports_cfg and given != 1.0) return cx.refuse("guidance other than 1 is not supported by this image engine");
    return @floatCast(given);
}

/// Reject non-empty negative_prompt when the image engine does not support classifier-free guidance.
pub fn checkNegative(cx: *Cx, cap: api.ImageInfo, excluded: []const u8) errors.Refused!void {
    if (!cap.supports_cfg and excluded.len > 0) return cx.refuse("negative_prompt is not supported by this image engine");
}
