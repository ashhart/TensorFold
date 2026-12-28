//! POST /v1/images/edits: OpenAI multipart/form-data or JSON image-to-image editing.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const json = @import("json");
const errors = @import("errors.zig");
const http_body = @import("http_body.zig");
const multipart = @import("multipart.zig");
const reply_text = @import("reply_text.zig");
const pyrepr = @import("pyrepr.zig");
const routes = @import("routes.zig");
const ids = @import("ids.zig");
const clock = @import("clock.zig");
const images = @import("images_generations.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Cx = errors.Cx;
const Allocator = std.mem.Allocator;

const max_refs: usize = 8;

fn isMultipart(ct: []const u8) bool {
    const semi = std.mem.indexOfScalar(u8, ct, ';') orelse ct.len;
    const media = std.mem.trim(u8, ct[0..semi], " \t");
    return std.ascii.eqlIgnoreCase(media, "multipart/form-data");
}

fn defaultSizeFromRef(cap: api.ImageInfo, ref_bytes: []const u8) [2]u16 {
    const most = @min(images.max_side, cap.max_side);
    const most_pixels = @min(images.max_pixels, cap.max_pixels);
    const wh = core.picture.headerSize(ref_bytes) orelse return .{ images.default_side, images.default_side };
    const rw: f64 = @floatFromInt(wh[0]);
    const rh: f64 = @floatFromInt(wh[1]);
    var scale: f64 = @min(1.0, @sqrt(@as(f64, @floatFromInt(most_pixels)) / (rw * rh)));
    scale = @min(scale, @as(f64, @floatFromInt(most)) / @max(rw, rh));
    const sw: u32 = @max(32, @as(u32, @intFromFloat(@floor(rw * scale))) / 32 * 32);
    const sh: u32 = @max(32, @as(u32, @intFromFloat(@floor(rh * scale))) / 32 * 32);
    return .{ @intCast(@min(sw, most)), @intCast(@min(sh, most)) };
}

fn parseSize(cx: *Cx, cap: api.ImageInfo, text: []const u8) errors.Refused![2]u16 {
    const most = @min(images.max_side, cap.max_side);
    const most_pixels = @min(images.max_pixels, cap.max_pixels);
    const split = std.mem.indexOfScalar(u8, text, 'x') orelse return cx.fail(.request, "size {s} must be WIDTHxHEIGHT", .{try pyrepr.repr(cx.a, .{ .string = text })});
    const width = try images.sideOf(cx, text[0..split], most);
    const height = try images.sideOf(cx, text[split + 1 ..], most);
    const pixels = @as(u32, width) * @as(u32, height);
    if (pixels > most_pixels) return cx.fail(.request, "size {d}x{d} is past the {d} pixel limit", .{ width, height, most_pixels });
    return .{ width, height };
}

fn decodeBase64Image(a: Allocator, cx: *Cx, raw_str: []const u8) errors.Refused![]const u8 {
    var payload = std.mem.trim(u8, raw_str, " \t\r\n");
    if (std.mem.startsWith(u8, payload, "data:")) {
        if (std.mem.indexOf(u8, payload, ",")) |comma| {
            payload = payload[comma + 1 ..];
        } else return cx.refuse("invalid data URI in image");
    }
    const max_len = std.base64.standard.Decoder.calcSizeForSlice(payload) catch return cx.refuse("invalid base64 image");
    const out = try a.alloc(u8, max_len);
    std.base64.standard.Decoder.decode(out, payload) catch return cx.refuse("invalid base64 image");
    return out;
}

const ParsedEdit = struct {
    plan: images.Plan,
    refs: []const []const u8,
};

fn parseMultipartEdit(srv: *Server, cx: *Cx, cap: api.ImageInfo, ct: []const u8, body: []const u8) errors.Refused!ParsedEdit {
    const a = cx.a;
    const bound = multipart.boundary(ct) orelse return cx.refuse("multipart/form-data needs a boundary parameter");
    const parts = multipart.parse(a, body, bound) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Malformed => return cx.refuse("the multipart body is malformed"),
    };

    var prompt_raw: ?[]const u8 = null;
    var negative_opt: ?[]const u8 = null;
    var model_raw: ?[]const u8 = null;
    var size_raw: ?[]const u8 = null;
    var seen_rf = false;
    var seen_n = false;
    var count: i64 = 1;
    var seed_opt: ?u64 = null;
    var seen_steps = false;
    var steps: u32 = cap.default_steps;
    const steps_most = @min(images.max_steps, cap.max_steps);
    var seen_guidance = false;
    var guidance: f32 = cap.default_guidance;
    var refs: std.ArrayList([]const u8) = .empty;

    for (parts) |part| {
        if (std.mem.eql(u8, part.name, "prompt")) {
            if (prompt_raw != null) return cx.refuse("duplicate prompt field");
            prompt_raw = part.body;
        } else if (std.mem.eql(u8, part.name, "negative_prompt")) {
            if (negative_opt != null) return cx.refuse("duplicate negative_prompt field");
            negative_opt = part.body;
        } else if (std.mem.eql(u8, part.name, "model")) {
            if (model_raw != null) return cx.refuse("duplicate model field");
            model_raw = reply_text.pyStrip(part.body);
        } else if (std.mem.eql(u8, part.name, "size")) {
            if (size_raw != null) return cx.refuse("duplicate size field");
            size_raw = reply_text.pyStrip(part.body);
        } else if (std.mem.eql(u8, part.name, "response_format")) {
            if (seen_rf) return cx.refuse("duplicate response_format field");
            seen_rf = true;
            const rf = reply_text.pyStrip(part.body);
            if (!std.ascii.eqlIgnoreCase(rf, "b64_json")) return cx.refuse("response_format must be one of: b64_json");
        } else if (std.mem.eql(u8, part.name, "n")) {
            if (seen_n) return cx.refuse("duplicate n field");
            seen_n = true;
            count = std.fmt.parseInt(i64, reply_text.pyStrip(part.body), 10) catch return cx.refuse("n must be from 1 to 4");
            if (count < 1 or count > 4) return cx.refuse("n must be from 1 to 4");
        } else if (std.mem.eql(u8, part.name, "seed")) {
            if (seed_opt != null) return cx.refuse("duplicate seed field");
            seed_opt = std.fmt.parseInt(u64, reply_text.pyStrip(part.body), 10) catch return cx.refuse("seed must be an integer from 0 through 18446744073709551615");
        } else if (std.mem.eql(u8, part.name, "steps")) {
            if (seen_steps) return cx.refuse("duplicate steps field");
            seen_steps = true;
            const s_val = std.fmt.parseInt(i64, reply_text.pyStrip(part.body), 10) catch return cx.refuse("steps must be an integer");
            if (s_val < 1 or s_val > steps_most) return cx.fail(.request, "steps must be from 1 to {d}", .{steps_most});
            steps = @intCast(s_val);
        } else if (std.mem.eql(u8, part.name, "guidance")) {
            if (seen_guidance) return cx.refuse("duplicate guidance field");
            seen_guidance = true;
            const g_val = std.fmt.parseFloat(f64, reply_text.pyStrip(part.body)) catch return cx.refuse("guidance must be a number");
            guidance = try images.parseGuidance(cx, cap, g_val);
        } else if (std.mem.eql(u8, part.name, "image") or std.mem.eql(u8, part.name, "image[]") or std.mem.eql(u8, part.name, "images")) {
            if (part.body.len == 0) return cx.refuse("image must not be empty");
            if (refs.items.len >= max_refs) return cx.fail(.request, "at most {d} reference images are supported", .{max_refs});
            try refs.append(a, part.body);
        }
    }

    if (model_raw) |m| if (m.len > 0 and !images.listed(srv.config.model_ids, m)) {
        return cx.fail(.request, "model {s} is not served here: send {s}", .{ try pyrepr.repr(a, .{ .string = m }), srv.config.served_name });
    };
    if (refs.items.len == 0) return cx.refuse("at least one image field is required");
    if (seed_opt) |s_v| {
        if (s_v > std.math.maxInt(u64) - @as(u64, @intCast(count - 1))) return cx.refuse("seed plus n - 1 must fit in an unsigned 64-bit integer");
    }
    const asked = prompt_raw orelse return cx.refuse("prompt must be a non-empty string");
    if (!std.unicode.utf8ValidateSlice(asked)) return cx.refuse("prompt must be valid UTF-8 text");
    const prompt = reply_text.pyStrip(asked);
    if (prompt.len == 0) return cx.refuse("prompt must be a non-empty string");
    if (prompt.len > images.max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{images.max_prompt_bytes});
    const prompt_ids = try images.encode(cx, srv, prompt);
    if (prompt_ids.len > cap.max_prompt_tokens) return cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ prompt_ids.len, cap.max_prompt_tokens });

    const negative_raw = negative_opt orelse "";
    if (!std.unicode.utf8ValidateSlice(negative_raw)) return cx.refuse("negative_prompt must be valid UTF-8 text");
    const excluded = reply_text.pyStrip(negative_raw);
    try images.checkNegative(cx, cap, excluded);
    if (excluded.len > images.max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{images.max_prompt_bytes});
    const negative_ids = if (excluded.len == 0) &[_]u32{} else try images.encode(cx, srv, excluded);
    if (negative_ids.len > cap.max_prompt_tokens) return cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ negative_ids.len, cap.max_prompt_tokens });

    const dims = if (size_raw) |sz| try parseSize(cx, cap, sz) else defaultSizeFromRef(cap, refs.items[0]);
    var seeds: [4]u64 = @splat(0);
    for (seeds[0..@intCast(count)], 0..) |*value, index| value.* = (seed_opt orelse images.default_seed) + @as(u64, @intCast(index));

    return .{
        .plan = .{
            .prompt = prompt_ids,
            .negative = negative_ids,
            .width = dims[0],
            .height = dims[1],
            .steps = steps,
            .guidance = guidance,
            .seeds = seeds,
            .count = @intCast(count),
            .stream = false,
            .preview_interval = 0,
        },
        .refs = try refs.toOwnedSlice(a),
    };
}

fn parseJsonEdit(srv: *Server, cx: *Cx, cap: api.ImageInfo, body: []const u8) errors.Refused!ParsedEdit {
    const a = cx.a;
    const raw = switch (try json.parse(a, if (body.len == 0) "{}" else body)) {
        .ok => |v| v,
        .err => |msg| return cx.other(msg),
    };
    if (raw != .object) return cx.refuse("images edit body must be a JSON object");
    if (raw.strField("model")) |m| {
        if (!images.listed(srv.config.model_ids, m)) {
            return cx.fail(.request, "model {s} is not served here: send {s}", .{ try pyrepr.repr(a, .{ .string = m }), srv.config.served_name });
        }
    }
    const count = if (raw.get("n")) |v| v.int64() orelse return cx.refuse("n must be from 1 to 4") else 1;
    if (count < 1 or count > 4) return cx.refuse("n must be from 1 to 4");
    if (raw.get("response_format")) |v| {
        const name = reply_text.pyStrip(v.str() orelse "");
        if (!std.ascii.eqlIgnoreCase(name, "b64_json")) return cx.refuse("response_format must be one of: b64_json");
    }

    var refs: std.ArrayList([]const u8) = .empty;
    if (raw.get("image")) |v| {
        switch (v) {
            .string => |str| try refs.append(a, try decodeBase64Image(a, cx, str)),
            .array => |arr| {
                if (arr.len > max_refs) return cx.fail(.request, "at most {d} reference images are supported", .{max_refs});
                for (arr) |it| try refs.append(a, try decodeBase64Image(a, cx, it.str() orelse return cx.refuse("each image must be a base64 string")));
            },
            else => return cx.refuse("image must be a base64 string or array of strings"),
        }
    } else if (raw.get("images")) |v| {
        if (v != .array) return cx.refuse("images must be an array of base64 strings");
        if (v.array.len > max_refs) return cx.fail(.request, "at most {d} reference images are supported", .{max_refs});
        for (v.array) |it| try refs.append(a, try decodeBase64Image(a, cx, it.str() orelse return cx.refuse("each image must be a base64 string")));
    }
    if (refs.items.len == 0) return cx.refuse("at least one image field is required");

    const dims = if (raw.get("size")) |v|
        try parseSize(cx, cap, v.str() orelse return cx.refuse("size must be a string like 1024x1024"))
    else
        defaultSizeFromRef(cap, refs.items[0]);

    var seed_opt: ?u64 = null;
    if (raw.get("seed")) |v| {
        const msg = "seed must be an integer from 0 through 18446744073709551615";
        if (v != .int) return cx.refuse(msg);
        seed_opt = std.fmt.parseInt(u64, v.int, 10) catch return cx.refuse(msg);
        if (seed_opt.? > std.math.maxInt(u64) - @as(u64, @intCast(count - 1))) return cx.refuse("seed plus n - 1 must fit in an unsigned 64-bit integer");
    }

    var steps: u32 = cap.default_steps;
    const steps_most = @min(images.max_steps, cap.max_steps);
    if (raw.get("steps")) |v| {
        const given = v.int64() orelse return cx.refuse("steps must be an integer");
        if (given < 1 or given > steps_most) return cx.fail(.request, "steps must be from 1 to {d}", .{steps_most});
        steps = @intCast(given);
    }

    var guidance: f32 = cap.default_guidance;
    if (raw.get("guidance")) |v| {
        const given = v.float64() orelse return cx.refuse("guidance must be a number");
        guidance = try images.parseGuidance(cx, cap, given);
    }

    const asked = raw.strField("prompt") orelse return cx.refuse("prompt must be a non-empty string");
    if (!std.unicode.utf8ValidateSlice(asked)) return cx.refuse("prompt must be valid UTF-8 text");
    const prompt = reply_text.pyStrip(asked);
    if (prompt.len == 0) return cx.refuse("prompt must be a non-empty string");
    if (prompt.len > images.max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{images.max_prompt_bytes});
    const prompt_ids = try images.encode(cx, srv, prompt);
    if (prompt_ids.len > cap.max_prompt_tokens) return cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ prompt_ids.len, cap.max_prompt_tokens });

    const negative = if (raw.get("negative_prompt")) |v| v.str() orelse return cx.refuse("negative_prompt must be a string") else "";
    if (!std.unicode.utf8ValidateSlice(negative)) return cx.refuse("negative_prompt must be valid UTF-8 text");
    const excluded = reply_text.pyStrip(negative);
    try images.checkNegative(cx, cap, excluded);
    if (excluded.len > images.max_prompt_bytes) return cx.fail(.request, "prompt must be at most {d} bytes", .{images.max_prompt_bytes});
    const negative_ids = if (excluded.len == 0) &[_]u32{} else try images.encode(cx, srv, excluded);
    if (negative_ids.len > cap.max_prompt_tokens) return cx.fail(.request, "a prompt of {d} tokens exceeds the maximum allowed length of {d} tokens", .{ negative_ids.len, cap.max_prompt_tokens });

    var seeds: [4]u64 = @splat(0);
    for (seeds[0..@intCast(count)], 0..) |*value, index| value.* = (seed_opt orelse images.default_seed) + @as(u64, @intCast(index));

    return .{
        .plan = .{
            .prompt = prompt_ids,
            .negative = negative_ids,
            .width = dims[0],
            .height = dims[1],
            .steps = steps,
            .guidance = guidance,
            .seeds = seeds,
            .count = @intCast(count),
            .stream = false,
            .preview_interval = 0,
        },
        .refs = try refs.toOwnedSlice(a),
    };
}

pub fn validateReferences(io: std.Io, cx: *Cx, refs: []const []const u8) errors.Refused!void {
    for (refs) |bytes| {
        var rgb = core.picture.decode(io, cx.a, bytes) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Invalid, error.Oversized, error.Animated, error.CmykJpeg => return cx.fail(.request, "invalid reference image ({s})", .{@errorName(e)}),
            else => return cx.fail(.server, "cannot decode reference image ({s})", .{@errorName(e)}),
        };
        rgb.deinit(cx.a);
    }
}

pub fn post(srv: *Server, c: *Conn, a: Allocator) !void {
    const cap = srv.info.image orelse {
        _ = try http_body.read(c, a, http_body.limit);
        return routes.unknown(c, a);
    };
    var cx: Cx = .{ .a = a };
    const id = try ids.make(a, "images-", 32);
    c.id = id;
    const received = clock.nowNs(srv.io);
    const body = switch (http_body.read(c, a, http_body.limit) catch |e| return images.refused(c, a, &cx, id, e)) {
        .ok => |b| b,
        .refused => |msg| {
            _ = cx.refuse(msg) catch {};
            return images.refused(c, a, &cx, id, error.Refused);
        },
    };
    if (!cap.edits) {
        _ = cx.refuse("image edits are not supported by this image engine") catch {};
        return images.refused(c, a, &cx, id, error.Refused);
    }
    const parsed = blk: {
        if (c.header("Content-Type")) |ct| {
            if (isMultipart(ct)) break :blk parseMultipartEdit(srv, &cx, cap, ct, body) catch |e| return images.refused(c, a, &cx, id, e);
        }
        break :blk parseJsonEdit(srv, &cx, cap, body) catch |e| return images.refused(c, a, &cx, id, e);
    };

    validateReferences(srv.io, &cx, parsed.refs) catch |e| return images.refused(c, a, &cx, id, e);
    var png: std.ArrayList(u8) = .empty;
    defer png.deinit(srv.gpa);
    const data = a.alloc(Value, parsed.plan.count) catch |e| return images.refused(c, a, &cx, id, e);
    for (data, 0..) |*item, index| {
        png.clearRetainingCapacity();
        var result: api.ImageResult = .{};
        const engine_id = srv.next_id.fetchAdd(1, .monotonic);
        images.generateWithRefs(srv, c, &cx, parsed.plan, parsed.plan.seeds[index], engine_id, parsed.refs, &result, &png) catch |e| return images.refused(c, a, &cx, id, e);
        item.* = images.picture(a, parsed.plan.seeds[index], &result, png.items) catch |e| return images.refused(c, a, &cx, id, e);
    }
    images.reply(srv, c, &cx, received, &parsed.plan, data) catch |e| return images.refused(c, a, &cx, id, e);
}
