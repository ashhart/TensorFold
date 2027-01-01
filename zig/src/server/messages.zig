//! Chat messages as the template sees them: leading instructions merged, text parts joined, call arguments as objects.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const fields = @import("fields.zig");
const pdf = @import("pdf.zig");
const api = @import("engine_api");
const audio = @import("audio.zig");
const Value = json.Value;
const Cx = errors.Cx;

pub const max_tool_references = 64;
pub const max_request_tool_references = 1024;
const simd_lanes = 16;
const SimdVec = @Vector(simd_lanes, u8);

fn isAscii(s: []const u8) bool {
    var i: usize = 0;
    while (s.len - i >= simd_lanes) : (i += simd_lanes) {
        const blk: SimdVec = s[i..][0..simd_lanes].*;
        const hi: u16 = @bitCast(blk >= @as(SimdVec, @splat(0x80)));
        if (hi != 0) return false;
    }
    for (s[i..]) |b| if (b >= 0x80) return false;
    return true;
}

const roles = [_][]const u8{ "system", "developer", "user", "assistant", "tool" };

fn isRole(role: ?Value) bool {
    const r = role orelse return false;
    if (r != .string) return false;
    for (roles) |name| if (std.mem.eql(u8, name, r.string)) return true;
    return false;
}

fn withField(cx: *Cx, o: *const json.Object, key: []const u8, value: Value) !*json.Object {
    const copy = try json.copyObject(cx.a, o);
    try copy.put(cx.a, key, value);
    return copy;
}

/// normalize_messages: merge leading system/developer text; add a user turn after tools if a template needs one.
pub fn normalize(cx: *Cx, messages: ?Value, late_system: []const u8, needs_user_after_tool: bool) errors.Refused!Value {
    return normalizeWith(cx, messages, late_system, needs_user_after_tool, .{});
}

/// Media parts an engine reads: images and videos (``Info.vision``), PDFs (``--vision-pdf``), audio (``Info.audio``).
pub const Media = struct {
    native_deepseek: bool = false,
    images: bool = false,
    videos: bool = false,
    video_unavailable: ?[]const u8 = null,
    pdfs: bool = false,
    audio: bool = false,
    image_type: []const u8 = "image_url", // the part type the template reads (Vision.part_type)
    max_images: u32 = 50,
    image_bytes: pdf.ByteLimits = .{},

    pub fn of(v: ?api.Vision) Media {
        return ofVision(v, false);
    }

    pub fn ofVision(v: ?api.Vision, pdfs: bool) Media {
        return .{ .images = v != null, .videos = v != null and v.?.video != null, .pdfs = v != null and pdfs, .image_type = if (v) |x| x.part_type else "image_url", .max_images = if (v) |x| x.max_images else 50 };
    }
};

/// One video part as the template and video path read it: {"type": "video_url", "video_url": {"url"}, "video": null}.
fn videoPart(cx: *Cx, part: Value) errors.Refused!Value {
    const vu = part.get("video_url") orelse return cx.refuse("video_url must contain a non-empty url string");
    const u = if (vu == .object) vu.get("url") else null;
    if (u == null or u.? != .string or u.?.string.len == 0) return cx.refuse("video_url must contain a non-empty url string");
    for ([_][]const u8{ "image", "images", "image_url", "input_image", "audio", "input_audio", "video" }) |k| if (json.truthyField(part, k)) return cx.refuse("video_url parts cannot contain other media");
    const inner = try json.newObject(cx.a);
    try inner.put(cx.a, "url", u.?);
    const out = try json.newObject(cx.a);
    try out.put(cx.a, "type", .{ .string = "video_url" });
    try out.put(cx.a, "video_url", .{ .object = inner });
    try out.put(cx.a, "video", .null); // Qwen's template tests `'video' in item`, GLM's the type; null is no medium
    return .{ .object = out };
}

/// One image part as the template and the image path read it: {"type": `kind`, "image_url": {"url", "detail"?}}.
fn imagePart(cx: *Cx, part: Value, kind: []const u8) errors.Refused!Value {
    const iu = part.get("image_url") orelse return cx.refuse("an image_url content part must contain image_url");
    var url: []const u8 = "";
    var detail: ?Value = null;
    if (iu == .string) url = iu.string else if (iu == .object) {
        const u = iu.get("url") orelse return cx.refuse("image_url must contain a url string");
        if (u != .string) return cx.refuse("image_url must contain a url string");
        url = u.string;
        detail = iu.get("detail");
        if (detail) |d| if (d != .string or !(std.mem.eql(u8, d.string, "auto") or std.mem.eql(u8, d.string, "low") or std.mem.eql(u8, d.string, "high")))
            return cx.refuse("image_url detail must be auto, low or high");
    } else return cx.refuse("image_url must be a url string or an object with one");
    if (url.len == 0) return cx.refuse("image_url must contain a url string");
    for ([_][]const u8{ "audio", "input_audio", "video", "video_url" }) |k| if (json.truthyField(part, k)) return cx.refuse("image_url parts cannot contain other media");
    const inner = try json.newObject(cx.a);
    try inner.put(cx.a, "url", .{ .string = url });
    if (detail) |d| try inner.put(cx.a, "detail", d);
    const out = try json.newObject(cx.a);
    try out.put(cx.a, "type", .{ .string = kind });
    try out.put(cx.a, "image_url", .{ .object = inner });
    return .{ .object = out };
}

/// `normalize`, keeping image_url (user/tool, `media.images`) and video_url (user, `media.videos`) parts in order.
const prompt_budget = @import("prompt_budget.zig");

pub fn normalizeWith(cx: *Cx, messages: ?Value, late_system: []const u8, needs_user_after_tool: bool, media: Media) errors.Refused!Value {
    var tool_references: usize = 0;
    try prompt_budget.check(cx, messages, late_system);
    const images = media.images;
    const list = messages orelse return cx.refuse("messages must be a non-empty list");
    if (list != .array or list.array.len == 0) return cx.refuse("messages must be a non-empty list");
    var out: std.ArrayList(Value) = .empty;
    try out.ensureTotalCapacity(cx.a, list.array.len + 1);
    var instructions: std.ArrayList(*json.Object) = .empty;
    var pdf_budget: pdf.Budget = .{};
    for (list.array) |message| {
        if (message != .object) return cx.refuse("each message must be an object");
        if (media.native_deepseek) try @import("deepseek_request.zig").message(cx, message);
        const role = message.get("role");
        if (!isRole(role) and !(media.native_deepseek and role != null and role.? == .string and std.mem.eql(u8, role.?.string, "latest_reminder"))) return cx.refuse("message role must be system, developer, user, assistant or tool");
        if (fields.hasMedia(message)) return cx.refuse("this server accepts text only; image, audio and video inputs are unsupported");
        const content = message.get("content");
        var item: *json.Object = message.object;
        if (content != null and content.? == .array) {
            var text: std.ArrayList(u8) = .empty;
            var single_text: ?[]const u8 = null;
            var text_count: usize = 0;
            var parts: std.ArrayList(Value) = .empty; // with images or in a tool result: text and other parts in order
            var has_reference = false;
            var references: usize = 0;
            var has_image = false;
            const tool = std.mem.eql(u8, role.?.string, "tool");
            for (content.?.array, 0..) |part, part_index| {
                const kind = if (part == .object and part.get("type") != null and part.get("type").? == .string) part.get("type").?.string else "";
                // an image part, or one this normalization already wrote with the template's type (it runs twice)
                if (images and (std.mem.eql(u8, kind, "image_url") or std.mem.eql(u8, kind, media.image_type))) {
                    // tool results carry screenshots too; the template renders them in its response
                    if (!std.mem.eql(u8, role.?.string, "user") and !std.mem.eql(u8, role.?.string, "tool")) return cx.refuse("image parts are accepted in user and tool messages only");
                    if (pdf.isPdfImagePart(part)) {
                        if (!media.pdfs) return cx.refuse(pdf.off_message);
                        try pdf.expandPart(cx, part, media.image_type, media.max_images, media.image_bytes, &pdf_budget, &parts);
                    } else {
                        const img_part = try imagePart(cx, part, media.image_type);
                        try pdf.noteImagePart(cx, img_part, media.max_images, media.image_bytes, &pdf_budget);
                        try parts.append(cx.a, img_part);
                    }
                    has_image = true;
                    continue;
                }
                if (images and (std.mem.eql(u8, kind, "file") or std.mem.eql(u8, kind, "input_file"))) {
                    if (!std.mem.eql(u8, role.?.string, "user") and !std.mem.eql(u8, role.?.string, "tool")) return cx.refuse("file parts are accepted in user and tool messages only");
                    if (!media.pdfs) return cx.refuse(pdf.off_message);
                    try pdf.expandPart(cx, part, media.image_type, media.max_images, media.image_bytes, &pdf_budget, &parts);
                    has_image = true;
                    continue;
                }
                if (media.audio and (std.mem.eql(u8, kind, "input_audio") or std.mem.eql(u8, kind, "audio_url"))) {
                    if (!std.mem.eql(u8, role.?.string, "user")) return cx.refuse("audio parts are accepted in user messages only");
                    try parts.append(cx.a, try audio.part(cx, part, kind));
                    has_image = true;
                    continue;
                }
                if (media.videos and std.mem.eql(u8, kind, "video_url")) {
                    if (!std.mem.eql(u8, role.?.string, "user")) return cx.refuse("video_url parts are supported only in user messages");
                    try parts.append(cx.a, try videoPart(cx, part));
                    has_image = true;
                    continue;
                }
                if (tool and std.mem.eql(u8, kind, "tool_reference")) {
                    references += 1;
                    tool_references += 1;
                    if (references > max_tool_references or tool_references > max_request_tool_references)
                        return cx.refuse("too many tool references (64 per message, 1024 per request)");
                    const name = part.get("name") orelse Value.null;
                    if (name != .string or name.string.len == 0) return cx.refuse("a tool_reference part must name a tool");
                    const ref = try json.newObject(cx.a);
                    try ref.put(cx.a, "type", .{ .string = "tool_reference" });
                    try ref.put(cx.a, "name", name);
                    try parts.append(cx.a, .{ .object = ref });
                    has_reference = true;
                    continue;
                }
                if (!std.mem.eql(u8, kind, "text") or fields.hasMedia(part)) {
                    if (media.video_unavailable) |why| if (std.mem.eql(u8, kind, "video_url")) return cx.refuse(why);
                    return cx.refuse(if (media.audio) "content parts must be text, input_audio or audio_url; image and video inputs are unsupported" else if (media.videos) "content parts must be text, image_url or video_url; audio is unsupported" else if (images) "content parts must be text or image_url; audio and video inputs are unsupported" else "this server accepts text parts only; image, audio and video inputs are unsupported");
                }
                const t = part.get("text") orelse return cx.refuse("a text content part must contain a text string");
                if (t != .string) return cx.refuse("a text content part must contain a text string");
                if (text_count == 0 and !(media.native_deepseek and part_index > 0)) {
                    single_text = t.string;
                } else {
                    if (single_text) |first_text| {
                        try text.ensureTotalCapacity(cx.a, first_text.len +| t.string.len +| 2);
                        text.appendSliceAssumeCapacity(first_text);
                        single_text = null;
                    }
                    if (media.native_deepseek and part_index > 0) try text.appendSlice(cx.a, "\n\n");
                    try text.appendSlice(cx.a, t.string);
                }
                text_count += 1;
                if (images or tool or media.audio) {
                    const tp = try json.newObject(cx.a);
                    try tp.put(cx.a, "type", .{ .string = "text" });
                    try tp.put(cx.a, "text", t);
                    try parts.append(cx.a, .{ .object = tp });
                }
            }
            const flat_text = if (single_text) |st| st else text.items;
            item = try withField(cx, message.object, "content", if (has_image or has_reference) Value{ .array = parts.items } else Value{ .string = flat_text });
        } else if (content == null or content.? == .null) {
            item = try withField(cx, message.object, "content", .{ .string = "" });
        } else if (content.? != .string) {
            return cx.refuse("message content must be text or an array of text parts");
        }
        const r = role.?.string;
        if (!media.native_deepseek and (std.mem.eql(u8, r, "system") or std.mem.eql(u8, r, "developer"))) {
            if (out.items.len == 0) {
                try instructions.append(cx.a, item);
                continue;
            }
            if (!std.mem.eql(u8, r, late_system)) item = try withField(cx, item, "role", .{ .string = late_system });
        }
        try out.append(cx.a, .{ .object = item });
    }
    if (instructions.items.len > 0) {
        const joined_str = if (instructions.items.len == 1)
            instructions.items[0].get("content").?.string
        else blk: {
            var total_len: usize = (instructions.items.len - 1) * 2;
            for (instructions.items) |m| total_len += m.get("content").?.string.len;
            var joined: std.ArrayList(u8) = .empty;
            try joined.ensureTotalCapacity(cx.a, total_len);
            for (instructions.items, 0..) |m, i| {
                if (i > 0) joined.appendSliceAssumeCapacity("\n\n");
                joined.appendSliceAssumeCapacity(m.get("content").?.string);
            }
            break :blk joined.items;
        };
        const first = try withField(cx, instructions.items[0], "role", .{ .string = "system" });
        try first.put(cx.a, "content", .{ .string = joined_str });
        try out.insert(cx.a, 0, .{ .object = first });
    }
    // A turn in <|im_start|> is no query; a template adds a placeholder only to user-less chats after last tool run.
    if (needs_user_after_tool) {
        var has_query = false;
        var last_tool: ?usize = null;
        for (out.items, 0..) |m, i| {
            const role = m.get("role");
            if (role == null or role.? != .string) continue;
            if (std.mem.eql(u8, role.?.string, "user")) {
                const content = m.get("content");
                const text = if (content != null and content.? == .string) content.?.string else "";
                const trimmed = std.mem.trim(u8, text, " \t\n\r\x0b\x0c");
                if (!(std.mem.startsWith(u8, trimmed, "<tool_response>") and std.mem.endsWith(u8, trimmed, "</tool_response>"))) has_query = true;
            } else if (std.mem.eql(u8, role.?.string, "tool")) {
                last_tool = i;
            }
        }
        if (!has_query) {
            const at = if (last_tool) |i| i + 1 else out.items.len;
            const turn = try json.newObject(cx.a);
            try turn.put(cx.a, "role", .{ .string = "user" });
            try turn.put(cx.a, "content", .{ .string = "(tool results above)" });
            try out.insert(cx.a, at, .{ .object = turn });
        }
    }
    return .{ .array = out.items };
}

/// Only reorder a complete bijection between one assistant's calls and its immediately following results.
pub fn orderParallelResults(a: std.mem.Allocator, messages: []Value) !void {
    for (messages, 0..) |message, i| {
        if (!std.mem.eql(u8, message.strField("role") orelse "", "assistant")) continue;
        const calls = message.get("tool_calls") orelse continue;
        if (calls != .array or calls.array.len < 2) continue;
        const start = i + 1;
        var end = start;
        while (end < messages.len and std.mem.eql(u8, messages[end].strField("role") orelse "", "tool")) end += 1;
        if (end - start != calls.array.len) continue;
        try orderResultRun(a, calls.array, messages[start..end]);
    }
}

fn orderResultRun(a: std.mem.Allocator, calls: []const Value, results: []Value) !void {
    var positions: std.StringHashMapUnmanaged(usize) = .empty;
    defer positions.deinit(a);
    try positions.ensureTotalCapacity(a, std.math.cast(u32, calls.len) orelse return error.OutOfMemory);
    for (calls, 0..) |call, index| {
        const id = call.strField("id") orelse return;
        if (id.len == 0) return;
        const entry = positions.getOrPutAssumeCapacity(id);
        if (entry.found_existing) return;
        entry.value_ptr.* = index;
    }
    var stack_ordered: [32]Value = undefined;
    const ordered = if (results.len <= stack_ordered.len)
        stack_ordered[0..results.len]
    else
        try a.alloc(Value, results.len);
    defer if (results.len > stack_ordered.len) a.free(ordered);
    for (results) |result| {
        const id = result.strField("tool_call_id") orelse return;
        const entry = positions.fetchRemove(id) orelse return;
        ordered[entry.value] = result;
    }
    @memcpy(results, ordered);
}

/// ``_normalize_tool_call_arguments``: call arguments as objects for templates; bad ones under ``_invalid_arguments``.
pub fn toolArguments(cx: *Cx, messages: Value) errors.Refused!Value {
    if (messages != .array) return messages;
    const out = try cx.a.alloc(Value, messages.array.len);
    for (messages.array, out) |message, *slot| {
        slot.* = message;
        const calls = message.get("tool_calls") orelse continue;
        if (calls != .array or calls.array.len == 0) continue;
        var touched = false;
        const new_calls = try cx.a.alloc(Value, calls.array.len);
        for (calls.array, new_calls) |call, *dst| {
            dst.* = call;
            const function = call.get("function") orelse continue;
            if (function != .object or !function.has("arguments")) continue;
            const args = function.get("arguments").?;
            if (args == .object) continue;
            var parsed: ?Value = args;
            if (args == .string and std.mem.trim(u8, args.string, " \t\r\n").len == 0) {
                parsed = .{ .object = try json.newObject(cx.a) }; // a call with no arguments, as clients spell it
            } else if (args == .string) {
                parsed = switch (try json.parseText(cx.a, args.string)) {
                    .ok => |v| v,
                    .err => null,
                };
            }
            if (parsed == null or parsed.? != .object) {
                const wrapped = try json.newObject(cx.a);
                try wrapped.put(cx.a, "_invalid_arguments", args);
                parsed = .{ .object = wrapped };
            }
            const fn_copy = try withField(cx, function.object, "arguments", parsed.?);
            dst.* = .{ .object = try withField(cx, call.object, "function", .{ .object = fn_copy }) };
            touched = true;
        }
        if (touched) slot.* = .{ .object = try withField(cx, message.object, "tool_calls", .{ .array = new_calls }) };
    }
    return .{ .array = out };
}

/// ``{"type": "text", "text": text}``: a chat content part.
pub fn textPart(a: std.mem.Allocator, text: []const u8) std.mem.Allocator.Error!Value {
    const p = try json.newObject(a);
    try p.put(a, "type", .{ .string = "text" });
    try p.put(a, "text", .{ .string = text });
    return .{ .object = p };
}

/// A short title request without tools (``is_title_request``): it yields to foreground turns.
pub fn isTitleRequest(messages: Value, has_tools: bool) bool {
    if (has_tools or messages != .array or messages.array.len == 0) return false;
    const first = messages.array[0];
    const role = first.get("role") orelse return false;
    if (role != .string or (!std.mem.eql(u8, role.string, "system") and !std.mem.eql(u8, role.string, "developer"))) return false;
    const text = first.get("content") orelse return false;
    if (text != .string) return false;
    var size: usize = 0;
    for (messages.array) |m| {
        const c = m.get("content");
        if (c == null or c.? != .string) return false;
        const s = c.?.string;
        if (s.len >= 4096 * 4) return false;
        size += if (isAscii(s)) s.len else (std.unicode.utf8CountCodepoints(s) catch s.len);
        if (size >= 4096) return false;
    }
    return std.ascii.findIgnoreCase(text.string, "title") != null;
}

test "a conversation with a user query stays byte-identical under the rule" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const messages = (try json.parse(cx.a,
        \\[{"role": "user", "content": "run it"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}}]}, {"role": "tool", "tool_call_id": "t1", "content": "42 rows"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "g", "arguments": {}}}]}, {"role": "tool", "tool_call_id": "t2", "content": "ok"}, {"role": "assistant", "content": "done"}]
    )).ok;
    const out = try normalize(&cx, messages, "system", true);
    // byte-identical: the same messages, in order, nothing gained
    try std.testing.expectEqualStrings(try json.stringify(cx.a, messages, .{ .ascii = false }), try json.stringify(cx.a, out, .{ .ascii = false }));
}

test "a conversation with no user query gains one placeholder turn after its last tool run" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const messages = (try json.parse(cx.a,
        \\[{"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}}]}, {"role": "tool", "tool_call_id": "t1", "content": "42 rows"}, {"role": "tool", "tool_call_id": "t2", "content": "ok"}]
    )).ok;
    const out = try normalize(&cx, messages, "system", true);
    try std.testing.expectEqual(@as(usize, 4), out.array.len);
    try std.testing.expectEqualStrings("tool", out.array[1].get("role").?.string);
    try std.testing.expectEqualStrings("42 rows", out.array[1].get("content").?.string); // the tool messages unchanged
    try std.testing.expectEqualStrings("tool", out.array[2].get("role").?.string);
    try std.testing.expectEqualStrings("ok", out.array[2].get("content").?.string);
    try std.testing.expectEqualStrings("user", out.array[3].get("role").?.string);
    try std.testing.expectEqualStrings("(tool results above)", out.array[3].get("content").?.string);
}

test "a user message whose content is wholly a tool block does not count as a query" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const user = try json.newObject(cx.a);
    try user.put(cx.a, "role", .{ .string = "user" });
    try user.put(cx.a, "content", .{ .string = "<tool_response>\ngot 42 rows\n</tool_response>" });
    const assistant = try json.newObject(cx.a);
    try assistant.put(cx.a, "role", .{ .string = "assistant" });
    try assistant.put(cx.a, "content", .{ .string = "" });
    const tool = try json.newObject(cx.a);
    try tool.put(cx.a, "role", .{ .string = "tool" });
    try tool.put(cx.a, "tool_call_id", .{ .string = "t1" });
    try tool.put(cx.a, "content", .{ .string = "done" });
    const messages: Value = .{ .array = try cx.a.dupe(Value, &.{ .{ .object = user }, .{ .object = assistant }, .{ .object = tool } }) };
    const out = try normalize(&cx, messages, "system", true);
    try std.testing.expectEqual(@as(usize, 4), out.array.len);
    try std.testing.expectEqualStrings("user", out.array[3].get("role").?.string);
    try std.testing.expectEqualStrings("(tool results above)", out.array[3].get("content").?.string);
}

test "a conversation keeps its shape when the template does not need the rule" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const messages = (try json.parse(cx.a,
        \\[{"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "f", "arguments": {}}}]}, {"role": "tool", "tool_call_id": "t1", "content": "42 rows"}]
    )).ok;
    const out = try normalize(&cx, messages, "system", false);
    try std.testing.expectEqual(@as(usize, 2), out.array.len);
    try std.testing.expectEqualStrings("assistant", out.array[0].get("role").?.string);
    try std.testing.expectEqualStrings("tool", out.array[1].get("role").?.string);
}

test "a call's arguments become objects: blank text is no arguments, bad text is kept under _invalid_arguments" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const messages = (try json.parse(cx.a,
        \\[{"role": "assistant", "content": null, "tool_calls": [
        \\ {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{\"q\": 1}"}},
        \\ {"id": "b", "type": "function", "function": {"name": "f", "arguments": ""}},
        \\ {"id": "c", "type": "function", "function": {"name": "f", "arguments": " \n"}},
        \\ {"id": "d", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        \\ {"id": "e", "type": "function", "function": {"name": "f", "arguments": "[1"}},
        \\ {"id": "g", "type": "function", "function": {"name": "f"}}]},
        \\ {"role": "tool", "tool_call_id": "a", "content": "one"}, {"role": "tool", "tool_call_id": "b", "content": "two"}]
    )).ok;
    const out = try toolArguments(&cx, messages);
    const calls = out.array[0].get("tool_calls").?.array;
    const want = [_][]const u8{ "{\"q\": 1}", "{}", "{}", "{}", "{\"_invalid_arguments\": \"[1\"}" };
    for (want, calls[0..5]) |w, call| {
        const args = call.get("function").?.get("arguments").?;
        try std.testing.expectEqualStrings(w, try json.stringify(cx.a, args, .{ .ascii = false }));
    }
    try std.testing.expect(calls[5].get("function").?.get("arguments") == null); // none sent, none added
    try std.testing.expectEqual(@as(usize, 3), out.array.len); // the tool results stay as they were, in order
    try std.testing.expectEqualStrings("two", out.array[2].get("content").?.string);
}

test "a user message with a PDF file content part normalizes into image_url parts or refuses with library name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var cx: Cx = .{ .a = arena.allocator() };
    const enc = std.base64.standard.Encoder;
    const b64 = try cx.a.alloc(u8, enc.calcSize(pdf.minimal_two_page_pdf.len));
    _ = enc.encode(b64, pdf.minimal_two_page_pdf);
    const req = try std.fmt.allocPrint(cx.a,
        \\[{{"role": "user", "content": [{{"type": "text", "text": "Analyze this PDF"}}, {{"type": "file", "file": {{"filename": "document.pdf", "file_data": "data:application/pdf;base64,{s}"}}}}]}}]
    , .{b64});
    const messages = (try json.parse(cx.a, req)).ok;
    var off_cx: Cx = .{ .a = cx.a };
    try std.testing.expectError(error.Refused, normalizeWith(&off_cx, messages, "system", false, .{ .images = true }));
    try std.testing.expect(std.mem.indexOf(u8, off_cx.message, "--vision-pdf") != null);
    const out1 = normalizeWith(&cx, messages, "system", false, .{ .images = true, .pdfs = true }) catch |err| {
        if (err == error.Refused) {
            try std.testing.expect(std.mem.indexOf(u8, cx.message, "libpdfium") != null or std.mem.indexOf(u8, cx.message, "pdfium") != null or std.mem.indexOf(u8, cx.message, "turbojpeg") != null);
            return;
        }
        return err;
    };
    const out2 = try normalizeWith(&cx, out1, "system", false, .{ .images = true, .pdfs = true });
    const content = out2.array[0].get("content").?.array;
    try std.testing.expectEqual(@as(usize, 3), content.len);
    try std.testing.expectEqualStrings("text", content[0].get("type").?.string);
    try std.testing.expectEqualStrings("image_url", content[1].get("type").?.string);
    try std.testing.expectEqualStrings("image_url", content[2].get("type").?.string);
}

test "messages zero-copy text part, stack parallel reorder, and SIMD isTitleRequest boundary" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var cx: Cx = .{ .a = a };
    const msgs = (try json.parse(a,
        \\[{"role":"system","content":"Generate a short TITLE"},{"role":"developer","content":"Be brief"},{"role":"user","content":[{"type":"text","text":"0123456789abcdef0123456789abcdef"}]}]
    )).ok;
    const norm = try normalize(&cx, msgs, "system", false);
    try std.testing.expectEqual(@as(usize, 2), norm.array.len);
    try std.testing.expectEqualStrings("Generate a short TITLE\n\nBe brief", norm.array[0].strField("content").?);
    try std.testing.expectEqualStrings("0123456789abcdef0123456789abcdef", norm.array[1].strField("content").?);
    try std.testing.expect(isTitleRequest(norm, false));
    try std.testing.expect(!isTitleRequest(norm, true));

    // UTF-8 multibyte below 4096 codepoints passes; 4096 ASCII bytes fails early.
    const utf8_msg = (try json.parse(a,
        \\[{"role":"system","content":"Make a title"},{"role":"user","content":"héllo 世界 0123456789abcdef"}]
    )).ok;
    try std.testing.expect(isTitleRequest(utf8_msg, false));
    const big: [4096]u8 = @splat('a');
    const big_o = try json.newObject(a);
    try big_o.put(a, "role", .{ .string = "system" });
    try big_o.put(a, "content", .{ .string = &big });
    const big_arr = try a.dupe(Value, &.{.{ .object = big_o }});
    try std.testing.expect(!isTitleRequest(.{ .array = big_arr }, false));

    // Stack-buffered orderParallelResults reorders <=32 parallel results to match call order.
    const par = (try json.parse(a,
        \\[{"role":"assistant","content":"","tool_calls":[{"id":"c1"},{"id":"c2"}]},{"role":"tool","tool_call_id":"c2","content":"second"},{"role":"tool","tool_call_id":"c1","content":"first"}]
    )).ok;
    try orderParallelResults(std.testing.allocator, par.array);
    try std.testing.expectEqualStrings("first", par.array[1].strField("content").?);
    try std.testing.expectEqualStrings("second", par.array[2].strField("content").?);
}
