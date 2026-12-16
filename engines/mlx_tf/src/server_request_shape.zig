//! Request-shape gates for the HTTP handlers: everything the completion and
//! stream-parallel paths dereference is checked here, before any union-field access —
//! the same posture server_qwen4.zig's `check` gives the Qwen4 route, and the same 400s
//! vulkan_tf's request layer serves. Presence checks stay in the handlers where they
//! already are; these only refuse shapes that would panic downstream.
const std = @import("std");

/// A message to send back as `400 invalid_request_error`, or null when the shape is fine.
pub const Refusal = []const u8;

/// u32 sampling fields clamp instead of panicking on wider JSON integers (vulkan parity).
pub fn getJsonU32(obj: std.json.ObjectMap, key: []const u8, fallback: u32) u32 {
    const v = obj.get(key) orelse return fallback;
    return switch (v) {
        .integer => |i| if (i < 0) fallback else std.math.cast(u32, i) orelse std.math.maxInt(u32),
        else => fallback,
    };
}

/// Every message must be an object carrying a string `role`; content stays free-form.
fn checkMessages(val: std.json.Value, missing_array: Refusal, not_object: Refusal, no_role: Refusal, bad_role: Refusal) ?Refusal {
    if (val != .array) return missing_array;
    for (val.array.items) |item| {
        if (item != .object) return not_object;
        const role = item.object.get("role") orelse return no_role;
        if (role != .string) return bad_role;
    }
    return null;
}

/// Whether an image source carries its own bytes; the image loader opens every other source as a local path.
pub fn inlineImage(source: []const u8) bool {
    return std.mem.startsWith(u8, source, "data:");
}

/// The image source a chat content part names (`image_url` as a string or `{url}`, else `image`), if any.
pub fn imageSource(part: std.json.ObjectMap) ?[]const u8 {
    const kind = if (part.get("type")) |tv| (if (tv == .string) tv.string else "") else "";
    if (!std.mem.eql(u8, kind, "image_url") and !std.mem.eql(u8, kind, "image")) return null;
    if (part.get("image_url")) |iu| {
        if (iu == .string) return iu.string;
        if (iu == .object) if (iu.object.get("url")) |uv| if (uv == .string) return uv.string;
        return null;
    }
    if (part.get("image")) |iv| if (iv == .string) return iv.string;
    return null;
}

/// A server never opens a path its client names: every image part of a checked message array is a data: URI.
fn checkImageParts(messages: std.json.Value) ?Refusal {
    for (messages.array.items) |item| {
        const content = item.object.get("content") orelse continue;
        if (content != .array) continue;
        for (content.array.items) |part| {
            if (part != .object) continue;
            const source = imageSource(part.object) orelse continue;
            if (!inlineImage(source)) return "image_url must be a data: URI";
        }
    }
    return null;
}

/// What /v1/chat/completions and /v1/completions dereference: `messages` (chat) and
/// `prompt` (completion), checked only when present — absence keeps the handler's own 400.
pub fn checkCompletion(obj: std.json.ObjectMap, is_chat: bool) ?Refusal {
    if (is_chat) {
        if (obj.get("messages")) |mv| {
            if (checkMessages(mv, "messages must be an array", "each message must be an object", "message missing role", "message role must be a string")) |r| return r;
            return checkImageParts(mv);
        }
        return null;
    }
    if (obj.get("prompt")) |pv| {
        if (pv != .string) return "prompt must be a string";
    }
    return null;
}

/// What /v1/stream-parallel dereferences: `streams` plus the shared_/delta_ prompt fields.
pub fn checkStreamParallel(obj: std.json.ObjectMap) ?Refusal {
    if (obj.get("shared_messages")) |sm| {
        if (checkMessages(sm, "shared_messages must be an array", "each shared message must be an object", "shared message missing role", "shared message role must be a string")) |r| return r;
    }
    if (obj.get("shared_prompt")) |sp| {
        if (sp != .string) return "shared_prompt must be a string";
    }
    if (obj.get("streams")) |sv| {
        if (sv != .array) return "streams must be an array";
        for (sv.array.items) |item| {
            if (item != .object) return "each stream must be an object";
            const so = item.object;
            if (so.get("id")) |idv| {
                if (idv != .string) return "stream id must be a string";
            }
            if (so.get("delta_messages")) |dm| {
                if (checkMessages(dm, "delta_messages must be an array", "each delta message must be an object", "delta message missing role", "delta message role must be a string")) |r| return r;
            }
            if (so.get("delta_prompt")) |dp| {
                if (dp != .string) return "delta_prompt must be a string";
            }
        }
    }
    return null;
}
