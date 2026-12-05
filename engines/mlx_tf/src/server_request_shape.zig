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

/// What /v1/chat/completions and /v1/completions dereference: `messages` (chat) and
/// `prompt` (completion), checked only when present — absence keeps the handler's own 400.
pub fn checkCompletion(obj: std.json.ObjectMap, is_chat: bool) ?Refusal {
    if (is_chat) {
        if (obj.get("messages")) |mv| {
            return checkMessages(mv, "messages must be an array", "each message must be an object", "message missing role", "message role must be a string");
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
