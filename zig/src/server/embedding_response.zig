//! Completed vectors retain their full-width stride while optional MRL crops and encodings stay row independent.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const Parsed = @import("embedding_request.zig").Parsed;

fn itemIsEmpty(parsed: Parsed, idx: usize) bool {
    if (parsed.items.len > 0) return switch (parsed.items[idx]) {
        .text => |sp| sp.end <= sp.start,
        else => false,
    };
    if (idx < parsed.ends.len) {
        const prev: u32 = if (idx == 0) 0 else parsed.ends[idx - 1];
        return parsed.ends[idx] <= prev;
    }
    return false;
}

pub const unset_tokens: u32 = std.math.maxInt(u32);

fn resolveUsageTokens(cx: *errors.Cx, parsed: Parsed, n: usize, engine_tokens: ?[]const u32) errors.Refused!usize {
    if (engine_tokens) |et| {
        if (et.len != n) return cx.fail(.server, "invalid embedding token usage shape", .{});
        var any_written = false;
        var first_unset: ?usize = null;
        var first_zero: ?usize = null;
        var total: usize = 0;
        for (et, 0..) |c, idx| {
            if (c == unset_tokens) {
                if (first_unset == null) first_unset = idx;
            } else if (c == 0) {
                any_written = true;
                if (first_zero == null) first_zero = idx;
            } else {
                any_written = true;
                total = std.math.add(usize, total, c) catch return cx.refuse("embedding token usage overflows");
            }
        }
        if (any_written) {
            if (first_unset) |u| {
                return cx.fail(.server, "embedding engine returned partial token usage at index {d}", .{u});
            }
            if (first_zero) |z| {
                if (itemIsEmpty(parsed, z))
                    return cx.fail(.request, "embedding input at index {d} has zero tokens", .{z});
                return cx.fail(.server, "embedding engine returned partial token usage at index {d}", .{z});
            }
            return total;
        }
    }
    if (parsed.items.len > 0 and parsed.prompt_tokens == 0)
        return cx.fail(.server, "multimodal embedding request is missing prompt_tokens", .{});
    return if (parsed.items.len > 0) parsed.prompt_tokens else if (parsed.prompt_tokens > 0) parsed.prompt_tokens else parsed.tokens.len;
}

pub fn encode(cx: *errors.Cx, model: []const u8, parsed: Parsed, output: []f32) errors.Refused!json.Value {
    return encodeWithTokens(cx, model, parsed, output, null);
}

pub fn encodeWithTokens(
    cx: *errors.Cx,
    model: []const u8,
    parsed: Parsed,
    output: []f32,
    engine_tokens: ?[]const u32,
) errors.Refused!json.Value {
    const full: usize = parsed.full_dimensions;
    const wanted: usize = parsed.dimensions;
    const n = if (parsed.count > 0) parsed.count else parsed.ends.len;
    const usage_tokens = try resolveUsageTokens(cx, parsed, n, engine_tokens);
    const size = std.math.mul(usize, n, full) catch return cx.refuse("embedding output size overflows");
    if (full == 0 or wanted == 0 or wanted > full or output.len != size)
        return cx.fail(.server, "invalid embedding output shape", .{});
    for (output) |value| if (!std.math.isFinite(value)) return cx.fail(.server, "embedding output is not finite", .{});
    const data = try cx.a.alloc(json.Value, n);
    for (data, 0..) |*item, i| {
        const values = output[i * full ..][0..wanted];
        if (wanted < full) api.embedding_vector.normalize(values) catch return cx.fail(.server, "embedding truncation has no finite nonzero norm", .{});
        const encoded: json.Value = switch (parsed.format) {
            .float => blk: {
                const array = try cx.a.alloc(json.Value, wanted);
                for (array, values) |*slot, value| slot.* = .{ .float = value };
                break :blk .{ .array = array };
            },
            .base64 => blk: {
                const byte_count = std.math.mul(usize, wanted, 4) catch return cx.fail(.server, "embedding encoding size overflows", .{});
                const bytes = try cx.a.alloc(u8, byte_count);
                for (values, 0..) |value, col| std.mem.writeInt(u32, bytes[col * 4 ..][0..4], @bitCast(value), .little);
                const encoder = std.base64.standard.Encoder;
                const text = try cx.a.alloc(u8, encoder.calcSize(bytes.len));
                break :blk .{ .string = encoder.encode(text, bytes) };
            },
        };
        const object = try json.newObject(cx.a);
        try object.put(cx.a, "object", .{ .string = "embedding" });
        try object.put(cx.a, "index", try json.intValue(cx.a, i));
        try object.put(cx.a, "embedding", encoded);
        item.* = .{ .object = object };
    }
    const usage = try json.newObject(cx.a);
    try usage.put(cx.a, "prompt_tokens", try json.intValue(cx.a, usage_tokens));
    try usage.put(cx.a, "total_tokens", try json.intValue(cx.a, usage_tokens));
    const result = try json.newObject(cx.a);
    try result.put(cx.a, "object", .{ .string = "list" });
    try result.put(cx.a, "data", .{ .array = data });
    try result.put(cx.a, "model", .{ .string = model });
    try result.put(cx.a, "usage", .{ .object = usage });
    return .{ .object = result };
}
