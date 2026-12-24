//! Which Parse graph a config.json names, from std.json alone so the 3.5 admission can name v1.2/2.0 too.
const std = @import("std");
const Value = std.json.Value;

pub const model_type = "nemotron_parse";

/// 3.5's causal visual prefix, v1.2/2.0's cross-attention, both claimed at once, or another model.
pub const Graph = enum { causal_prefix, cross_attention, conflicting, other };

pub fn detect(root: std.json.ObjectMap) Graph {
    const mt = root.get("model_type") orelse return .other;
    if (mt != .string or !std.mem.eql(u8, mt.string, model_type)) return .other;
    const legacy = isTrue(root.get("legacy_causal_vision_prefix"));
    var cross = root.get("text_config") != null or root.get("vision_config") != null;
    if (root.get("decoder")) |d| if (d == .object and isTrue(d.object.get("add_cross_attention"))) {
        cross = true;
    };
    if (legacy) return if (cross) .conflicting else .causal_prefix;
    if (isTrue(root.get("is_encoder_decoder"))) cross = true;
    return if (cross) .cross_attention else .causal_prefix;
}

/// detect on config.json text; anything that is not a JSON object is `.other`.
pub fn detectText(a: std.mem.Allocator, bytes: []const u8) std.mem.Allocator.Error!Graph {
    const doc = std.json.parseFromSlice(Value, a, bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return .other,
    };
    defer doc.deinit();
    return if (doc.value == .object) detect(doc.value.object) else .other;
}

fn isTrue(v: ?Value) bool {
    const x = v orelse return false;
    return x == .bool and x.bool;
}
