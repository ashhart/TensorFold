//! Muse Glimmer's chat template is given a request's json_object / json_schema ``response_format``, unchanged.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;
const Value = json.Value;

/// Whether config.json's ``model_type`` names Muse Glimmer (the family's text and multimodal types).
pub fn named(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "muse_glimmer") or std.mem.eql(u8, model_type, "muse_glimmer_text");
}

/// The ``response_format`` its template reads: a json_object or json_schema one as sent; otherwise null.
pub fn forwarded(rf: ?Value) ?Value {
    const v = rf orelse return null;
    if (v != .object) return null;
    return if (v.typeIs("json_object") or v.typeIs("json_schema")) v else null;
}

/// Puts ``response_format`` into a Jinja render's context when `on` and the request has one to forward.
pub fn put(a: Allocator, context: *std.json.ObjectMap, on: bool, rf: ?Value) Allocator.Error!void {
    if (!on) return;
    const v = forwarded(rf) orelse return;
    try context.put(a, "response_format", try @import("hf_text.zig").toStd(a, v));
}
