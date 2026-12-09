//! Ling-3.2-flash's config.json: the Ling-3.1 text model under text_config, and the 3D rope for pictures and video.
const std = @import("std");
const config = @import("config.zig");
const ObjectMap = std.json.ObjectMap;

/// Ling-3.2 wraps the same text model for images and video: its fields sit under text_config.
pub fn wraps(top: ObjectMap) bool {
    return archIs(top, "BailingMoeV3VLForConditionalGeneration") and std.mem.eql(u8, modelType(top), "bailing_moe_v3_vl");
}

/// The object holding the text model's fields; refuses a checkpoint that is neither Ling-3.1 nor Ling-3.2.
pub fn textModel(top: ObjectMap, vl: bool, why: *config.Why) !ObjectMap {
    const tv = if (vl) top.get("text_config") else null;
    if (vl and (tv == null or tv.? != .object)) {
        why.set("bailing_moe_v3_vl without a text_config object", .{});
        return error.BadConfig;
    }
    const o = if (vl) tv.?.object else top;
    if (!(vl or archIs(o, "BailingMoeV3ForCausalLM")) or !std.mem.eql(u8, modelType(o), "bailing_hybrid")) {
        why.set("not a Ling-3.1 or 3.2 checkpoint: model_type bailing_hybrid, or bailing_moe_v3_vl around it", .{});
        return error.NotLing;
    }
    return o;
}

/// Ling-3.2's 3D rope for images and video; text takes one position in all three, which is the plain rope.
pub fn mropeSection(o: ObjectMap, c: *const config.Config, why: *config.Why) !void {
    const v = o.get("mrope_section") orelse return;
    if (v == .null) return;
    var sum: i64 = 0;
    const ok = v == .array and v.array.items.len == 3 and for (v.array.items) |x| {
        if (x != .integer or x.integer < 0) break false;
        sum += x.integer;
    } else true;
    if (!ok or sum != c.rope_dim / 2) {
        why.set("mrope_section must be three sections over the {d} rope column pairs", .{c.rope_dim / 2});
        return error.RopeScaling;
    }
}

fn archIs(o: ObjectMap, name: []const u8) bool {
    const a = o.get("architectures") orelse return false;
    return a == .array and a.array.items.len == 1 and a.array.items[0] == .string and std.mem.eql(u8, a.array.items[0].string, name);
}

fn modelType(o: ObjectMap) []const u8 {
    const v = o.get("model_type") orelse return "";
    return if (v == .string) v.string else "";
}
