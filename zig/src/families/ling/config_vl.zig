//! Ling-3.2-flash's vision wrapper: what its text_config adds to Ling-3.1's text model.
const std = @import("std");
const config = @import("config.zig");

/// The 3D rope for images and video; text takes one position in all three sections, which is the plain rope.
pub fn mropeSection(o: std.json.ObjectMap, c: *const config.Config, why: *config.Why) !void {
    const v = o.get("mrope_section") orelse return;
    if (v == .null) return;
    const pairs = c.rope_dim / 2;
    var sum: i64 = 0;
    const ok = v == .array and v.array.items.len == 3 and for (v.array.items) |x| {
        if (x != .integer or x.integer < 0 or x.integer > pairs) break false;
        sum += x.integer;
    } else true;
    if (!ok or sum != pairs) {
        why.set("mrope_section must be three sections over the {d} rope column pairs", .{pairs});
        return error.RopeScaling;
    }
}
