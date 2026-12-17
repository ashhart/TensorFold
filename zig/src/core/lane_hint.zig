//! Per-request ownership of a non-binding grammar matcher on every native lane host.
const std = @import("std");
const lanes = @import("lanes");
const Request = @import("engine_request.zig").Request;
const Hint = lanes.draft_hint.Hint;

pub fn open(a: std.mem.Allocator, r: *const Request) !?*Hint {
    if (!r.drafts or r.structure != null) return null;
    const spec = r.draft_hint orelse return null;
    const matcher = spec.compiled.matcher() catch return null;
    errdefer matcher.free();
    const hint = try a.create(Hint);
    hint.* = .init(matcher.rules(), spec.after, .{});
    return hint;
}

pub fn close(a: std.mem.Allocator, hint: ?*Hint) void {
    if (hint) |h| {
        h.deinit();
        a.destroy(h);
    }
}
