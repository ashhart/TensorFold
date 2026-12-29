//! Select a compatible learned state before the disk read.
const std = @import("std");

pub fn best(comptime T: type, items: []const T, prompt: []const u32, starts: []const u32, planned: bool, longer_than: u32) ?*const T {
    return bestWhere(T, items, prompt, starts, planned, longer_than, {}, acceptAll);
}

pub fn bestWhere(comptime T: type, items: []const T, prompt: []const u32, starts: []const u32, planned: bool, longer_than: u32, ctx: anytype, comptime accepts: anytype) ?*const T {
    var out: ?*const T = null;
    for (items) |*x| {
        if (x.at <= longer_than or x.tokens.len > prompt.len or x.at >= prompt.len or !accepts(ctx, x.at)) continue;
        if (out != null and x.at <= out.?.at) continue;
        if (!std.mem.eql(u32, prompt[0..x.tokens.len], x.tokens)) continue;
        if (planned and !sameBelow(starts, x.starts, x.at)) continue;
        out = x;
    }
    return out;
}

fn acceptAll(_: void, _: u32) bool {
    return true;
}

fn sameBelow(starts: []const u32, learned: []const u32, at: u32) bool {
    var n: usize = 0;
    while (n < starts.len and starts[n] < at) : (n += 1) {}
    return std.mem.eql(u32, starts[0..n], learned) and std.mem.indexOfScalar(u32, starts, at) != null;
}
