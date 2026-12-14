const std = @import("std");
const cfg = @import("config.zig");
const graph = @import("graph.zig");
const Geometry = @import("hybrid_graph").Geometry;

pub const Plan = struct {
    storage: [cfg.max_layers]graph.Layer = undefined,
    layout: ?Geometry = null,
    owner: ?*const cfg.Config = null,
    ids: [128]u32 = undefined,

    // Each engine owns one immutable config and serializes use of its forward arena.
    pub fn geometry(self: *Plan, c: *const cfg.Config) !Geometry {
        if (self.owner == c) {
            if (self.layout) |g| {
                if (g.layers.ptr == self.storage[0..].ptr) return g;
            }
        }
        self.owner = null;
        const g = try graph.geometry(c, try graph.layers(c, &self.storage));
        self.layout = g;
        self.owner = c;
        return g;
    }

    pub fn gather(self: *Plan, a: std.mem.Allocator, items: anytype, count: usize) ![]u32 {
        const out = if (count <= self.ids.len) self.ids[0..count] else try a.alloc(u32, count);
        errdefer self.release(a, out);
        var off: usize = 0;
        for (items) |item| {
            if (item.tokens.len > count - off) return error.WrongTokenCount;
            @memcpy(out[off..][0..item.tokens.len], item.tokens);
            off += item.tokens.len;
        }
        if (off != count) return error.WrongTokenCount;
        return out;
    }

    pub fn release(self: *Plan, a: std.mem.Allocator, tokens: []u32) void {
        if (tokens.len > self.ids.len) return a.free(tokens);
        std.crypto.secureZero(u32, tokens);
    }
};
