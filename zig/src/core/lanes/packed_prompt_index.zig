//! Exact n-gram chains store one token per history position and packed references instead of copied keys.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Index = struct {
    tokens: []u32 = &.{},
    links: []u8 = &.{},
    heads: []u8 = &.{},
    len: usize = 0,
    ngram: usize = 0,
    width: usize = 3,

    pub fn deinit(x: *Index, a: Allocator) void {
        a.free(x.tokens);
        a.free(x.links);
        a.free(x.heads);
        x.* = .{};
    }

    pub fn clear(x: *Index) void {
        x.len = 0;
        @memset(x.heads, 0);
    }

    pub fn bytes(x: *const Index) usize {
        return x.tokens.len * @sizeOf(u32) + x.links.len + x.heads.len;
    }

    fn get(x: *const Index, data: []const u8, i: usize) u32 {
        const at = i * x.width;
        return if (x.width == 3) std.mem.readInt(u24, data[at..][0..3], .little) else std.mem.readInt(u32, data[at..][0..4], .little);
    }

    fn put(x: *const Index, data: []u8, i: usize, value: u32) void {
        const at = i * x.width;
        if (x.width == 3) std.mem.writeInt(u24, data[at..][0..3], @intCast(value), .little) else std.mem.writeInt(u32, data[at..][0..4], value, .little);
    }

    fn key(x: *const Index, position: usize) []const u32 {
        return x.tokens[position + 1 - x.ngram .. position + 1];
    }

    fn home(tokens: []const u32, mask: usize) usize {
        return @intCast(std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens)) & mask);
    }

    fn slot(x: *const Index, tokens: []const u32) usize {
        const mask = x.heads.len / x.width - 1;
        var i = home(tokens, mask);
        while (true) : (i = (i + 1) & mask) {
            const head = x.get(x.heads, i);
            if (head == 0 or std.mem.eql(u32, x.key(head - 1), tokens)) return i;
        }
    }

    fn indexPosition(x: *Index, position: usize) void {
        const i = x.slot(x.key(position));
        x.put(x.links, position, x.get(x.heads, i));
        x.put(x.heads, i, @intCast(position + 1));
    }

    fn copyChains(next: *Index, old: *const Index) void {
        const start = @min(old.len, old.ngram - 1) * old.width;
        const end = old.len * old.width;
        @memcpy(next.links[start..end], old.links[start..end]);
        if (next.heads.len == old.heads.len) {
            @memcpy(next.heads, old.heads);
            return;
        }
        if (old.width == 3) rehashHeads(u24, old, next.heads) else rehashHeads(u32, old, next.heads);
    }

    fn rehashHeads(comptime Int: type, old: *const Index, heads: []u8) void {
        const Packed = [@bitSizeOf(Int) / 8]u8;
        @memset(heads, 0);
        const slots = std.mem.bytesAsSlice(Packed, heads);
        const mask = slots.len - 1;
        // Old slots already represent distinct keys; links and their newest-first order don't change.
        for (std.mem.bytesAsSlice(Packed, old.heads)) |packed_head| {
            const head = std.mem.readInt(Int, &packed_head, .little);
            if (head == 0) continue;
            var i = home(old.key(head - 1), mask);
            while (std.mem.readInt(Int, &slots[i], .little) != 0) i = (i + 1) & mask;
            slots[i] = packed_head;
        }
    }

    /// Growth publishes only after all allocations succeed, preserving old chains on allocation failure.
    fn reserve(x: *Index, a: Allocator, ngram: usize, needed: usize) !void {
        if (needed <= x.tokens.len) return;
        if (needed > std.math.maxInt(u32)) return error.ContextTooLong;
        const grown = x.tokens.len +| (x.tokens.len / 2);
        const capacity = @min(std.math.maxInt(u32), @max(needed, grown));
        const width = positionWidth(capacity);
        const twice = std.math.mul(usize, capacity, 2) catch return error.ContextTooLong;
        const slots = std.math.ceilPowerOfTwo(usize, twice) catch return error.ContextTooLong;
        const link_bytes = std.math.mul(usize, capacity, width) catch return error.ContextTooLong;
        const head_bytes = std.math.mul(usize, slots, width) catch return error.ContextTooLong;
        const tokens = try a.alloc(u32, capacity);
        errdefer a.free(tokens);
        const links = try a.alloc(u8, link_bytes);
        errdefer a.free(links);
        const heads = try a.alloc(u8, head_bytes);
        errdefer a.free(heads);
        @memcpy(tokens[0..x.len], x.tokens[0..x.len]);
        var next: Index = .{ .tokens = tokens, .links = links, .heads = heads, .len = x.len, .ngram = ngram, .width = width };
        if (x.ngram == ngram and x.width == width) {
            next.copyChains(x);
        } else {
            @memset(heads, 0);
            var position = ngram - 1;
            while (position < next.len) : (position += 1) next.indexPosition(position);
        }
        x.deinit(a);
        x.* = next;
    }

    /// Retain original indexed token values even when a caller later edits an already indexed prefix.
    pub fn extend(x: *Index, a: Allocator, ngram: usize, history: []const u32) !void {
        std.debug.assert(ngram > 0 and ngram <= 8 and history.len >= x.len);
        try x.reserve(a, ngram, history.len);
        x.ngram = ngram;
        @memcpy(x.tokens[x.len..history.len], history[x.len..]);
        var position = @max(x.len, ngram - 1);
        while (position < history.len) : (position += 1) x.indexPosition(position);
        x.len = history.len;
    }

    pub fn cursor(x: *const Index, tokens: []const u32) Cursor {
        return .{ .index = x, .at = if (x.len < x.ngram) 0 else x.get(x.heads, x.slot(tokens)) };
    }
};

fn positionWidth(capacity: usize) usize {
    return if (capacity <= std.math.maxInt(u24)) 3 else 4;
}

test "packed prompt lookup: position widths preserve sentinels and the 24-bit boundary exactly" {
    try std.testing.expectEqual(@as(usize, 3), positionWidth(0xffffff));
    try std.testing.expectEqual(@as(usize, 4), positionWidth(0x1000000));
    var data: [8]u8 = @splat(0);
    for ([_]usize{ 3, 4 }) |width| {
        const index: Index = .{ .width = width };
        for ([_]u32{ 0, 1, 0xfffffe, 0xffffff }) |value| {
            index.put(&data, 1, value);
            try std.testing.expectEqual(value, index.get(&data, 1));
        }
        if (width == 4) for ([_]u32{ 0x1000000, 0xffffffff }) |value| {
            index.put(&data, 1, value);
            try std.testing.expectEqual(value, index.get(&data, 1));
        };
    }
}

test "packed prompt lookup: growing preserves all chain positions and their order" {
    const a = std.testing.allocator;
    const history = [_]u32{ 1, 2, 1, 2, 1, 3, 1, 2, 2, 3, 1, 2, 1, 3, 1, 2, 1, 2, 4, 1, 2 };
    for ([_]usize{ 1, 3, 8 }) |ngram| {
        var index: Index = .{};
        defer index.deinit(a);
        for (1..history.len + 1) |len| {
            try index.extend(a, ngram, history[0..len]);
            if (len < ngram) continue;
            for (0..len - ngram + 1) |start| {
                const key_tokens = history[start..][0..ngram];
                var cursor_ = index.cursor(key_tokens);
                var end = len;
                while (end >= ngram) : (end -= 1) {
                    if (std.mem.eql(u32, history[end - ngram .. end], key_tokens))
                        try std.testing.expectEqual(@as(?u32, @intCast(end - 1)), cursor_.next());
                }
                try std.testing.expectEqual(null, cursor_.next());
            }
        }
        const absent: [8]u32 = @splat(99);
        var missing = index.cursor(absent[0..ngram]);
        try std.testing.expectEqual(null, missing.next());
    }
}

/// Zero ends a chain; every other packed value is the exact position plus one.
pub const Cursor = struct {
    index: *const Index,
    at: u32,
    pub fn next(c: *Cursor) ?u32 {
        if (c.at == 0) return null;
        const position = c.at - 1;
        c.at = c.index.get(c.index.links, position);
        return position;
    }
};
