//! An indexed copy drafter over the verified tokens: copyDrafts' answer from one lookup per length, plus the skip rule.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// Lengths 1..max_len are indexed: copyDrafts' suffixes reach `copy_max`, the skip rule's are `skip_len` long.
pub const max_len = 10;
pub const copy_max = 8;
pub const skip_len = 10;
pub const skip_min_continuation = 6;

/// The most verified tokens one index holds; every byte it uses is reserved when it opens.
pub const max_limit: usize = 1 << 22;

/// A map key is a window's end; its bytes are the `len` tokens before it, so equal windows share one entry.
const Ctx = struct {
    tokens: []const u32,
    len: usize,

    fn window(c: Ctx, end: u32) []const u32 {
        return c.tokens[end - c.len .. end];
    }

    pub fn hash(c: Ctx, end: u32) u64 {
        return hashWindow(c.window(end));
    }

    pub fn eql(c: Ctx, a: u32, b: u32) bool {
        return std.mem.eql(u32, c.window(a), c.window(b));
    }
};

/// Looks a window up by its tokens.
const Adapt = struct {
    ctx: Ctx,

    pub fn hash(_: Adapt, key: []const u32) u64 {
        return hashWindow(key);
    }

    pub fn eql(a: Adapt, key: []const u32, end: u32) bool {
        return std.mem.eql(u32, key, a.ctx.window(end));
    }
};

fn hashWindow(w: []const u32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(w));
}

/// Each window's value is the latest end it was seen at.
const Map = std.HashMapUnmanaged(u32, u32, Ctx, std.hash_map.default_max_load_percentage);

pub const Index = struct {
    tokens: []u32,
    n: usize = 0,
    maps: [max_len]Map = @splat(.empty),

    /// Reserves room for `limit` tokens and their windows; a refused allocation frees what was taken.
    pub fn init(gpa: Allocator, limit: usize) (Allocator.Error || error{IndexLimit})!Index {
        if (limit == 0 or limit > max_limit) return error.IndexLimit;
        var x: Index = .{ .tokens = try gpa.alloc(u32, limit) };
        errdefer x.deinit(gpa);
        for (&x.maps, 1..) |*m, len| try m.ensureTotalCapacityContext(gpa, @intCast(limit), x.ctx(len));
        return x;
    }

    pub fn deinit(x: *Index, gpa: Allocator) void {
        for (&x.maps) |*m| m.deinit(gpa);
        gpa.free(x.tokens);
        x.* = undefined;
    }

    fn ctx(x: *const Index, len: usize) Ctx {
        return .{ .tokens = x.tokens, .len = len };
    }

    pub fn history(x: *const Index) []const u32 {
        return x.tokens[0..x.n];
    }

    /// One verified token: every window ending just before it becomes a match copyDrafts would find. Never allocates.
    pub fn append(x: *Index, token: u32) error{IndexFull}!void {
        if (x.n == x.tokens.len) return error.IndexFull;
        x.tokens[x.n] = token;
        x.n += 1;
        const end = x.n - 1;
        for (&x.maps, 1..) |*m, len| {
            if (end < len) break;
            const got = m.getOrPutAssumeCapacityAdapted(x.tokens[end - len .. end], Adapt{ .ctx = x.ctx(len) });
            if (!got.found_existing) got.key_ptr.* = @intCast(end);
            got.value_ptr.* = @intCast(end);
        }
    }

    /// Verified tokens, all of them or, past the limit, none.
    pub fn appendSlice(x: *Index, tokens: []const u32) error{IndexFull}!void {
        if (tokens.len > x.tokens.len - x.n) return error.IndexFull;
        for (tokens) |t| x.append(t) catch unreachable;
    }

    /// The latest end before the newest token at which the last `len` tokens were seen.
    fn latest(x: *const Index, len: usize) ?usize {
        if (x.n < len + 1) return null;
        const suffix = x.tokens[x.n - len .. x.n];
        const end = x.maps[len - 1].getAdapted(suffix, Adapt{ .ctx = x.ctx(len) }) orelse return null;
        return end;
    }

    fn copyFrom(x: *const Index, end: usize, out: []u32) usize {
        const k = @min(out.len, x.n - end);
        @memcpy(out[0..k], x.tokens[end .. end + k]);
        return k;
    }

    /// drafts.copyDrafts(history(), min, out), token for token, from at most `copy_max` lookups.
    pub fn copy(x: *const Index, min: usize, out: []u32) usize {
        const n = x.n;
        if (n < min + 1) return 0;
        var len: usize = @min(copy_max, n - 1);
        while (len >= min) : (len -= 1) {
            if (len == 0) return x.copyFrom(n - 1, out);
            if (x.latest(len)) |end| return x.copyFrom(end, out);
        }
        return 0;
    }

    /// Skips the MTP chain: the last `skip_len` tokens' latest match with `skip_min_continuation` after it; else null.
    pub fn skip(x: *const Index, out: []u32) ?usize {
        if (out.len == 0) return null;
        const end = x.latest(skip_len) orelse return null;
        if (x.n - end < skip_min_continuation) return null;
        return x.copyFrom(end, out);
    }
};
