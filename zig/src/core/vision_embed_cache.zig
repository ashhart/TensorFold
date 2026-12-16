//! Opt-in host-RAM LRU of merged vision embeddings, content-keyed by SHA-256 over the image and how it was encoded.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Allocator = std.mem.Allocator;

pub const Digest = [Sha256.digest_length]u8;

/// Domain tag hashed ahead of every key, so no other SHA-256 in the tree can name an entry.
pub const domain = "tensorfold.vision-embedding.v1\x00";

/// What one merged embedding was computed from: the raw image bytes, the model and preprocessor, the target size.
pub const Source = struct {
    image: []const u8,
    model: Digest,
    preprocessor: Digest,
    width: u32,
    height: u32,
};

/// A source's digest plus its fixed-size fields, which a hit must also match (a guard beyond SHA-256).
pub const Key = struct {
    digest: Digest,
    image_len: u64,
    model: Digest,
    preprocessor: Digest,
    width: u32,
    height: u32,

    /// SHA-256 of domain, u64le image length, image bytes, model digest, preprocessor digest, u32le width and height.
    pub fn of(s: Source) Key {
        var h = Sha256.init(.{});
        h.update(domain);
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, s.image.len, .little);
        h.update(&len);
        h.update(s.image);
        h.update(&s.model);
        h.update(&s.preprocessor);
        var size: [8]u8 = undefined;
        std.mem.writeInt(u32, size[0..4], s.width, .little);
        std.mem.writeInt(u32, size[4..8], s.height, .little);
        h.update(&size);
        return .{ .digest = h.finalResult(), .image_len = s.image.len, .model = s.model, .preprocessor = s.preprocessor, .width = s.width, .height = s.height };
    }

    fn same(a: Key, b: Key) bool {
        return std.mem.eql(u8, &a.digest, &b.digest) and a.image_len == b.image_len and std.mem.eql(u8, &a.model, &b.model) and
            std.mem.eql(u8, &a.preprocessor, &b.preprocessor) and a.width == b.width and a.height == b.height;
    }
};

pub const Element = enum {
    bf16,
    f16,
    f32,

    pub fn size(e: Element) usize {
        return switch (e) {
            .bf16, .f16 => 2,
            .f32 => 4,
        };
    }
};

/// Rows (vision tokens after merging) by columns (the text model's hidden width) of one element type.
pub const Shape = struct {
    rows: u32,
    cols: u32,
    element: Element,

    pub fn bytes(s: Shape) !usize {
        if (s.rows == 0 or s.cols == 0) return error.EmptyEmbedding;
        return std.math.mul(usize, try std.math.mul(usize, s.rows, s.cols), s.element.size());
    }
};

/// Payload copies are aligned for any element view and SIMD reads.
pub const alignment: std.mem.Alignment = .@"64";

/// A cached embedding, borrowed: valid until the next put, remove, clear or deinit unless pinned.
pub const Hit = struct {
    key: Digest,
    shape: Shape,
    bytes: []align(alignment.toByteUnits()) const u8,
};

pub const Outcome = enum {
    /// Copied in; older unpinned entries may have been evicted to make room.
    stored,
    /// The same key already held these exact bytes; it is now the most recent.
    present,
    /// The cache is off (budget 0, the default).
    disabled,
    /// One entry's charge exceeds the whole budget.
    too_large,
    /// Pinned entries hold too much of the budget; nothing was evicted.
    no_room,
};

pub const Options = struct {
    /// Host bytes the cache may charge; 0 keeps it off.
    budget_bytes: usize = 0,
};

pub const Stats = struct { hits: u64 = 0, misses: u64 = 0, stored: u64 = 0, evicted: u64 = 0, refused: u64 = 0 };

const Entry = struct {
    key: Key,
    shape: Shape,
    bytes: []align(alignment.toByteUnits()) u8,
    pins: u32 = 0,
    newer: ?*Entry = null,
    older: ?*Entry = null,
};

/// Bytes charged per entry beyond its payload: the record and its index slot.
pub const entry_overhead: usize = @sizeOf(Entry) + @sizeOf(Digest) + @sizeOf(*Entry);

/// The budget's charge for a payload of `len` bytes.
pub fn charge(len: usize) usize {
    return len +| entry_overhead;
}

pub const Cache = struct {
    a: Allocator,
    budget: usize,
    used: usize = 0,
    index: std.AutoHashMapUnmanaged(Digest, *Entry) = .empty,
    newest: ?*Entry = null,
    oldest: ?*Entry = null,
    stats: Stats = .{},

    pub fn init(a: Allocator, o: Options) Cache {
        return .{ .a = a, .budget = o.budget_bytes };
    }

    pub fn deinit(c: *Cache) void {
        var e = c.newest;
        while (e) |x| {
            e = x.older;
            c.free(x);
        }
        c.index.deinit(c.a);
        c.* = undefined;
    }

    pub fn enabled(c: *const Cache) bool {
        return c.budget > 0;
    }

    pub fn count(c: *const Cache) usize {
        return c.index.count();
    }

    /// Copy `embedding` in under `s`'s key, evicting least recently used unpinned entries until the charge fits.
    pub fn put(c: *Cache, s: Source, shape: Shape, embedding: []const u8) !Outcome {
        if (!c.enabled()) return .disabled;
        return c.putKeyed(Key.of(s), shape, embedding);
    }

    /// As put, with a key the caller already computed by Key.of.
    pub fn putKeyed(c: *Cache, k: Key, shape: Shape, embedding: []const u8) !Outcome {
        if (!c.enabled()) return .disabled;
        if (try shape.bytes() != embedding.len) return error.ShapeMismatch;
        if (c.index.get(k.digest)) |e| {
            if (!Key.same(e.key, k)) return error.DigestCollision;
            if (!std.meta.eql(e.shape, shape) or !std.mem.eql(u8, e.bytes, embedding)) return error.KeyConflict;
            c.touch(e);
            return .present;
        }
        const need = charge(embedding.len);
        if (need > c.budget) {
            c.stats.refused += 1;
            return .too_large;
        }
        if (c.reclaimable() < c.used +| need -| c.budget) {
            c.stats.refused += 1;
            return .no_room;
        }
        // Every allocation precedes the first eviction, so a failure leaves the cache as it was.
        const copy = try c.a.alignedAlloc(u8, alignment, embedding.len);
        errdefer c.a.free(copy);
        const e = try c.a.create(Entry);
        errdefer c.a.destroy(e);
        try c.index.ensureUnusedCapacity(c.a, 1);
        @memcpy(copy, embedding);
        e.* = .{ .key = k, .shape = shape, .bytes = copy };
        var at = c.oldest;
        while (c.used + need > c.budget) {
            const victim = at.?;
            at = victim.newer;
            if (victim.pins == 0) c.evict(victim);
        }
        c.index.putAssumeCapacityNoClobber(k.digest, e);
        c.link(e);
        c.used += need;
        c.stats.stored += 1;
        return .stored;
    }

    /// The embedding for `s`, now the most recent, or null on a miss.
    pub fn find(c: *Cache, s: Source) ?Hit {
        const e = c.lookup(s) orelse return null;
        c.touch(e);
        return hit(e);
    }

    /// As find, and the entry stays out of eviction until unpin.
    pub fn pin(c: *Cache, s: Source) ?Hit {
        const e = c.lookup(s) orelse return null;
        c.touch(e);
        e.pins += 1;
        return hit(e);
    }

    pub fn unpin(c: *Cache, key: Digest) void {
        const e = c.index.get(key) orelse unreachable;
        std.debug.assert(e.pins > 0);
        e.pins -= 1;
    }

    /// Drop `s`'s entry unless pinned; true when it was dropped.
    pub fn remove(c: *Cache, s: Source) bool {
        if (!c.enabled()) return false;
        const k = Key.of(s);
        const e = c.index.get(k.digest) orelse return false;
        if (!Key.same(e.key, k) or e.pins > 0) return false;
        c.evict(e);
        return true;
    }

    /// Drop every unpinned entry.
    pub fn clear(c: *Cache) void {
        var e = c.oldest;
        while (e) |x| {
            e = x.newer;
            if (x.pins == 0) c.evict(x);
        }
    }

    /// Recency order, newest first: the digests a test or a report can walk.
    pub fn order(c: *const Cache, out: []Digest) []Digest {
        var n: usize = 0;
        var e = c.newest;
        while (e) |x| : (e = x.older) {
            if (n == out.len) break;
            out[n] = x.key.digest;
            n += 1;
        }
        return out[0..n];
    }

    fn lookup(c: *Cache, s: Source) ?*Entry {
        if (!c.enabled()) return null;
        const k = Key.of(s);
        const e = c.index.get(k.digest) orelse {
            c.stats.misses += 1;
            return null;
        };
        if (!Key.same(e.key, k)) {
            c.stats.misses += 1;
            return null;
        }
        c.stats.hits += 1;
        return e;
    }

    fn hit(e: *const Entry) Hit {
        return .{ .key = e.key.digest, .shape = e.shape, .bytes = e.bytes };
    }

    fn reclaimable(c: *const Cache) usize {
        var n: usize = 0;
        var e = c.oldest;
        while (e) |x| : (e = x.newer) {
            if (x.pins == 0) n += charge(x.bytes.len);
        }
        return n;
    }

    fn unlink(c: *Cache, e: *Entry) void {
        if (e.newer) |n| n.older = e.older else c.newest = e.older;
        if (e.older) |o| o.newer = e.newer else c.oldest = e.newer;
        e.newer = null;
        e.older = null;
    }

    fn link(c: *Cache, e: *Entry) void {
        e.older = c.newest;
        e.newer = null;
        if (c.newest) |n| n.newer = e else c.oldest = e;
        c.newest = e;
    }

    fn touch(c: *Cache, e: *Entry) void {
        if (c.newest == e) return;
        c.unlink(e);
        c.link(e);
    }

    fn evict(c: *Cache, e: *Entry) void {
        std.debug.assert(e.pins == 0);
        c.unlink(e);
        std.debug.assert(c.index.remove(e.key.digest));
        c.used -= charge(e.bytes.len);
        c.stats.evicted += 1;
        c.free(e);
    }

    fn free(c: *Cache, e: *Entry) void {
        c.a.free(e.bytes);
        c.a.destroy(e);
    }
};

test {
    _ = @import("vision_embed_cache_test.zig");
}
