const std = @import("std");
const Io = std.Io;
const format = @import("format.zig");
const pool_mod = @import("pool.zig");
const Family = pool_mod.Family;
const PageStore = @import("pagestore.zig").PageStore;

/// Where a restore puts rows: per family, the family-tensor page of each of the slot's logical pages.
pub const ReadSink = struct {
    store: PageStore,
    families: []const Family,
    page: u32,
    world: u32,
    rank: u32,
    /// per family: family-tensor pages for logical pages [0, npages)
    pages: []const []const u32,
};

/// Owned (this rank's) logical pages of family f in [first, k): the file's index of logical page k.
pub fn ownedIn(f: Family, sink: *const ReadSink, first: u32, k: u32) u32 {
    if (!(f.split and sink.world > 1)) return k - first;
    var by: [pool_mod.max_world]u32 = undefined;
    pool_mod.span(first, k, sink.world, &by);
    return by[sink.rank];
}

/// The logical page of a family's j-th stored page of a file that starts at first.
pub fn logicalOf(f: Family, sink: *const ReadSink, first: u32, j: u32) u32 {
    if (!(f.split and sink.world > 1)) return first + j;
    const w = sink.world;
    const r0 = first + (sink.rank + w - first % w) % w; // the first owned logical page at or after first
    return r0 + j * w;
}

/// Copies a checked pool chunk's pages that fall in [lo, hi) into the sink's pages, serialized on `store_mu`.
pub fn drain(
    s: *const format.Seg,
    chunk: u32,
    data: []const u8,
    ext_first: u32,
    ext_lo: u32,
    ext_hi: u32,
    sink: *const ReadSink,
    io: Io,
    store_mu: *Io.Mutex,
) !void {
    const fam = sink.families[s.family];
    const pb: u32 = @intCast(fam.pageBytes(sink.page));
    const kpp = s.chunk / pb;
    const skip = ownedIn(fam, sink, ext_first, ext_lo);
    const end = ownedIn(fam, sink, ext_first, ext_hi);
    const a = @max(chunk * kpp, skip);
    const b = @min(chunk * kpp + @as(u32, @intCast(data.len / pb)), end);
    if (a >= b) return;
    var list: [512]u32 = undefined;
    var n: u32 = 0;
    var j = a;
    store_mu.lockUncancelable(io);
    defer store_mu.unlock(io);
    while (j < b) : (j += 1) {
        list[n] = sink.pages[s.family][logicalOf(fam, sink, ext_first, j)];
        n += 1;
        if (n == list.len or j + 1 == b) {
            const first = j + 1 - n;
            try sink.store.write(s.family, list[0..n], data[(first - chunk * kpp) * pb ..][0 .. n * pb]);
            n = 0;
        }
    }
}
