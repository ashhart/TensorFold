//! What a load reads and in which order: each unit's tensors as aligned chunks, units as a forward needs them.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

/// Every read's file offset and buffer alignment, as direct_io's: macOS's F_NOCACHE takes whole 16 KiB pages.
pub const alignment = if (builtin.os.tag == .macos) 16384 else 4096;

/// One tensor's bytes in a file. `unit` is the first whose launches read it, which need not be its name's layer.
pub const Extent = struct { unit: u32, file: u32, offset: u64, len: u64 };

/// One read: `len` bytes at `offset` of `file`, to `at` in its unit's buffer; `offset` and `at` are aligned.
pub const Chunk = struct {
    unit: u32,
    file: u32,
    offset: u64,
    len: usize,
    at: usize,

    /// The buffer bytes the read may write: an aligned read goes on to the end of its last block.
    pub fn room(c: Chunk) usize {
        return std.mem.alignForward(usize, c.len, alignment);
    }
};

pub const Options = struct {
    chunk_bytes: usize = 8 << 20, // the most one read takes: direct_io's staging chunk
    join_gap: u64 = 1 << 20, // a unit's tensors this near in a file are read as one run, as in direct_gather
};

pub const Plan = struct {
    gpa: Allocator,
    chunks: []Chunk, // by unit, file and offset: the order threads claim them in
    first: []usize, // unit u reads chunks first[u]..first[u + 1]
    bytes: []usize, // each unit's buffer in whole blocks, 0 when it reads nothing
    at: []usize, // where each extent given to `init` starts in its unit's buffer

    /// No two chunks of a unit share a buffer byte, so its buffer ends the same in whatever order they land.
    pub fn init(gpa: Allocator, count: u32, extents: []const Extent, options: Options) !Plan {
        if (options.chunk_bytes == 0 or options.chunk_bytes % alignment != 0) return error.BadChunkSize;
        const order = try gpa.alloc(usize, extents.len);
        defer gpa.free(order);
        for (order, extents, 0..) |*o, e, i| {
            if (e.unit >= count) return error.BadUnit;
            const end = std.math.add(u64, e.offset, e.len) catch return error.BadExtent;
            if (e.len == 0 or end > std.math.maxInt(i64)) return error.BadExtent;
            o.* = i;
        }
        std.mem.sort(usize, order, extents, earlier);
        const first = try gpa.alloc(usize, @as(usize, count) + 1);
        errdefer gpa.free(first);
        const bytes = try gpa.alloc(usize, count);
        errdefer gpa.free(bytes);
        const at = try gpa.alloc(usize, extents.len);
        errdefer gpa.free(at);
        var chunks: std.ArrayList(Chunk) = .empty;
        errdefer chunks.deinit(gpa);
        var k: usize = 0;
        for (bytes, first[0..count], 0..) |*need, *from, unit| {
            from.* = chunks.items.len;
            need.* = 0;
            while (k < order.len and extents[order[k]].unit == unit) {
                // one run: a file's tensors no further apart than the gap, from the block the first starts in
                const e = extents[order[k]];
                const lo = std.mem.alignBackward(u64, e.offset, alignment);
                var hi = e.offset + e.len;
                const start = k;
                k += 1;
                while (k < order.len and joins(extents[order[k]], e, hi, options.join_gap)) : (k += 1)
                    hi = @max(hi, extents[order[k]].offset + extents[order[k]].len);
                const len = std.math.cast(usize, hi - lo) orelse return error.BadExtent;
                const end = std.math.add(usize, need.*, std.mem.alignForward(usize, len, alignment)) catch
                    return error.BadExtent;
                for (order[start..k]) |o| at[o] = need.* + @as(usize, @intCast(extents[o].offset - lo));
                var done: usize = 0;
                while (done < len) {
                    const take = @min(len - done, options.chunk_bytes);
                    try chunks.append(gpa, .{
                        .unit = e.unit,
                        .file = e.file,
                        .offset = lo + done,
                        .len = take,
                        .at = need.* + done,
                    });
                    done += take;
                }
                need.* = end;
            }
        }
        first[count] = chunks.items.len;
        return .{ .gpa = gpa, .chunks = try chunks.toOwnedSlice(gpa), .first = first, .bytes = bytes, .at = at };
    }

    pub fn deinit(p: *Plan) void {
        p.gpa.free(p.chunks);
        p.gpa.free(p.first);
        p.gpa.free(p.bytes);
        p.gpa.free(p.at);
        p.* = undefined;
    }

    pub fn units(p: *const Plan) u32 {
        return @intCast(p.bytes.len);
    }

    pub fn chunksOf(p: *const Plan, unit: u32) []const Chunk {
        return p.chunks[p.first[unit]..p.first[unit + 1]];
    }
};

fn earlier(extents: []const Extent, a: usize, b: usize) bool {
    const x = extents[a];
    const y = extents[b];
    if (x.unit != y.unit) return x.unit < y.unit;
    if (x.file != y.file) return x.file < y.file;
    return x.offset < y.offset;
}

/// Whether `next` goes on the run `e` began, read up to `hi` so far.
fn joins(next: Extent, e: Extent, hi: u64, gap: u64) bool {
    return next.unit == e.unit and next.file == e.file and next.offset <= hi +| gap;
}

const t = std.testing;

test "stream load plan: a unit's near tensors join, far ones and other files do not, and long runs are cut" {
    const block = alignment;
    const extents = [_]Extent{
        .{ .unit = 1, .file = 0, .offset = 9 * block + 7, .len = 5 }, // another unit, so another run
        .{ .unit = 0, .file = 0, .offset = 3 * block + 10, .len = 3 * block }, // joins the next, then is cut
        .{ .unit = 0, .file = 0, .offset = 100, .len = 2 * block },
        .{ .unit = 0, .file = 0, .offset = 20 * block, .len = 1 },
        .{ .unit = 0, .file = 1, .offset = 5, .len = 6 },
    };
    var p = try Plan.init(t.allocator, 3, &extents, .{ .chunk_bytes = 2 * block, .join_gap = block });
    defer p.deinit();
    const want = [_]Chunk{
        .{ .unit = 0, .file = 0, .offset = 0, .len = 2 * block, .at = 0 },
        .{ .unit = 0, .file = 0, .offset = 2 * block, .len = 2 * block, .at = 2 * block },
        .{ .unit = 0, .file = 0, .offset = 4 * block, .len = 2 * block, .at = 4 * block },
        .{ .unit = 0, .file = 0, .offset = 6 * block, .len = 10, .at = 6 * block },
        .{ .unit = 0, .file = 0, .offset = 20 * block, .len = 1, .at = 7 * block },
        .{ .unit = 0, .file = 1, .offset = 0, .len = 11, .at = 8 * block },
        .{ .unit = 1, .file = 0, .offset = 9 * block, .len = 12, .at = 0 },
    };
    try t.expectEqualSlices(Chunk, &want, p.chunks);
    try t.expectEqualSlices(usize, &.{ 0, 6, 7, 7 }, p.first);
    try t.expectEqualSlices(usize, &.{ 9 * block, block, 0 }, p.bytes);
    try t.expectEqualSlices(usize, &.{ 7, 3 * block + 10, 100, 7 * block, 8 * block + 5 }, p.at);
    try t.expectEqual(@as(usize, 0), p.chunksOf(2).len);
    try t.expectEqual(@as(usize, block), want[3].room());
}

test "stream load plan: every tensor's bytes are at its place whatever order the reads land in" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(8);
    const r = prng.random();
    const files = try gpa.alloc([24 * alignment]u8, 2);
    defer gpa.free(files);
    for (files) |*f| r.bytes(f);
    for (0..60) |_| {
        var extents: [12]Extent = undefined;
        for (&extents) |*e| {
            const offset = r.uintLessThan(u64, files[0].len);
            const most = @min(files[0].len - offset, 5 * alignment);
            const len = r.intRangeAtMost(u64, 1, most);
            e.* = .{ .unit = r.uintLessThan(u32, 4), .file = r.uintLessThan(u32, 2), .offset = offset, .len = len };
        }
        const gap = r.uintLessThan(u64, 4 * alignment);
        var p = try Plan.init(gpa, 4, &extents, .{ .chunk_bytes = 2 * alignment, .join_gap = gap });
        defer p.deinit();
        for (0..4) |unit| {
            const buffer = try gpa.alloc(u8, p.bytes[unit]);
            defer gpa.free(buffer);
            const chunks = try gpa.dupe(Chunk, p.chunksOf(@intCast(unit)));
            defer gpa.free(chunks);
            r.shuffle(Chunk, chunks);
            for (chunks) |c| {
                try t.expect(c.offset % alignment == 0 and c.at % alignment == 0 and c.len <= 2 * alignment);
                // the rest of the last block is written too: no other chunk's bytes may be there
                @memset(buffer[c.at..][0..c.room()], 0xa5);
                @memcpy(buffer[c.at..][0..c.len], files[c.file][@intCast(c.offset)..][0..c.len]);
            }
            for (extents, p.at) |e, at| if (e.unit == unit) {
                const want = files[e.file][@intCast(e.offset)..][0..@intCast(e.len)];
                try t.expectEqualSlices(u8, want, buffer[at..][0..want.len]);
            };
        }
    }
}

test "stream load plan: bad chunk sizes, units and extents are refused by name" {
    const ok: Extent = .{ .unit = 0, .file = 0, .offset = 0, .len = 1 };
    try t.expectError(error.BadChunkSize, Plan.init(t.allocator, 1, &.{ok}, .{ .chunk_bytes = 0 }));
    try t.expectError(error.BadChunkSize, Plan.init(t.allocator, 1, &.{ok}, .{ .chunk_bytes = alignment + 1 }));
    try t.expectError(error.BadUnit, Plan.init(t.allocator, 0, &.{ok}, .{}));
    const long: u64 = std.math.maxInt(u64);
    for ([_][2]u64{ .{ 0, 0 }, .{ long, 1 }, .{ 1, long }, .{ std.math.maxInt(i64), 1 } }) |c| {
        const bad: Extent = .{ .unit = 0, .file = 0, .offset = c[0], .len = c[1] };
        try t.expectError(error.BadExtent, Plan.init(t.allocator, 1, &.{ ok, bad }, .{}));
    }
}

fn planOnce(gpa: Allocator, extents: []const Extent) !void {
    var p = try Plan.init(gpa, 2, extents, .{ .chunk_bytes = alignment });
    p.deinit();
}

test "stream load plan: every allocation failure leaves nothing behind" {
    const extents = [_]Extent{
        .{ .unit = 0, .file = 0, .offset = 3, .len = 3 * alignment },
        .{ .unit = 1, .file = 1, .offset = 0, .len = 9 * alignment },
    };
    try t.checkAllAllocationFailures(t.allocator, planOnce, .{&extents});
}
