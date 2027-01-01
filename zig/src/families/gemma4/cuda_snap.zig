//! A stream's caches at a prompt position: full layers' [0, at), sliding layers' last window - 1; owning layers only.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config_base.zig").WithWidths(@import("cuda_widths.zig"));
const fwd = @import("cuda_forward.zig");
const Blob = @import("core").kv_prompts.Blob;

/// A kept state: per layer K then V, full [from, at), sliding last positions; [0, from) is the store's pages.
pub const Saved = struct {
    at: u32,
    from: u32 = 0,
    blob: []u32 = &.{}, // the copied rows in pages the store holds (TF_KV_SHARE), else in `buf`
    buf: cuda.DeviceBuffer,
    draft: ?cuda.DeviceBuffer = null,
    images: bool = false, // its prompt held an image before `at`: RAM alone tells which one
    /// When true, `from` is an arbitrary unaligned token start position (Issue 4 lossless slice-injection).
    unaligned_from: bool = false,
    /// Optional borrowed base prefix snapshot restored before `[from, at)` during Issue 4 partial-overlap injection.
    base_saved: ?*const Saved = null,

    fn copyTo(k: *const Saved, m: *const fwd.Model, s: cuda.Stream, out: bool) Copy {
        if (k.blob.len > 0) return .{ .m = m, .s = s, .blob = .{ .ids = k.blob, .chunk = chunk(m), .regions = regions(m) }, .out = out };
        return .{ .m = m, .s = s, .buf = k.buf.ptr, .out = out };
    }
};

/// Positions a sliding layer keeps at `at`: the keys the next row's window reaches back to.
pub fn tail(at: usize) usize {
    return @min(at, cfg.window - 1);
}

pub fn rowBytes(m: *const fwd.Model, i: usize) usize {
    return m.geo.kvHeads(i) * cfg.headDim(i) * 2;
}

/// Bytes a state at `at` copies, its full layers' positions below `from` held as pages.
pub fn copyBytes(m: *const fwd.Model, at: usize, from: usize) u64 {
    return copyBytesSliced(m, at, from, false);
}

/// Bytes a full-layer state copies across `[from, at)` with optional unaligned `from`.
pub fn copyBytesSliced(m: *const fwd.Model, at: usize, from: usize, unaligned_from: bool) u64 {
    var n: usize = 0;
    for (0..fwd.pages.ownLayers(m)) |i| {
        if (cfg.global(i)) {
            n += fwd.pages.copies(m) * (at - from) * rowBytes(m, i);
        } else {
            const swa_first = if (unaligned_from) @max(at - tail(at), from) else at - tail(at);
            n += 2 * (at - swa_first) * rowBytes(m, i);
        }
    }
    return n;
}

const W = @import("core").state_walk.Device;

/// A state's parts at most: each layer's K and V, a ring's two runs each.
const max_parts = cfg.max_layers * 2 * 2;

/// Each layer's K then V, positions [first, at) of `slot` (full: from `from`) as parts: paged whole, a ring a run.
fn parts(m: *const fwd.Model, slot: usize, at: usize, from: usize, out: *[max_parts]W.Part) ![]const W.Part {
    return partsSliced(m, slot, at, from, false, out);
}

fn partsSliced(
    m: *const fwd.Model,
    slot: usize,
    at: usize,
    from: usize,
    unaligned_from: bool,
    out: *[max_parts]W.Part,
) ![]const W.Part {
    if (from > at) return error.KeptPagesUnpaged;
    if (from > 0 and !unaligned_from and (!m.paged or from % fwd.pages.tokens != 0)) return error.KeptPagesUnpaged;
    var n: usize = 0;
    for (0..fwd.pages.ownLayers(m)) |i| {
        for ([_][]u64{ m.kc, m.vc }, 0..) |cache, kv| {
            if (kv == 0 and m.v_only and cfg.global(i)) continue; // V-only pages: kc aliases vc (TF_GEMMA4_V_ONLY)
            const rb = rowBytes(m, i);
            if (cfg.global(i) and m.paged) { // position p in page p / page_tokens of the slot's row
                const span = fwd.pages.tokens * rb;
                out[n] = .{ .live = cache[i], .len = (at - from) * rb, .span = span, .page = span, .from = from * rb };
                n += 1;
                continue;
            }
            const len = m.cacheLen(i);
            const base = cache[i] + slot * len * rb;
            var p = if (cfg.global(i))
                (if (unaligned_from) from else 0)
            else if (unaligned_from)
                @max(at - tail(at), from)
            else
                at - tail(at);
            while (p < at) {
                const row = p % len;
                const run = @min(at - p, len - row);
                out[n] = .{ .live = base + row * rb, .len = run * rb };
                n += 1;
                p += run;
            }
        }
    }
    return out[0..n];
}

/// Each run of `slot`'s state through the core walk: f(ctx, dev, off, len), `off` its place in the kept bytes.
pub fn each(
    m: *const fwd.Model,
    slot: usize,
    at: usize,
    from: usize,
    ctx: anytype,
    comptime f: fn (@TypeOf(ctx), dev: u64, off: u64, len: usize) anyerror!void,
) !void {
    return eachSliced(m, slot, at, from, false, ctx, f);
}

pub fn eachSliced(
    m: *const fwd.Model,
    slot: usize,
    at: usize,
    from: usize,
    unaligned_from: bool,
    ctx: anytype,
    comptime f: fn (@TypeOf(ctx), dev: u64, off: u64, len: usize) anyerror!void,
) !void {
    var store: [max_parts]W.Part = undefined;
    const ps = try partsSliced(m, slot, at, from, unaligned_from, &store);
    const row: []const u32 = if (m.paged) m.ids[slot * fwd.pages.perSlot(m) ..][0..fwd.pages.perSlot(m)] else &.{};
    try W.each(ps, row, .{}, ctx, f);
}

const Copy = struct { m: *const fwd.Model, s: cuda.Stream, buf: u64 = 0, blob: ?Blob = null, out: bool };

fn copy(c: Copy, dev: u64, off: u64, len: usize) anyerror!void {
    if (c.blob) |b| return b.each(off, len, Piece{ .c = c, .dev = dev }, Piece.copy);
    try move(c, dev, c.buf + off, len);
}

fn move(c: Copy, dev: u64, kept: u64, len: u64) !void {
    const src = if (c.out) dev else kept;
    const dst = if (c.out) kept else dev;
    try c.m.d.check(c.m.d.api.cuMemcpyDtoDAsync_v2(dst, src, len, c.s.handle), "cuMemcpyDtoDAsync");
}

/// A run's piece in one blob chunk: region r is full layer r / 2's K (even) or V (odd) region, page id's rows there.
const Piece = struct {
    c: Copy,
    dev: u64,
    fn copy(p: Piece, region: usize, id: u32, within: u64, from: u64, n: u64) anyerror!void {
        const i = fullLayer(p.c.m, region / 2);
        const base = (if (region % 2 == 0) p.c.m.kc else p.c.m.vc)[i];
        try move(p.c, p.dev + from, base + id * chunk(p.c.m) + within, n);
    }
};

/// The bytes a page holds in one full layer's K or V region.
fn chunk(m: *const fwd.Model) u64 {
    return fwd.pages.pageElems(m) * 2;
}

fn regions(m: *const fwd.Model) usize {
    return @intCast(fwd.pages.pageBytes(m) / chunk(m));
}

fn fullLayer(m: *const fwd.Model, j: usize) usize {
    var n: usize = 0;
    for (0..fwd.pages.ownLayers(m)) |i| if (cfg.global(i)) {
        if (n == j) return i;
        n += 1;
    };
    unreachable;
}

/// Pages a state at `at` (full layers from `from`) takes when its copied rows are kept in pool pages.
pub fn blobPages(m: *const fwd.Model, at: usize, from: usize) usize {
    return Blob.pagesFor(copyBytes(m, at, from), chunk(m), regions(m));
}

/// A state of `at` positions in buffers of its own, `draft` bytes of drafter context: the disk store fills them.
pub fn blank(gpa: std.mem.Allocator, m: *const fwd.Model, at: u32, draft: u64) !*Saved {
    return blankSliced(gpa, m, at, 0, false, draft);
}

/// A full-layer state covering `[from, at)` with optional unaligned start position.
pub fn blankSliced(
    gpa: std.mem.Allocator,
    m: *const fwd.Model,
    at: u32,
    from: u32,
    unaligned_from: bool,
    draft: u64,
) !*Saved {
    if (from > at) return error.KeptPagesUnpaged;
    const k = try gpa.create(Saved);
    errdefer gpa.destroy(k);
    const nbytes = copyBytesSliced(m, at, from, unaligned_from);
    const buf = if (nbytes > 0)
        try cuda.DeviceBuffer.alloc(m.d, nbytes)
    else
        cuda.DeviceBuffer{ .d = m.d, .ptr = 0, .len = 0, .borrowed = true };
    k.* = .{
        .at = at,
        .from = from,
        .buf = buf,
        .unaligned_from = unaligned_from,
    };
    errdefer k.buf.free();
    if (draft > 0) k.draft = try cuda.DeviceBuffer.alloc(m.d, draft);
    return k;
}

/// Copy `slot`'s state at `at` (full layers from `from`) to new storage or `blob`'s pages, queued after its chunk.
pub fn saveShared(gpa: std.mem.Allocator, m: *const fwd.Model, s: cuda.Stream, slot: usize, at: u32, from: u32, blob: []u32) !*Saved {
    if (at == 0 or at > m.context) return error.NotAtMark;
    if (from > at or (from > 0 and (!m.paged or from % fwd.pages.tokens != 0))) return error.KeptPagesUnpaged;
    const k = try gpa.create(Saved);
    errdefer gpa.destroy(k);
    k.* = .{ .at = at, .from = from, .blob = blob, .buf = .{ .d = m.d, .ptr = 0, .len = 0, .borrowed = true } };
    if (blob.len == 0) k.buf = try cuda.DeviceBuffer.alloc(m.d, copyBytes(m, at, from));
    errdefer k.buf.free();
    try each(m, slot, at, from, k.copyTo(m, s, true), copy);
    return k;
}

const RecordedRun = struct { dev: u64, len: usize };

const TrackedRestore = struct {
    c: Copy,
    runs: []RecordedRun,
    count: *usize,
    overflow: *bool,

    fn apply(tr: TrackedRestore, dev: u64, off: u64, len: usize) anyerror!void {
        if (tr.count.* < tr.runs.len) {
            tr.runs[tr.count.*] = .{ .dev = dev, .len = len };
            tr.count.* += 1;
        } else {
            tr.overflow.* = true;
        }
        try copy(tr.c, dev, off, len);
    }
};

const ScrubAll = struct {
    m: *const fwd.Model,
    s: cuda.Stream,

    fn apply(sc: ScrubAll, dev: u64, _: u64, len: usize) anyerror!void {
        if (len > 0) _ = sc.m.d.api.cuMemsetD8Async(dev, 0, len, sc.s.handle);
    }
};

fn scrubRuns(m: *const fwd.Model, s: cuda.Stream, runs: []const RecordedRun) void {
    for (runs) |r| {
        if (r.len == 0) continue;
        _ = m.d.api.cuMemsetD8Async(r.dev, 0, r.len, s.handle);
    }
}

/// Make `slot`'s caches hold `k`'s state atomically, scrubbing partial spans on error (F2).
pub fn restore(m: *const fwd.Model, s: cuda.Stream, slot: usize, k: *const Saved) !void {
    if (k.at > m.context or k.from > k.at) return error.PastContext;
    // Shared-page restores (`from == at`) restore rings before `caps` is mapped; check caps on global copies.
    if (m.paged and k.from < k.at and k.at > m.caps[slot]) return error.PastPages;
    if (k.base_saved) |base| {
        if (base.at > m.context or base.from > base.at or base.at > k.at) return error.PastContext;
        if (m.paged and base.from < base.at and base.at > m.caps[slot]) return error.PastPages;
    }
    var runs_buf: [max_parts * 8]RecordedRun = undefined;
    var run_count: usize = 0;
    var overflow = false;
    errdefer {
        if (overflow) {
            const sc: ScrubAll = .{ .m = m, .s = s };
            if (k.base_saved) |base| eachSliced(m, slot, base.at, base.from, base.unaligned_from, sc, ScrubAll.apply) catch {};
            eachSliced(m, slot, k.at, k.from, k.unaligned_from, sc, ScrubAll.apply) catch {};
        } else {
            scrubRuns(m, s, runs_buf[0..run_count]);
        }
    }
    if (k.base_saved) |base| {
        try eachSliced(m, slot, base.at, base.from, base.unaligned_from, TrackedRestore{
            .c = base.copyTo(m, s, false),
            .runs = &runs_buf,
            .count = &run_count,
            .overflow = &overflow,
        }, TrackedRestore.apply);
    }
    try eachSliced(m, slot, k.at, k.from, k.unaligned_from, TrackedRestore{
        .c = k.copyTo(m, s, false),
        .runs = &runs_buf,
        .count = &run_count,
        .overflow = &overflow,
    }, TrackedRestore.apply);
}

/// Free a state once the stream's queued copies of it are done.
pub fn drop(gpa: std.mem.Allocator, s: cuda.Stream, k: *Saved) void {
    s.synchronize() catch {};
    k.buf.free();
    if (k.draft) |*b| b.free();
    gpa.destroy(k);
}

pub fn bytes(m: *const fwd.Model, at: usize) u64 {
    return copyBytes(m, at, 0);
}

pub fn save(gpa: std.mem.Allocator, m: *const fwd.Model, s: cuda.Stream, slot: usize, at: u32) !*Saved {
    return saveShared(gpa, m, s, slot, at, 0, &.{});
}

const testing = std.testing;

const Count = struct {
    runs: *std.ArrayList([3]usize),
    fn add(c: Count, dev: u64, off: u64, len: usize) anyerror!void {
        try c.runs.append(testing.allocator, .{ dev, @intCast(off), len });
    }
};

test "a state holds global layers' positions and each sliding ring's last window - 1, wrapped runs in order" {
    var k = [_]u64{ 1 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30 };
    var v = [_]u64{ 7 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30 };
    var m: fwd.Model = undefined;
    m.geo = cfg.unified12b;
    m.layers = 6; // layer 5 is global
    m.context = 4096;
    m.paged = false;
    m.v_only = false;
    m.prompt_most = fwd.prompt_rows;
    m.kc = &k;
    m.vc = &v;
    const at = 2000; // sliding: positions 977..1999, ring rows 977..1535 then 0..463
    const sb = 8 * 256 * 2;
    const gb = 1 * 512 * 2;
    try testing.expectEqual(@as(u64, 5 * 2 * 1023 * sb + 2 * at * gb), bytes(&m, at));
    var runs: std.ArrayList([3]usize) = .empty;
    defer runs.deinit(testing.allocator);
    try each(&m, 1, at, 0, Count{ .runs = &runs }, Count.add);
    try testing.expectEqual(@as(usize, 5 * 2 * 2 + 2), runs.items.len);
    const r0 = runs.items[0];
    try testing.expectEqual([3]usize{ (1 << 30) + (fwd.ring + 977) * sb, 0, (fwd.ring - 977) * sb }, r0);
    try testing.expectEqual([3]usize{ (1 << 30) + fwd.ring * sb, (fwd.ring - 977) * sb, 464 * sb }, runs.items[1]);
    const last = runs.items[runs.items.len - 1];
    try testing.expectEqual([3]usize{ (12 << 30) + 4096 * gb, 2 * 5 * 1023 * sb + at * gb, at * gb }, last);
}

test "a solo model's wider ring holds the same window - 1 positions, unwrapped where the grid ring wraps" {
    var k = [_]u64{ 1 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30 };
    var v = [_]u64{ 7 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30 };
    var m: fwd.Model = undefined;
    m.geo = cfg.unified12b;
    m.layers = 6;
    m.context = 4096;
    m.paged = false;
    m.v_only = false;
    m.prompt_most = 2048; // ring rows 3072: positions 977..1999 sit in rows 977..1999
    m.kc = &k;
    m.vc = &v;
    const at = 2000;
    const sb = 8 * 256 * 2;
    const gb = 1 * 512 * 2;
    try testing.expectEqual(@as(u64, 5 * 2 * 1023 * sb + 2 * at * gb), bytes(&m, at));
    var runs: std.ArrayList([3]usize) = .empty;
    defer runs.deinit(testing.allocator);
    try each(&m, 1, at, 0, Count{ .runs = &runs }, Count.add);
    try testing.expectEqual(@as(usize, 5 * 2 + 2), runs.items.len);
    try testing.expectEqual([3]usize{ (1 << 30) + (3072 + 977) * sb, 0, 1023 * sb }, runs.items[0]);
}

test "a paged state takes a global layer's positions through the slot's pages, a run a page, in position order" {
    var k = [_]u64{ 1 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30 };
    var v = [_]u64{ 7 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30 };
    var ids = [_]u32{ 0, 0, 0, 0, 7, 2, 9, 0 }; // slot 1's row: pages 7, 2, 9, then unmapped
    var m: fwd.Model = undefined;
    m.geo = cfg.unified12b;
    m.layers = 6; // layer 5 is global
    m.context = 4 * fwd.pages.tokens;
    m.paged = true;
    m.v_only = false;
    m.prompt_most = fwd.prompt_rows;
    m.ids = &ids;
    m.kc = &k;
    m.vc = &v;
    const at = 2 * fwd.pages.tokens + 10; // pages 7 and 2 whole, then 10 rows of page 9
    const gb = 1 * 512 * 2;
    var runs: std.ArrayList([3]usize) = .empty;
    defer runs.deinit(testing.allocator);
    try each(&m, 1, at, 0, Count{ .runs = &runs }, Count.add);
    try testing.expectEqual(@as(usize, 5 * 2 + 2 * 3), runs.items.len); // a sliding cache's 522 rows: one run each
    const pt = fwd.pages.tokens;
    const kr = runs.items[runs.items.len - 6 ..][0..3];
    try testing.expectEqual([3]usize{ (6 << 30) + 7 * pt * gb, kr[0][1], pt * gb }, kr[0]);
    try testing.expectEqual([3]usize{ (6 << 30) + 2 * pt * gb, kr[0][1] + pt * gb, pt * gb }, kr[1]);
    try testing.expectEqual([3]usize{ (6 << 30) + 9 * pt * gb, kr[0][1] + 2 * pt * gb, 10 * gb }, kr[2]);
    try testing.expectEqual(bytes(&m, at), runs.items[runs.items.len - 1][1] + runs.items[runs.items.len - 1][2]);
}

test "a V-only state copies a global layer's V pages alone, and as many bytes as it says" {
    var k = [_]u64{ 1 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30 };
    var v = [_]u64{ 7 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30 };
    var ids = [_]u32{ 0, 0, 0, 0, 7, 2, 9, 0 };
    var m: fwd.Model = undefined;
    m.geo = cfg.unified12b;
    m.layers = 6; // layer 5 is global
    m.context = 4 * fwd.pages.tokens;
    m.paged = true;
    m.v_only = true;
    m.prompt_most = fwd.prompt_rows;
    m.ids = &ids;
    m.kc = &k;
    m.vc = &v;
    const at = 2 * fwd.pages.tokens + 10;
    var runs: std.ArrayList([3]usize) = .empty;
    defer runs.deinit(testing.allocator);
    try each(&m, 1, at, 0, Count{ .runs = &runs }, Count.add);
    try testing.expectEqual(@as(usize, 5 * 2 + 3), runs.items.len); // the global layer's V runs, no K run
    for (runs.items[runs.items.len - 3 ..]) |r| try testing.expect(r[0] >= 12 << 30);
    const last = runs.items[runs.items.len - 1];
    try testing.expectEqual(bytes(&m, at), last[1] + last[2]);
    const vo = bytes(&m, at);
    m.v_only = false;
    try testing.expectEqual(bytes(&m, at) - at * 512 * 2, vo); // the global layer's keys
}

test "unaligned_from full-layer states copy all SWA and global layers across exact [from, at) spans" {
    var k = [_]u64{ 1 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30 };
    var v = [_]u64{ 7 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30 };
    var ids = [_]u32{ 0, 0, 0, 0, 7, 2, 9, 0 }; // slot 1: pages 7, 2, 9
    var m: fwd.Model = undefined;
    m.geo = cfg.unified12b;
    m.layers = 6; // layers 0..4 are SWA, layer 5 is global
    m.context = 4 * fwd.pages.tokens;
    m.paged = true;
    m.v_only = false;
    m.prompt_most = fwd.prompt_rows;
    m.ids = &ids;
    m.kc = &k;
    m.vc = &v;

    const from: usize = 17;
    const at: usize = 300;
    const sb = 8 * 256 * 2;
    const gb = 1 * 512 * 2;
    const span = at - from;
    try testing.expectEqual(@as(u64, 5 * 2 * span * sb + 2 * span * gb), copyBytesSliced(&m, at, from, true));

    var runs: std.ArrayList([3]usize) = .empty;
    defer runs.deinit(testing.allocator);
    try eachSliced(&m, 1, at, from, true, Count{ .runs = &runs }, Count.add);
    // 5 SWA layers * 2 planes (unwrapped [17..300)) + 1 global layer * 2 planes * 2 pages (7 and 2) = 14 runs.
    try testing.expectEqual(@as(usize, 14), runs.items.len);
    const swa_off = 5 * 2 * span * sb;
    try testing.expectEqual([3]usize{ (6 << 30) + 7 * 256 * gb + 17 * gb, swa_off, 239 * gb }, runs.items[10]);
    try testing.expectEqual([3]usize{ (6 << 30) + 2 * 256 * gb, swa_off + 239 * gb, 44 * gb }, runs.items[11]);
    try testing.expectEqual([3]usize{ (12 << 30) + 7 * 256 * gb + 17 * gb, swa_off + 283 * gb, 239 * gb }, runs.items[12]);
    try testing.expectEqual([3]usize{ (12 << 30) + 2 * 256 * gb, swa_off + 522 * gb, 44 * gb }, runs.items[13]);

    // Non-paged unaligned_from copies [from, at) across all 5 SWA layers and global layer 5.
    m.paged = false;
    runs.clearRetainingCapacity();
    try eachSliced(&m, 1, at, from, true, Count{ .runs = &runs }, Count.add);
    try testing.expectEqual(@as(usize, 12), runs.items.len);
    try testing.expectEqual([3]usize{ (6 << 30) + (m.context + from) * gb, swa_off, span * gb }, runs.items[10]);
    try testing.expectEqual([3]usize{ (12 << 30) + (m.context + from) * gb, swa_off + span * gb, span * gb }, runs.items[11]);
}

test "F2 transactional restore scrubs partial device writes on mid-hydration failure" {
    const FaultDrv = struct {
        var copy_calls: usize = 0;
        var fail_on: usize = 0;
        var scrubbed_devs: [16]u64 = @splat(0);
        var scrubbed_lens: [16]usize = @splat(0);
        var scrub_count: usize = 0;

        fn d2d(_: u64, _: u64, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            copy_calls += 1;
            if (copy_calls == fail_on) return cuda.abi.error_not_ready; // non-logging injected driver fault
            return 0;
        }
        fn errName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "CUDA_ERROR_INJECTED";
            return 0;
        }
        fn errStr(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
            out.* = "injected mid-restore fault";
            return 0;
        }
        fn memset(dst: u64, val: u8, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            if (val == 0 and scrub_count < scrubbed_devs.len) {
                scrubbed_devs[scrub_count] = dst;
                scrubbed_lens[scrub_count] = len;
                scrub_count += 1;
            }
            return 0;
        }
    };
    FaultDrv.copy_calls = 0;
    FaultDrv.fail_on = 2; // Fail on V plane copy of layer 0 AFTER K plane copy succeeded!
    FaultDrv.scrub_count = 0;

    var api: cuda.abi.Api = undefined;
    api.cuMemcpyDtoDAsync_v2 = FaultDrv.d2d;
    api.cuMemsetD8Async = FaultDrv.memset;
    api.cuGetErrorName = FaultDrv.errName;
    api.cuGetErrorString = FaultDrv.errStr;
    const drv: cuda.Driver = .{ .lib = undefined, .api = api };
    const stream: cuda.Stream = .{ .d = &drv, .handle = @ptrFromInt(1) };

    var k = [_]u64{ 1 << 30, 2 << 30, 3 << 30, 4 << 30, 5 << 30, 6 << 30 };
    var v = [_]u64{ 7 << 30, 8 << 30, 9 << 30, 10 << 30, 11 << 30, 12 << 30 };
    var m: fwd.Model = undefined;
    m.d = &drv;
    m.geo = cfg.unified12b;
    m.layers = 6;
    m.context = 1024;
    m.paged = false;
    m.v_only = false;
    m.prompt_most = fwd.prompt_rows;
    m.kc = &k;
    m.vc = &v;

    const sb = 8 * 256 * 2;
    const saved: Saved = .{
        .at = 16,
        .from = 0,
        .buf = .{ .d = &drv, .ptr = 0x5000_0000, .len = copyBytes(&m, 16, 0), .borrowed = true },
    };

    try testing.expectError(error.NotReady, restore(&m, stream, 0, &saved));
    try testing.expectEqual(@as(usize, 2), FaultDrv.copy_calls);
    // Both attempted runs on layer 0 K and V planes were scrubbed to 0.
    try testing.expectEqual(@as(usize, 2), FaultDrv.scrub_count);
    try testing.expectEqual(@as(u64, 1 << 30), FaultDrv.scrubbed_devs[0]);
    try testing.expectEqual(@as(usize, 16 * sb), FaultDrv.scrubbed_lens[0]);
    try testing.expectEqual(@as(u64, 7 << 30), FaultDrv.scrubbed_devs[1]);
    try testing.expectEqual(@as(usize, 16 * sb), FaultDrv.scrubbed_lens[1]);
}
