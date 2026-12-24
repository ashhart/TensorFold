//! Exact KV-page skipping on Metal: shared_attention's split, pages left unread where no output bit can change.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const attention = @import("shared_attention.zig");

pub const Ref = attention.Ref;
pub const Shape = attention.Shape;

/// Keys a page: the split's chunk, so a page left unread is one partial the merge goes without.
pub const page_keys = 256;

/// tf_page_envelope: a sealed page's upper bounds for one KV head, beside a bf16 centroid row in its own buffer.
pub const Envelope = extern struct { radius: f32, key_norm: f32, value_max: f32, rows: u32 };

const SkipArgs = extern struct { sealed: u32, reach: f32 };

/// TF_LEFT to TF_REST: what became of a page, and the split's three passes (first, near, rest).
const Mark = enum(u32) { left, first, near, blind, rest };

const Table = mtl.PipelineTable([_][:0]const u8{ "tf_page_skip_seal", "tf_page_skip_bound", "tf_page_skip_first", "tf_page_skip_near", "tf_page_skip_split", "tf_page_skip_merge", "tf_page_skip_rest" });
const storage = mtl.ResourceOptions.shared_untracked;
/// Pages one tf_page_skip_bound threadgroup bounds (TF_BOUND_PAGES).
const bound_pages = 32;
/// Rows a call takes at most, as the dense split does.
const max_rows = 16;

/// The library's text for a shape: the dense kernels, the skip's own, then the dense split and merge gated.
pub fn source(a: std.mem.Allocator, s: Shape) ![]u8 {
    return attention.sourceOf(a, s, sources.core_page_skip);
}

/// One layer's sealed pages. Writing a sealed page's rows, or moving the views, needs `truncate` first.
pub const Envelopes = struct {
    /// [pages][kv heads] Envelope
    records: mtl.Buffer,
    /// [pages][kv heads][head_dim] bf16
    centroids: mtl.Buffer,
    /// Pages sealed, counted from the first.
    sealed: usize = 0,
    /// The K and V views they were sealed from, whose first key is page 0's.
    from: [2]Ref = undefined,

    pub fn init(device: mtl.Device, s: Shape) !Envelopes {
        try s.validate();
        const records = try device.buffer(recordBytes(s), storage);
        errdefer records.deinit();
        return .{ .records = records, .centroids = try device.buffer(centroidBytes(s), storage) };
    }

    pub fn deinit(v: Envelopes) void {
        v.records.deinit();
        v.centroids.deinit();
    }

    /// Unseals pages past the first `keys` rows: call it before those rows change, and with 0 after a failed pass.
    pub fn truncate(v: *Envelopes, keys: usize) void {
        v.sealed = @min(v.sealed, keys / page_keys);
    }

    fn check(v: Envelopes, s: Shape, keys: usize, views: [2]Ref) !void {
        if (v.records.length() < recordBytes(s) or v.centroids.length() < centroidBytes(s)) return error.PageEnvelopesTooSmall;
        if (!v.holds(keys, views)) return error.StalePageEnvelopes;
    }

    /// Whether the sealed pages are full pages of these views' first `keys` rows; other rows have other bounds.
    fn holds(v: Envelopes, keys: usize, views: [2]Ref) bool {
        if (v.sealed == 0) return true;
        for (v.from, views) |a, b| if (a.buf.id != b.buf.id or a.off != b.off) return false;
        return v.sealed <= keys / page_keys;
    }
};

/// Full pages a cache of this shape can hold; one at least, since Metal gives no empty buffer.
fn fullPages(s: Shape) usize {
    return @max(1, s.capacity / page_keys);
}
fn recordBytes(s: Shape) usize {
    return fullPages(s) * s.kv_heads * @sizeOf(Envelope);
}
fn centroidBytes(s: Shape) usize {
    return fullPages(s) * s.kv_heads * s.head_dim * 2;
}

/// Pages of a row and KV head unread, read or without a visible key, and query heads the dense merge finished.
pub const Tally = struct { unread: usize = 0, read: usize = 0, blind: usize = 0, refused: usize = 0 };

/// A KV head's unread pages count as read once one of its query heads was refused: the last pass read them.
fn tallyOf(marks: []const u32, refused: []const u32, pages: usize, group: usize) Tally {
    var t: Tally = .{};
    for (0..marks.len / pages) |pair| {
        var again: usize = 0;
        for (refused[pair * group ..][0..group]) |r| again += r;
        t.refused += again;
        for (marks[pair * pages ..][0..pages]) |m| {
            if (m == @backingInt(Mark.blind)) t.blind += 1 else if (m == @backingInt(Mark.left) and again == 0) t.unread += 1 else t.read += 1;
        }
    }
    return t;
}

/// The skip's pipelines and working memory over a dense Attention, whose partials buffer it shares: one at a time.
pub const PageSkip = struct {
    dense: attention.Attention,
    pipes: Table,
    /// [16 rows][kv heads][pages][query heads a kv head] fp32: what no score of the page exceeds.
    bound: mtl.Buffer,
    /// [16 rows][kv heads][pages] u32 Mark
    mark: mtl.Buffer,
    /// [16 rows][query heads] u32: 1 where the certificate refused and the dense merge finished.
    refused: mtl.Buffer,
    /// Pages bounded this many nats under a head's best score stay unread. It picks pages; it cannot change a bit.
    reach: f32 = 30,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, dense: attention.Attention) !PageSkip {
        const text = try source(a, dense.shape);
        defer a.free(text);
        return fromText(device, dense, text);
    }

    /// `init` over a given text, which the contract edits to plant its controls.
    pub fn fromText(device: mtl.Device, dense: attention.Attention, text: []const u8) !PageSkip {
        const s = dense.shape;
        var pipes = try Table.fromSource(device, text, mtl.CompileOptions.mlxPrecise());
        errdefer pipes.deinit();
        for (pipes.items) |x| if (x.simdWidth() != 32 or x.maxThreads() < 32) return error.UnsupportedPageSkipPipeline;
        const pages = attention.chunksOf(s.capacity);
        const bound = try device.buffer(max_rows * s.query_heads * pages * 4, storage);
        errdefer bound.deinit();
        const mark = try device.buffer(max_rows * s.kv_heads * pages * 4, storage);
        errdefer mark.deinit();
        const refused = try device.buffer(max_rows * s.query_heads * 4, storage);
        return .{ .dense = dense, .pipes = pipes, .bound = bound, .mark = mark, .refused = refused };
    }

    /// Frees what `init` made; the dense Attention stays its owner's.
    pub fn deinit(p: *PageSkip) void {
        p.pipes.deinit();
        p.bound.deinit();
        p.mark.deinit();
        p.refused.deinit();
    }

    /// Seals each full page among the first `keys` rows not sealed yet; order their writes before this pass.
    pub fn seal(p: *const PageSkip, e: mtl.ComputeEncoder, env: *Envelopes, keys: usize, k: Ref, v: Ref) !void {
        const s = p.dense.shape;
        if (keys > s.capacity) return error.InvalidAttentionView;
        try env.check(s, keys, .{ k, v });
        const full = keys / page_keys;
        if (full == env.sealed) return;
        const bytes = full * page_keys * s.kv_heads * s.head_dim * 2;
        try attention.check(k, bytes, 2);
        try attention.check(v, bytes, 2);
        e.setPipeline(p.pipes.get("tf_page_skip_seal"));
        bind(e, 0, &.{ k, v });
        e.setValue(@as(u32, @intCast(env.sealed)), 2);
        bind(e, 3, &.{ .{ .buf = env.centroids }, .{ .buf = env.records } });
        launch(e, s.kv_heads, full - env.sealed, 1);
        env.sealed = full;
        env.from = .{ k, v };
    }

    /// encodeSplit for the same arguments, bit for bit, reading only the pages that can change an output.
    pub fn encode(p: *const PageSkip, e: mtl.ComputeEncoder, env: Envelopes, rows: usize, keys: usize, stride: usize, scale: f32, q: Ref, k: Ref, v: Ref, mask: Ref, out: Ref) !void {
        const args = try p.dense.view(rows, keys, stride, scale, q, k, v, mask, out);
        const s = p.dense.shape;
        try env.check(s, keys, .{ k, v });
        const pages = attention.chunksOf(keys);
        const skip = SkipArgs{ .sealed = @intCast(env.sealed), .reach = p.reach };
        const bound: Ref = .{ .buf = p.bound };
        const mark: Ref = .{ .buf = p.mark };
        const refused: Ref = .{ .buf = p.refused };
        const part: Ref = .{ .buf = p.dense.part };
        const records: Ref = .{ .buf = env.records };

        e.setPipeline(p.pipes.get("tf_page_skip_bound"));
        bind(e, 0, &.{ q, .{ .buf = env.centroids }, records, mask });
        e.setValue(args, 4);
        e.setValue(skip, 5);
        bind(e, 6, &.{ bound, mark });
        launch(e, s.kv_heads, rows, (pages + bound_pages - 1) / bound_pages);

        e.setPipeline(p.pipes.get("tf_page_skip_first"));
        bind(e, 0, &.{bound});
        e.setValue(args, 1);
        bind(e, 2, &.{mark});
        launch(e, s.kv_heads, rows, 1);
        p.split(e, args, .first, q, k, v, mask);

        e.setPipeline(p.pipes.get("tf_page_skip_near"));
        bind(e, 0, &.{bound});
        e.setValue(args, 1);
        e.setValue(skip, 2);
        bind(e, 3, &.{ part, mark });
        launch(e, s.kv_heads, rows, 1);
        p.split(e, args, .near, q, k, v, mask);

        e.setPipeline(p.pipes.get("tf_page_skip_merge"));
        bind(e, 0, &.{part});
        e.setValue(args, 1);
        bind(e, 2, &.{ out, bound, mark, records, refused });
        launch(e, s.query_heads, rows, 1);

        // a refused head's KV head reads what it has left, and the dense merge writes that head's outputs
        p.split(e, args, .rest, q, k, v, mask);
        e.setPipeline(p.pipes.get("tf_page_skip_rest"));
        bind(e, 0, &.{part});
        e.setValue(args, 1);
        bind(e, 2, &.{ out, refused });
        e.dispatchGroups(mtl.Size.of(s.query_heads, rows, 1), mtl.Size.of(32, 1, 1));
    }

    /// The dense split over the pages due in one pass, into the partials the dense split fills.
    fn split(p: *const PageSkip, e: mtl.ComputeEncoder, args: attention.Args, pass: Mark, q: Ref, k: Ref, v: Ref, mask: Ref) void {
        e.setPipeline(p.pipes.get("tf_page_skip_split"));
        bind(e, 0, &.{ q, k, v, mask });
        e.setValue(args, 4);
        bind(e, 5, &.{ .{ .buf = p.dense.part }, .{ .buf = p.mark }, .{ .buf = p.refused } });
        e.setValue(@backingInt(pass), 8);
        launch(e, p.dense.shape.kv_heads, args.rows, attention.chunksOf(args.keys));
    }

    /// What the last `encode` did, once its command buffer has completed.
    pub fn tally(p: *const PageSkip, rows: usize, keys: usize) Tally {
        const s = p.dense.shape;
        const pages = attention.chunksOf(keys);
        const marks: [*]const u32 = @ptrCast(@alignCast(p.mark.contents()));
        const refused: [*]const u32 = @ptrCast(@alignCast(p.refused.contents()));
        return tallyOf(marks[0 .. rows * s.kv_heads * pages], refused[0 .. rows * s.query_heads], pages, s.query_heads / s.kv_heads);
    }
};

fn bind(e: mtl.ComputeEncoder, first: usize, refs: []const Ref) void {
    for (refs, first..) |r, i| e.setBuffer(r.buf, r.off, i);
}

/// Groups of one 32-lane simdgroup, then the barrier the next pass needs.
fn launch(e: mtl.ComputeEncoder, x: usize, y: usize, z: usize) void {
    e.dispatchGroups(mtl.Size.of(x, y, z), mtl.Size.of(32, 1, 1));
    e.barrier();
}

test "page skip: records are 16 bytes, pages are the split's chunks, and a shape's text holds every kernel once" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 16), @sizeOf(Envelope));
    try t.expectEqual(@as(usize, 1), attention.chunksOf(page_keys));
    try t.expectEqual(@as(usize, 2), attention.chunksOf(page_keys + 1));
    const s: Shape = .{ .query_heads = 8, .kv_heads = 2, .head_dim = 128, .capacity = 131_072, .output = .bf16 };
    try t.expectEqual(@as(usize, 512 * 2 * 16), recordBytes(s));
    try t.expectEqual(@as(usize, 512 * 2 * 256), centroidBytes(s));
    const text = try source(t.allocator, s);
    defer t.allocator.free(text);
    for ([_][]const u8{ "seal", "bound", "first", "near", "split", "merge", "rest" }) |name| {
        var buf: [64]u8 = undefined;
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, text, try std.fmt.bufPrint(&buf, "void tf_page_skip_{s}(", .{name})));
    }
    var small = s;
    small.capacity = 100;
    try t.expectEqual(@as(usize, 2 * 16), recordBytes(small));
}

test "page skip: sealed pages answer only for the views they were sealed from" {
    const expect = std.testing.expect;
    const k: Ref = .{ .buf = .{ .id = @ptrFromInt(16) }, .off = 512 };
    const v: Ref = .{ .buf = .{ .id = @ptrFromInt(32) }, .off = 512 };
    var env: Envelopes = .{ .records = k.buf, .centroids = v.buf, .sealed = 2, .from = .{ k, v } };
    try expect(env.holds(600, .{ k, v }));
    try expect(!env.holds(511, .{ k, v }));
    try expect(!env.holds(600, .{ .{ .buf = k.buf, .off = 768 }, v }));
    try expect(!env.holds(600, .{ k, .{ .buf = k.buf, .off = 512 } }));
    env.truncate(255);
    try expect(env.holds(1, .{ v, k }));
}

test "page skip: a refused head's KV head counts its unread pages as read" {
    // two KV heads of two query heads over four pages; the second KV head had one head refused
    const marks = [_]u32{ 1, 0, 0, 3, 1, 0, 2, 3 };
    const got = tallyOf(&marks, &.{ 0, 0, 0, 1 }, 4, 2);
    try std.testing.expectEqual(Tally{ .unread = 2, .read = 4, .blind = 2, .refused = 1 }, got);
}
