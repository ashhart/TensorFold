//! Rows owed and a round's own go through the DFlash2 absorb in one pass, and leave the caches two passes leave.
const std = @import("std");
const lanes = @import("lanes");
const df = @import("dflash");
const op = df.operators;
const c = df.fixtures.toy;
const layers = 5;
const Absorb = lanes.drafter.Absorb;

/// Operators over one hash a row: a cache slot holds what its row, position and weights make it.
const Rows = struct {
    mem: std.heap.ArenaAllocator,
    views: std.ArrayList([]u64) = .empty,
    kv: [2][layers][c.window][2]u64 = @splat(@splat(@splat(.{ 0, 0 }))),
    passes: std.ArrayList(u32) = .empty, // the rows of each pass, in order
    streams: [2]lanes.Stream = undefined,

    fn of(p: *anyopaque) *Rows {
        return @ptrCast(@alignCast(p));
    }
    fn add(x: *Rows, rows: []u64, width: u32) !op.View {
        try x.views.append(x.mem.allocator(), rows);
        return .{ .handle = x.views.items.len, .rows = @intCast(rows.len), .width = width, .stride = width, .dtype = .bf16 };
    }
    fn map(x: *Rows, v: op.View, width: u32, seed: u64, positions: ?[]const u64) !op.View {
        const out = try x.mem.allocator().alloc(u64, v.rows);
        for (out, x.views.items[v.handle - 1], 0..) |*o, h, r| o.* = std.hash.Wyhash.hash(seed +% if (positions) |q| q[r] else 0, std.mem.asBytes(&h));
        return x.add(out, width);
    }
    fn taps(p: *anyopaque, s: *lanes.Stream, start: u64, count: u32) !op.View {
        const x = of(p);
        const out = try x.mem.allocator().alloc(u64, count);
        for (out, start..) |*o, q| o.* = q * 2 + @intFromBool(s == &x.streams[1]);
        return x.add(out, c.ringWidth());
    }
    fn cache(p: *anyopaque, s: *lanes.Stream) !u64 {
        return @as(u64, 1) + @intFromBool(s == &of(p).streams[1]);
    }
    fn begin(_: *anyopaque) !u64 {
        return 1;
    }
    fn release(_: *anyopaque, _: u64) void {}
    fn project(p: *anyopaque, _: u64, v: op.View, t: df.checkpoint.Tensor, _: op.Mode) !op.View {
        return of(p).map(v, @intCast(t.shape[0]), @intFromPtr(t.bytes.ptr), null);
    }
    fn norm(p: *anyopaque, _: u64, v: op.View, n: op.Norm) !op.View {
        return of(p).map(v, v.width, @intFromPtr(n.weight.bytes.ptr), null);
    }
    fn rope(p: *anyopaque, _: u64, v: op.View, r: op.Rotary) !op.View {
        return of(p).map(v, v.width, 1, r.positions);
    }
    fn contextBegin(_: *anyopaque, kept: op.Context) !u64 {
        return kept.cache;
    }
    fn append(p: *anyopaque, stream: u64, _: u64, layer: u32, k: op.View, v: op.View, positions: []const u64) !void {
        const x = of(p);
        if (layer == 0) try x.passes.append(x.mem.allocator(), k.rows);
        for (positions, x.views.items[k.handle - 1], x.views.items[v.handle - 1]) |q, kh, vh| x.kv[stream - 1][layer][q % c.window] = .{ kh, vh };
    }
    fn commit(_: *anyopaque, _: u64, _: u64, _: op.Context) !void {}
    fn abort(_: *anyopaque, _: u64) void {}
    /// Only the operators an append runs; the others stay unset.
    fn table() op.Ops.VTable {
        var t: op.Ops.VTable = undefined;
        t.begin = begin;
        t.release = release;
        t.project = project;
        t.norm = norm;
        t.rope = rope;
        t.context_begin = contextBegin;
        t.context_append = append;
        t.context_commit = commit;
        t.context_abort = abort;
        return t;
    }
};

const Case = struct {
    rows: Rows,
    table: op.Ops.VTable,
    drafter: df.drafter.Drafter(lanes),

    fn open(x: *Case, g: *const df.weights.Graph) !void {
        const a = std.testing.allocator;
        x.rows = .{ .mem = .init(a) };
        errdefer x.rows.mem.deinit();
        x.table = Rows.table();
        x.drafter = try .init(a, .{ .ptr = &x.rows, .vtable = &x.table }, g, .{ .ptr = &x.rows, .taps = Rows.taps, .cache = Rows.cache }, 7, 1, 2);
        for (&x.rows.streams) |*s| try x.drafter.drafter().vtable.open(&x.drafter, s);
    }
    fn close(x: *Case) void {
        x.drafter.deinit();
        x.rows.mem.deinit();
    }
    fn item(x: *Case, stream: usize, start: u64, rows: u32) Absorb {
        var features: @FieldType(Absorb, "features") = undefined;
        features.rows = rows;
        return .{ .stream = &x.rows.streams[stream], .features = features, .start = start, .follow = &.{} };
    }
    fn absorb(x: *Case, items: []const Absorb) !void {
        return x.drafter.drafter().vtable.absorb(&x.drafter, items);
    }
    /// The rows of the passes `items` take.
    fn expect(x: *Case, want: []const u32, items: []const Absorb) !void {
        x.rows.passes.clearRetainingCapacity();
        try x.absorb(items);
        try std.testing.expectEqualSlices(u32, want, x.rows.passes.items);
    }
    /// The same positions kept, and the same keys and values in every slot.
    fn same(x: *Case, y: *Case) !void {
        for (x.drafter.entries, y.drafter.entries) |e, f| try std.testing.expectEqual(e.context, f.context);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&x.rows.kv), std.mem.asBytes(&y.rows.kv));
    }
};

test "one stream's back-to-back rows take one pass, 128 at most, and leave its caches as two absorbs do" {
    const a = std.testing.allocator;
    var store = try df.fixtures.Store.init(a);
    defer store.deinit();
    var g = try store.graph(a);
    defer g.deinit();
    for ([_]struct { owed: u32, own: u32, passes: []const u32 }{
        .{ .owed = 5, .own = 3, .passes = &.{8} },
        .{ .owed = 64, .own = 8, .passes = &.{72} },
        .{ .owed = 64, .own = 64, .passes = &.{128} },
        .{ .owed = 100, .own = 50, .passes = &.{ 128, 22 } },
    }) |cell| {
        var one: Case = undefined;
        try one.open(&g);
        defer one.close();
        var two: Case = undefined;
        try two.open(&g);
        defer two.close();
        for ([_]*Case{ &one, &two }) |x| try x.absorb(&.{ x.item(0, 0, 4), x.item(1, 0, 6) });
        try one.expect(cell.passes, &.{ one.item(0, 4, cell.owed), one.item(0, 4 + cell.owed, cell.own) });
        try two.expect(&.{cell.owed}, &.{two.item(0, 4, cell.owed)});
        try two.expect(&.{cell.own}, &.{two.item(0, 4 + cell.owed, cell.own)});
        try one.same(&two);
        try std.testing.expectEqual(@as(u64, 4 + cell.owed + cell.own), one.drafter.entries[0].context.end);
    }
}

test "a target's wider append takes more rows a pass and leaves the same caches; the others keep passes of 128" {
    const a = std.testing.allocator;
    var store = try df.fixtures.Store.init(a);
    defer store.deinit();
    var g = try store.graph(a);
    defer g.deinit();
    var cases: [2]Case = undefined;
    for (&cases, [_]u32{ df.drafter.chunk, 512 }, [_][]const u32{ &.{ 128, 128, 128, 128, 88 }, &.{ 512, 88 } }) |*x, rows, want| {
        try x.open(&g);
        if (rows != df.drafter.chunk) x.drafter.absorb_rows = rows;
        try std.testing.expectEqual(rows, x.drafter.absorb_rows);
        try x.absorb(&.{x.item(0, 0, 4)});
        try x.expect(want, &.{x.item(0, 4, 600)});
    }
    defer for (&cases) |*x| x.close();
    try cases[0].same(&cases[1]);
}

test "rows that overlap, skip ahead, belong to another stream or name a tree keep their own passes and errors" {
    const a = std.testing.allocator;
    var store = try df.fixtures.Store.init(a);
    defer store.deinit();
    var g = try store.graph(a);
    defer g.deinit();
    var x: Case = undefined;
    try x.open(&g);
    defer x.close();
    // two streams owing: one pass each, and a stream met again after another keeps its order
    try x.expect(&.{ 6, 4 }, &.{ x.item(0, 0, 4), x.item(0, 4, 2), x.item(1, 0, 3), x.item(1, 3, 1) });
    try x.expect(&.{ 2, 1, 1 }, &.{ x.item(0, 6, 2), x.item(1, 4, 1), x.item(0, 8, 1) });
    // rows already kept are skipped, joined or not
    try x.expect(&.{ 2, 1 }, &.{ x.item(0, 9, 2), x.item(0, 10, 2) });
    try x.expect(&.{1}, &.{ x.item(0, 10, 2), x.item(0, 12, 1) });
    // a gap and a tree's rows are refused after the rows before them went in
    try std.testing.expectError(error.DFlash2ContextGap, x.absorb(&.{ x.item(0, 13, 2), x.item(0, 16, 1) }));
    try std.testing.expectEqual(@as(u64, 15), x.drafter.entries[0].context.end);
    var tree = x.item(0, 16, 1);
    tree.rows = &.{0};
    try std.testing.expectError(error.DFlash2TreeRows, x.absorb(&.{ x.item(0, 15, 1), tree }));
    try std.testing.expectEqual(@as(u64, 16), x.drafter.entries[0].context.end);
}
