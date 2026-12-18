//! Qwen4 PLE host bound: capped resident table pages, the same staged rows as unbounded reads, refusals by name.
const std = @import("std");
const t = std.testing;
const st = @import("core").safetensors;
const mapped = st.mapped_rows;
const ngram = @import("hybrid_ngram");
const dw = @import("device_weights.zig");
const ple_rows = @import("ple_rows.zig");
const bound_mod = @import("ple_bound.zig");
const Bound = bound_mod.Bound;

const width = 48;
const row_bytes = width * 2;

/// Two BF16 shards of a packed table in one mapped safetensors file, read with the placement's own row arithmetic.
const Table = struct {
    file: st.File,
    shards: [2]st.Tensor,
    rows: usize,

    fn open(tmp: t.TmpDir, rows: usize) !Table {
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const mem = arena.allocator();
        const span = rows * row_bytes;
        const h = try std.fmt.allocPrint(mem, "{{\"shard_0.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}}," ++
            "\"shard_1.weight\":{{\"dtype\":\"BF16\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}", .{ rows, width, span, rows, width, span, 2 * span });
        const image = try mem.alloc(u8, 8 + h.len + 2 * span);
        std.mem.writeInt(u64, image[0..8], h.len, .little);
        @memcpy(image[8..][0..h.len], h);
        for (0..rows * width * 2) |k| std.mem.writeInt(u16, image[8 + h.len + 2 * k ..][0..2], @truncate(k *% 40503 +% 7), .little);
        try tmp.dir.writeFile(t.io, .{ .sub_path = "table.safetensors", .data = image });
        const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}/table.safetensors", .{tmp.sub_path});
        const file = try st.File.open(t.allocator, t.io, path);
        return .{ .file = file, .shards = .{ file.get("shard_0.weight").?, file.get("shard_1.weight").? }, .rows = rows };
    }
    fn close(self: *Table) void {
        self.file.close(t.io);
    }
    pub fn rowBytes(self: *Table, _: []const u8, id: usize, len: usize, _: anytype) !?[]const u8 {
        const shard = try dw.packedShard(self.shards[0], id, len, 2);
        return try dw.shardRow(self.shards[0], self.shards[shard], id, len);
    }
    pub fn rowRegion(self: *Table, _: []const u8, id: usize, len: usize, _: anytype) !?[]const u8 {
        return self.shards[try dw.packedShard(self.shards[0], id, len, 2)].bytes;
    }
    pub fn lookup(self: *Table, name: []const u8, id: usize, out: []u16, _: anytype) !void {
        const row = (try self.rowBytes(name, id, out.len, {})).?;
        for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
    }
};

/// A table whose rows have no mapped range, as EXL3, MLX, NVFP4 and lazily read tables answer.
const Unmapped = struct {
    pub fn rowBytes(_: *Unmapped, _: []const u8, _: usize, _: usize, _: anytype) !?[]const u8 {
        return null;
    }
    pub fn rowRegion(_: *Unmapped, _: []const u8, _: usize, _: usize, _: anytype) !?[]const u8 {
        return null;
    }
    pub fn lookup(_: *Unmapped, _: []const u8, _: usize, out: []u16, _: anytype) !void {
        @memset(out, 1);
    }
};

/// Records every release (and gives the pages back for real, so later reads fault them in again) or advice range.
const Recorder = struct {
    ranges: std.ArrayList(mapped.Range) = .empty,
    real: bool = true,
    fn call(ctx: ?*anyopaque, lo: usize, len: usize) void {
        const r: *Recorder = @ptrCast(@alignCast(ctx.?));
        r.ranges.append(t.allocator, .{ .lo = lo, .hi = lo + len }) catch @panic("recorder");
    }
    fn give(ctx: ?*anyopaque, lo: usize, len: usize) error{Qwen4PleHostRelease}!void {
        call(ctx, lo, len);
        const r: *Recorder = @ptrCast(@alignCast(ctx.?));
        if (r.real and @import("builtin").os.tag == .linux) try bound_mod.dontNeed(null, lo, len);
    }
    fn release(r: *Recorder) bound_mod.Release {
        return .{ .call = give, .ctx = r };
    }
    fn advise(r: *Recorder) mapped.Advise {
        return .{ .call = call, .ctx = r };
    }
    fn bytes(r: *const Recorder) usize {
        var n: usize = 0;
        for (r.ranges.items) |x| n += x.hi - x.lo;
        return n;
    }
};

const Rows = struct {
    values: std.ArrayList(u16) = .empty,
    pub fn put(s: *Rows, _: usize, _: usize, row: []const u16) !void {
        try s.values.appendSlice(t.allocator, row);
    }
};

const Unbound = struct { ple_readahead: bool = true };
const Held = struct { ple_bound: ?*Bound = null };

/// A policy over a table many granules wide, and a window whose rows land all over it.
const Fixture = struct {
    policy: ngram.Policy,
    tmp: t.TmpDir,
    table: Table,
    tokens: [192]u32 = undefined,

    fn init(f: *Fixture) !void {
        f.policy = try ngram.Policy.init(t.allocator, 3, 2, 64, 0, 40000, 7, 1);
        errdefer f.policy.deinit();
        const view = f.policy.view();
        const total = view.offsets[view.offsets.len - 1] + @as(usize, @intCast(view.sizes[view.sizes.len - 1]));
        f.tmp = t.tmpDir(.{});
        f.table = try Table.open(f.tmp, (total + 1) / 2);
        for (&f.tokens, 0..) |*v, i| v.* = @intCast((i * 37 + 11) % 64);
    }
    fn deinit(f: *Fixture) void {
        f.table.close();
        f.tmp.cleanup();
        f.policy.deinit();
    }
    fn stage(f: *Fixture, gpu: anytype, history: []const u32, tokens: []const u32, out: *Rows, advise: ?mapped.Advise) !void {
        try bound_mod.stage(t.allocator, gpu, &f.table, "t", f.policy.view(), 0, history, tokens, width, {}, out, advise);
    }
};

test "Qwen4 PLE host bound: rows staged under a two-granule cap equal the unbounded rows; resident never passes the cap" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const history = [_]u32{ 3, 11 };
    var want: Rows = .{};
    defer want.values.deinit(t.allocator);
    var plain: Unbound = .{};
    try f.stage(&plain, &history, &f.tokens, &want, null);
    try t.expectEqual(f.tokens.len * 4 * width, want.values.items.len);
    try t.expect(2 * f.table.rows * row_bytes > 8 * bound_mod.granule());
    var released: Recorder = .{};
    defer released.ranges.deinit(t.allocator);
    var b = try Bound.init(t.allocator, 2 * bound_mod.granule(), released.release());
    defer b.deinit();
    var held: Held = .{ .ple_bound = &b };
    for (0..2) |_| {
        var got: Rows = .{};
        defer got.values.deinit(t.allocator);
        try f.stage(&held, &history, &f.tokens, &got, null);
        try t.expectEqualSlices(u16, want.values.items, got.values.items);
        try t.expect(b.stats.resident <= b.cap and b.stats.peak <= b.cap);
    }
    try t.expect(b.stats.releases > 4 and b.stats.peak == b.cap);
    const page = std.heap.pageSize();
    const first = std.mem.alignBackward(usize, @intFromPtr(f.table.shards[0].bytes.ptr), page);
    const end = std.mem.alignForward(usize, @intFromPtr(f.table.shards[1].bytes.ptr) + f.table.shards[1].bytes.len, page);
    for (released.ranges.items) |r| try t.expect(r.lo % page == 0 and r.hi % page == 0 and r.lo < r.hi and r.lo >= first and r.hi <= end);
    try t.expectEqual(b.stats.released, released.bytes());
    try b.drop();
    try t.expectEqual(@as(usize, 0), b.stats.resident);
}

test "Qwen4 PLE host bound: sessions sharing one bound in turn read the rows each reads alone" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const histories = [_][]const u32{ &.{}, &.{ 3, 11 }, &.{ 63, 0, 9 }, &.{5} };
    var released: Recorder = .{};
    defer released.ranges.deinit(t.allocator);
    var b = try Bound.init(t.allocator, 3 * bound_mod.granule(), released.release());
    defer b.deinit();
    var held: Held = .{ .ple_bound = &b };
    var plain: Unbound = .{};
    for (0..3) |round| for (histories, 0..) |history, s| {
        const window = f.tokens[(round * 4 + s) * 7 ..][0..13];
        var want: Rows = .{};
        defer want.values.deinit(t.allocator);
        try f.stage(&plain, history, window, &want, null);
        var got: Rows = .{};
        defer got.values.deinit(t.allocator);
        try f.stage(&held, history, window, &got, .{});
        try t.expectEqualSlices(u16, want.values.items, got.values.items);
        try t.expect(b.stats.resident <= b.cap);
    };
    try t.expect(b.stats.releases > 0 and b.stats.peak <= b.cap);
}

test "Qwen4 PLE host bound: read-ahead advice is clipped to the cap; unbounded advice is unchanged" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const history = [_]u32{ 3, 11 };
    var full: Recorder = .{ .real = false };
    defer full.ranges.deinit(t.allocator);
    var rows: Rows = .{};
    defer rows.values.deinit(t.allocator);
    var plain: Unbound = .{};
    try f.stage(&plain, &history, &f.tokens, &rows, full.advise());
    var direct: Recorder = .{ .real = false };
    defer direct.ranges.deinit(t.allocator);
    var again: Rows = .{};
    defer again.values.deinit(t.allocator);
    try ple_rows.stage(t.allocator, &f.table, "t", f.policy.view(), 0, &history, &f.tokens, width, {}, &again, direct.advise());
    try t.expectEqualSlices(mapped.Range, direct.ranges.items, full.ranges.items);
    var dropped: Recorder = .{ .real = false };
    defer dropped.ranges.deinit(t.allocator);
    var b = try Bound.init(t.allocator, 2 * bound_mod.granule(), dropped.release());
    defer b.deinit();
    var held: Held = .{ .ple_bound = &b };
    var clipped: Recorder = .{ .real = false };
    defer clipped.ranges.deinit(t.allocator);
    var got: Rows = .{};
    defer got.values.deinit(t.allocator);
    try f.stage(&held, &history, &f.tokens, &got, clipped.advise());
    try t.expectEqualSlices(u16, rows.values.items, got.values.items);
    try t.expect(full.bytes() > b.cap);
    try t.expectEqual(b.cap, clipped.bytes());
    try t.expectEqual(@as(u64, b.cap), b.stats.advised);
}

test "Qwen4 PLE host bound: an unset or null bound stages exactly as ple_rows does" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const history = [_]u32{7};
    var want: Rows = .{};
    defer want.values.deinit(t.allocator);
    try ple_rows.stage(t.allocator, &f.table, "t", f.policy.view(), 0, &history, f.tokens[0..40], width, {}, &want, null);
    var none: Held = .{};
    var plain: Unbound = .{};
    for ([_]bool{ false, true }) |use_none| {
        var got: Rows = .{};
        defer got.values.deinit(t.allocator);
        if (use_none) try f.stage(&none, &history, f.tokens[0..40], &got, null) else try f.stage(&plain, &history, f.tokens[0..40], &got, null);
        try t.expectEqualSlices(u16, want.values.items, got.values.items);
    }
}

test "Qwen4 PLE host bound: settings, granules and unmapped tables are refused by name" {
    try t.expect((try bound_mod.capOf(0)) == null);
    try t.expectEqual(@as(usize, 1 << 20), (try bound_mod.capOf(1)).?);
    try t.expectEqual(@as(usize, 1 << 40), (try bound_mod.capOf(bound_mod.max_mib)).?);
    try t.expectError(error.Qwen4PleHostCap, bound_mod.capOf(bound_mod.max_mib + 1));
    const unit = bound_mod.granule();
    try t.expect(unit >= 64 * 1024 and unit % std.heap.pageSize() == 0);
    try t.expectError(error.Qwen4PleHostCap, Bound.init(t.allocator, 2 * unit - 1, .{}));
    var quiet: Recorder = .{ .real = false };
    defer quiet.ranges.deinit(t.allocator);
    var b = try Bound.init(t.allocator, 2 * unit + unit / 2, quiet.release());
    defer b.deinit();
    try t.expectEqual(2 * unit, b.cap);
    const space = try t.allocator.alloc(u8, 4 * unit);
    defer t.allocator.free(space);
    const wide = space[std.mem.alignForward(usize, @intFromPtr(space.ptr), unit) - @intFromPtr(space.ptr) ..][0 .. 3 * unit];
    try t.expectError(error.Qwen4PleHostCap, b.touch(wide[0 .. 2 * unit + 1], wide));
    try t.expectError(error.Qwen4PleHostRegion, b.touch(wide[unit - 1 .. unit + 1], wide[unit..]));
    try b.touch(wide[unit - 1 .. unit + 1], wide);
    try t.expectEqual(2 * unit, b.stats.resident);
    try b.touch(wide[unit..][0..8], wide);
    try t.expectEqual(@as(u64, 0), b.stats.releases);
    try b.touch(wide[2 * unit ..][0..8], wide);
    try t.expectEqual(@as(u64, 1), b.stats.releases);
    try t.expectEqual(unit, b.stats.resident);
    try t.expectEqual(@as(usize, 1), quiet.ranges.items.len);
    try t.expectEqual(mapped.Range{ .lo = @intFromPtr(wide.ptr), .hi = @intFromPtr(wide.ptr) + 2 * unit }, quiet.ranges.items[0]);
    // a tensor inside one granule: the release stays on its own pages, never the granule's other bytes
    const page = std.heap.pageSize();
    try b.drop();
    if (4 * page <= unit) {
        const inner = wide[unit + page + 5 ..][0 .. 2 * page];
        try b.touch(inner[3..][0..row_bytes], inner);
        try t.expectEqual(unit, b.stats.resident);
        try b.drop();
        const last = quiet.ranges.items[quiet.ranges.items.len - 1];
        try t.expect(last.lo == @intFromPtr(wide.ptr) + unit + page and last.hi == @intFromPtr(wide.ptr) + unit + 4 * page);
    }
    try t.expectEqual(@as(usize, 0), b.stats.resident);
    var held: Held = .{ .ple_bound = &b };
    var unmapped: Unmapped = .{};
    var policy = try ngram.Policy.init(t.allocator, 3, 2, 64, 0, 700, 7, 1);
    defer policy.deinit();
    var rows: Rows = .{};
    defer rows.values.deinit(t.allocator);
    const tokens = [_]u32{ 1, 2 };
    try t.expectError(error.Qwen4PleHostFormat, bound_mod.stage(t.allocator, &held, &unmapped, "t", policy.view(), 0, &.{}, &tokens, width, {}, &rows, null));
    var problem: @import("config.zig").Problem = .{};
    try t.expectError(error.UnsupportedQwen4, bound_mod.stage(t.allocator, &held, &unmapped, "t", policy.view(), 0, &.{}, &tokens, width, &problem, &rows, null));
    try t.expect(std.mem.indexOf(u8, problem.name(), bound_mod.env_name) != null);
}

/// Refuses the release calls `refused` marks (by call number), recording the ranges of the ones it lets through.
const Refuser = struct {
    calls: usize = 0,
    refused: []const usize = &.{},
    given: std.ArrayList(mapped.Range) = .empty,
    fn give(ctx: ?*anyopaque, lo: usize, len: usize) error{Qwen4PleHostRelease}!void {
        const r: *Refuser = @ptrCast(@alignCast(ctx.?));
        defer r.calls += 1;
        if (std.mem.indexOfScalar(usize, r.refused, r.calls) != null) return error.Qwen4PleHostRelease;
        r.given.append(t.allocator, .{ .lo = lo, .hi = lo + len }) catch @panic("refuser");
    }
    fn release(r: *Refuser) bound_mod.Release {
        return .{ .call = give, .ctx = r };
    }
};

/// One row per granule of `space`, counting the reads that reach it.
const Granules = struct {
    space: []const u8,
    unit: usize,
    reads: usize = 0,
    pub fn rowBytes(g: *Granules, _: []const u8, id: usize, len: usize, _: anytype) !?[]const u8 {
        return g.space[id * g.unit ..][0 .. len * 2];
    }
    pub fn rowRegion(g: *Granules, _: []const u8, _: usize, _: usize, _: anytype) !?[]const u8 {
        return g.space;
    }
    pub fn lookup(g: *Granules, _: []const u8, _: usize, out: []u16, _: anytype) !void {
        g.reads += 1;
        @memset(out, 7);
    }
};

fn granuleSpace(unit: usize) ![]u8 {
    return t.allocator.alloc(u8, 6 * unit);
}

fn aligned(space: []u8, unit: usize) []u8 {
    return space[std.mem.alignForward(usize, @intFromPtr(space.ptr), unit) - @intFromPtr(space.ptr) ..][0 .. 5 * unit];
}

test "Qwen4 PLE host bound: a refused release keeps its spans held and the over-budget row is not read" {
    const unit = bound_mod.granule();
    const space = try granuleSpace(unit);
    defer t.allocator.free(space);
    const wide = aligned(space, unit);
    var refuser: Refuser = .{ .refused = &.{0} };
    defer refuser.given.deinit(t.allocator);
    var b = try Bound.init(t.allocator, 2 * unit, refuser.release());
    defer b.deinit();
    var table: Granules = .{ .space = wide, .unit = unit };
    var bounded: bound_mod.Bounded(Granules) = .{ .inner = &table, .bound = &b };
    var out: [width]u16 = undefined;
    try bounded.lookup("t", 0, &out, {});
    try bounded.lookup("t", 1, &out, {});
    try t.expectEqual(@as(usize, 2), table.reads);
    try t.expectError(error.Qwen4PleHostRelease, bounded.lookup("t", 2, &out, {}));
    try t.expectEqual(@as(usize, 2), table.reads);
    try t.expectEqual(2 * unit, b.stats.resident);
    try t.expectEqual(@as(usize, 2), b.held.count());
    try t.expectEqual(@as(u64, 0), b.stats.releases);
    try t.expectEqual(@as(u64, 0), b.stats.released);
    var problem: @import("config.zig").Problem = .{};
    refuser.refused = &.{1};
    try t.expectError(error.UnsupportedQwen4, bounded.lookup("t", 2, &out, &problem));
    try t.expect(std.mem.indexOf(u8, problem.name(), bound_mod.env_name) != null);
    try t.expect(std.mem.indexOf(u8, problem.name(), "release") != null);
    try t.expectEqual(@as(usize, 2), table.reads);
    try bounded.lookup("t", 1, &out, {});
    try t.expectEqual(@as(usize, 3), table.reads);
    refuser.refused = &.{};
    try bounded.lookup("t", 3, &out, {});
    try t.expectEqual(@as(usize, 4), table.reads);
    try t.expectEqual(@as(usize, 1), refuser.given.items.len);
    try t.expectEqual(mapped.Range{ .lo = @intFromPtr(wide.ptr), .hi = @intFromPtr(wide.ptr) + 2 * unit }, refuser.given.items[0]);
    try t.expectEqual(unit, b.stats.resident);
    try t.expectEqual(@as(u64, 1), b.stats.releases);
    try t.expectEqual(@as(u64, 2 * unit), b.stats.released);
}

test "Qwen4 PLE host bound: a release refused part way frees only the spans given back, in address order" {
    const unit = bound_mod.granule();
    const space = try granuleSpace(unit);
    defer t.allocator.free(space);
    const wide = aligned(space, unit);
    var refuser: Refuser = .{ .refused = &.{1} };
    defer refuser.given.deinit(t.allocator);
    var b = try Bound.init(t.allocator, 2 * unit, refuser.release());
    defer b.deinit();
    try b.touch(wide[2 * unit ..][0..8], wide);
    try b.touch(wide[0..8], wide);
    try t.expectError(error.Qwen4PleHostRelease, b.touch(wide[4 * unit ..][0..8], wide));
    try t.expectEqual(@as(usize, 1), refuser.given.items.len);
    try t.expectEqual(mapped.Range{ .lo = @intFromPtr(wide.ptr), .hi = @intFromPtr(wide.ptr) + unit }, refuser.given.items[0]);
    try t.expectEqual(unit, b.stats.resident);
    try t.expectEqual(@as(u64, unit), b.stats.released);
    try t.expectEqual(@as(usize, 1), b.held.count());
    try b.touch(wide[2 * unit ..][0..8], wide);
    try t.expectEqual(@as(usize, 1), refuser.given.items.len);
    try b.touch(wide[4 * unit ..][0..8], wide);
    try t.expectEqual(2 * unit, b.stats.resident);
    try t.expectEqual(@as(usize, 1), refuser.given.items.len);
    try b.touch(wide[0..8], wide);
    try t.expectEqual(@as(usize, 3), refuser.given.items.len);
    try t.expectEqual(mapped.Range{ .lo = @intFromPtr(wide.ptr) + 2 * unit, .hi = @intFromPtr(wide.ptr) + 3 * unit }, refuser.given.items[1]);
    try t.expectEqual(mapped.Range{ .lo = @intFromPtr(wide.ptr) + 4 * unit, .hi = @intFromPtr(wide.ptr) + 5 * unit }, refuser.given.items[2]);
    try t.expectEqual(unit, b.stats.resident);
    try t.expectEqual(@as(u64, 3 * unit), b.stats.released);
}

/// A GPU owner whose load succeeds or fails on request, counting the owners alive.
const FakeGpu = struct {
    ple_bound: ?*Bound = null,
    live: *usize,
    fn load(live: *usize, fail: bool) error{FakeGpuLoad}!FakeGpu {
        if (fail) return error.FakeGpuLoad;
        live.* += 1;
        return .{ .live = live };
    }
    fn drop(g: *FakeGpu) void {
        if (g.ple_bound) |bound| bound.destroy();
        g.live.* -= 1;
    }
};

test "Qwen4 PLE host bound: the GPU load and the bound each fail without stranding the other's owner" {
    const cap = 4 << 20;
    var live: usize = 0;
    var no_bound = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.OutOfMemory, bound_mod.loadBounded(FakeGpu, no_bound.allocator(), cap, FakeGpu.load, .{ &live, false }));
    try t.expectEqual(@as(usize, 0), live);
    try t.expectError(error.Qwen4PleHostCap, bound_mod.loadBounded(FakeGpu, t.allocator, 1, FakeGpu.load, .{ &live, false }));
    try t.expectEqual(@as(usize, 0), live);
    var counted = std.testing.FailingAllocator.init(t.allocator, .{});
    try t.expectError(error.FakeGpuLoad, bound_mod.loadBounded(FakeGpu, counted.allocator(), cap, FakeGpu.load, .{ &live, true }));
    try t.expectEqual(@as(usize, 0), live);
    try t.expectEqual(@as(usize, 1), counted.allocations);
    try t.expectEqual(@as(usize, 1), counted.deallocations);
    var g = try bound_mod.loadBounded(FakeGpu, counted.allocator(), cap, FakeGpu.load, .{ &live, false });
    try t.expectEqual(@as(usize, 1), live);
    try t.expectEqual(@as(usize, cap), g.ple_bound.?.cap);
    g.drop();
    try t.expectEqual(@as(usize, 0), live);
    try t.expectEqual(counted.allocations, counted.deallocations);
    var plain = try bound_mod.loadBounded(FakeGpu, t.allocator, null, FakeGpu.load, .{ &live, false });
    try t.expect(plain.ple_bound == null);
    plain.drop();
    try t.expectEqual(@as(usize, 0), live);
}
