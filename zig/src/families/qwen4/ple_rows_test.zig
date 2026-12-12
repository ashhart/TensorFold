//! Qwen4 PLE read-ahead: the advised pages are exactly the window's rows' pages, and the staged rows never change.
const std = @import("std");
const t = std.testing;
const st = @import("core").safetensors;
const mapped = st.mapped_rows;
const ngram = @import("hybrid_ngram");
const dw = @import("device_weights.zig");
const ple_rows = @import("ple_rows.zig");

/// BF16 values a row: 96 bytes, so some rows cross a page boundary at any page size.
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
    pub fn rowBytes(self: *Table, _: []const u8, id: usize, len: usize, _: void) !?[]const u8 {
        const shard = try dw.packedShard(self.shards[0], id, len, 2);
        return try dw.shardRow(self.shards[0], self.shards[shard], id, len);
    }
    pub fn lookup(self: *Table, name: []const u8, id: usize, out: []u16, _: void) !void {
        const row = (try self.rowBytes(name, id, out.len, {})).?;
        for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
    }
    /// Row `id`'s page numbers, from its address alone: the expectation the hint is held to.
    fn pages(self: *const Table, id: usize, into: *std.AutoArrayHashMapUnmanaged(usize, void)) !void {
        const page = std.heap.pageSize();
        const at = @intFromPtr(self.shards[id / self.rows].bytes.ptr) + (id % self.rows) * row_bytes;
        for (at / page..(at + row_bytes - 1) / page + 1) |p| try into.put(t.allocator, p, {});
    }
};

/// The table, but every row its hint reads fails: staging must not notice.
const FailingHint = struct {
    table: *Table,
    pub fn rowBytes(_: *FailingHint, _: []const u8, _: usize, _: usize, _: void) !?[]const u8 {
        return error.PlantedHintFailure;
    }
    pub fn lookup(self: *FailingHint, name: []const u8, id: usize, out: []u16, _: void) !void {
        return self.table.lookup(name, id, out, {});
    }
};

const Recorder = struct {
    ranges: std.ArrayList(mapped.Range) = .empty,
    fn call(ctx: ?*anyopaque, lo: usize, len: usize) void {
        const r: *Recorder = @ptrCast(@alignCast(ctx.?));
        r.ranges.append(t.allocator, .{ .lo = lo, .hi = lo + len }) catch @panic("recorder");
    }
    fn advise(r: *Recorder) mapped.Advise {
        return .{ .call = call, .ctx = r };
    }
    /// The advised ranges are sorted, page-aligned and apart (every page once); `want` holds exactly their pages.
    fn expectPages(r: *const Recorder, want: *std.AutoArrayHashMapUnmanaged(usize, void)) !void {
        const page = std.heap.pageSize();
        var seen: usize = 0;
        for (r.ranges.items, 0..) |x, i| {
            try t.expect(x.lo % page == 0 and x.hi % page == 0 and x.lo < x.hi);
            if (i > 0) try t.expect(r.ranges.items[i - 1].hi < x.lo);
            for (x.lo / page..x.hi / page) |p| try t.expect(want.contains(p));
            seen += (x.hi - x.lo) / page;
        }
        try t.expectEqual(want.count(), seen);
    }
};

const Rows = struct {
    values: std.ArrayList(u16) = .empty,
    pub fn put(s: *Rows, r: usize, j: usize, row: []const u16) !void {
        try t.expectEqual(s.values.items.len, (r * 4 + j) * width);
        try s.values.appendSlice(t.allocator, row);
    }
};

test "Qwen4 PLE read-ahead: the hint covers exactly the pages of rows across a page boundary, in both shards, repeated" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const rows = 3 * std.heap.pageSize() / row_bytes + 5;
    var table = try Table.open(tmp, rows);
    defer table.close();
    const page = std.heap.pageSize();
    const across = for (0..rows) |r| {
        const at = @intFromPtr(table.shards[0].bytes.ptr) + r * row_bytes;
        if (at / page != (at + row_bytes - 1) / page) break r;
    } else return error.NoRowAcrossAPage;
    const ids = [_]usize{ across, rows - 1, rows, rows + 1, across, across, rows, 2 * rows - 1 };
    var ahead: mapped.Ahead = .{};
    defer ahead.deinit(t.allocator);
    var want: std.AutoArrayHashMapUnmanaged(usize, void) = .empty;
    defer want.deinit(t.allocator);
    for (ids) |id| {
        try ahead.add(t.allocator, (try table.rowBytes("", id, width, {})).?);
        try table.pages(id, &want);
    }
    var recorder: Recorder = .{};
    defer recorder.ranges.deinit(t.allocator);
    ahead.send(recorder.advise());
    try recorder.expectPages(&want);
    try t.expect(want.count() >= 4); // the crossing row's two pages, and pages in each shard
    try t.expectEqual(@as(usize, 0), ahead.ranges.items.len);
}

test "Qwen4 PLE read-ahead: a staged window's rows are identical on and off, and the hint covers exactly their pages" {
    var policy = try ngram.Policy.init(t.allocator, 3, 2, 64, 0, 700, 7, 1);
    defer policy.deinit();
    const view = policy.view();
    const total = view.offsets[view.offsets.len - 1] + @as(usize, @intCast(view.sizes[view.sizes.len - 1]));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var table = try Table.open(tmp, (total + 1) / 2);
    defer table.close();
    const history = [_]u32{ 3, 11 };
    const tokens = [_]u32{ 5, 9, 5, 9, 5, 0, 17, 5, 9, 33, 5 };
    var off: Rows = .{};
    defer off.values.deinit(t.allocator);
    try ple_rows.stage(t.allocator, &table, "t", view, 0, &history, &tokens, width, {}, &off, null);
    var recorder: Recorder = .{};
    defer recorder.ranges.deinit(t.allocator);
    var on: Rows = .{};
    defer on.values.deinit(t.allocator);
    try ple_rows.stage(t.allocator, &table, "t", view, 0, &history, &tokens, width, {}, &on, recorder.advise());
    var real: Rows = .{};
    defer real.values.deinit(t.allocator);
    try ple_rows.stage(t.allocator, &table, "t", view, 0, &history, &tokens, width, {}, &real, .{});
    try t.expectEqual(tokens.len * 4 * width, off.values.items.len);
    try t.expectEqualSlices(u16, off.values.items, on.values.items);
    try t.expectEqualSlices(u16, off.values.items, real.values.items);
    // the window's own ids, hashed here on a separate tail: rows in both shards, one read twice, one across a page
    var tail = [_]u32{ 3, 11 };
    var ids: [4]usize = undefined;
    var want: std.AutoArrayHashMapUnmanaged(usize, void) = .empty;
    defer want.deinit(t.allocator);
    var count: std.AutoArrayHashMapUnmanaged(usize, usize) = .empty;
    defer count.deinit(t.allocator);
    var shards = [2]bool{ false, false };
    var crossing = false;
    for (tokens) |token| {
        try view.step(&tail, token, &ids);
        for (ids) |id| {
            try table.pages(id, &want);
            (try count.getOrPutValue(t.allocator, id, 0)).value_ptr.* += 1;
            shards[id / table.rows] = true;
            const at = @intFromPtr(table.shards[id / table.rows].bytes.ptr) + (id % table.rows) * row_bytes;
            crossing = crossing or at / std.heap.pageSize() != (at + row_bytes - 1) / std.heap.pageSize();
        }
    }
    try t.expect(shards[0] and shards[1] and crossing and count.count() < tokens.len * 4);
    try recorder.expectPages(&want);
}

test "Qwen4 PLE read-ahead: a hint that fails leaves the staged rows as they are" {
    var policy = try ngram.Policy.init(t.allocator, 3, 2, 64, 0, 700, 7, 1);
    defer policy.deinit();
    const view = policy.view();
    const total = view.offsets[view.offsets.len - 1] + @as(usize, @intCast(view.sizes[view.sizes.len - 1]));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var table = try Table.open(tmp, (total + 1) / 2);
    defer table.close();
    var failing: FailingHint = .{ .table = &table };
    const tokens = [_]u32{ 5, 9, 5, 17 };
    var off: Rows = .{};
    defer off.values.deinit(t.allocator);
    try ple_rows.stage(t.allocator, &table, "t", view, 0, &.{}, &tokens, width, {}, &off, null);
    var recorder: Recorder = .{};
    defer recorder.ranges.deinit(t.allocator);
    var on: Rows = .{};
    defer on.values.deinit(t.allocator);
    try ple_rows.stage(t.allocator, &failing, "t", view, 0, &.{}, &tokens, width, {}, &on, recorder.advise());
    try t.expectEqualSlices(u16, off.values.items, on.values.items);
    try t.expectEqual(@as(usize, 0), recorder.ranges.items.len);
}

test "Qwen4 PLE read-ahead: stale advice cannot replace a changed candidate or its accepted history" {
    var policy = try ngram.Policy.init(t.allocator, 3, 2, 64, 0, 700, 7, 1);
    defer policy.deinit();
    const view = policy.view();
    const total = view.offsets[view.offsets.len - 1] + @as(usize, @intCast(view.sizes[view.sizes.len - 1]));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var table = try Table.open(tmp, (total + 1) / 2);
    defer table.close();
    var recorder: Recorder = .{};
    defer recorder.ranges.deinit(t.allocator);
    const old = [_]u32{ 3, 8, 7, 15, 13 };
    var actual = old;
    for (0..old.len) |at| {
        actual = old;
        try ple_rows.adviseWindow(t.allocator, &table, "t", view, 0, &.{ 9, 4 }, &actual, width, {}, recorder.advise());
        actual[at] += 5;
        const history = [_]u32{ 9, 31 };
        var full: Rows = .{};
        defer full.values.deinit(t.allocator);
        try ple_rows.stage(t.failing_allocator, &table, "t", view, 0, &history, &actual, width, {}, &full, null);
        const expected = history ++ actual;
        for (0..actual.len) |i| {
            var isolated: Rows = .{};
            defer isolated.values.deinit(t.allocator);
            try ple_rows.stage(t.allocator, &table, "t", view, 0, expected[0 .. history.len + i], actual[i..][0..1], width, {}, &isolated, null);
            const off = i * 4 * width;
            try t.expectEqualSlices(u16, isolated.values.items, full.values.items[off..][0 .. 4 * width]);
        }
    }
    try t.expect(recorder.ranges.items.len > 0);
}

test "Qwen4 PLE read-ahead: one fresh index window serves advice and lookup across size changes" {
    var policy = try ngram.Policy.init(t.allocator, 3, 2, 64, 0, 700, 7, 1);
    defer policy.deinit();
    const view = policy.view();
    var tokens: [80]u32 = @splat(7);
    var window: ple_rows.Window = .{};
    defer window.deinit(t.allocator);
    try t.expectError(error.OutOfMemory, window.select(t.failing_allocator, view, 0, &.{}, &tokens));
    for ([_]usize{ 0, 1, 9, 64, 65, 80, 2, 66 }) |n| {
        const a = if (n <= 64) t.failing_allocator else t.allocator;
        if (n > 0) tokens[n - 1] +%= 1;
        const history = [_]u32{ 9, @intCast(n % 30) };
        const ids = try window.select(a, view, 0, &history, tokens[0..n]);
        try t.expectEqual(n * 4, ids.len);
        var tail = history;
        var expected: [4]usize = undefined;
        for (tokens[0..n], 0..) |token, i| {
            try view.step(&tail, token, &expected);
            try t.expectEqualSlices(usize, &expected, ids[i * 4 ..][0..4]);
        }
    }
}
