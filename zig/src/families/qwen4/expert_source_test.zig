//! Every expert read through the arena equals its tensors' bytes, whole or cut by a shard boundary.
const std = @import("std");
const core = @import("core");
const catalog = @import("expert_catalog.zig");
const source = @import("expert_source.zig");
const Source = source.Source;
const fixture = @import("reader_fixture.zig");
const moe = @import("moe_geometry.zig");
const fsr = core.fsr;
const t = std.testing;
const io = t.io;

const n = 32;
const k = 64;
const layers = 2;
const experts = 3;

/// One projection's codes and scales as header items; every byte depends on its place.
fn put(mem: std.mem.Allocator, to: *[2]std.ArrayList(fixture.Item), layer: usize, expert: usize, p: usize, seed: *std.Random.DefaultPrng, short: bool, coarse: bool) !void {
    const rows: usize = if (p == 2) k else n;
    const cols: usize = if (p == 2) n else k;
    for ([_][]const u8{ "weight", "weight_scale" }, [_]usize{ 2, 16 }, 0..) |suffix, per, c| {
        const width = cols / if (coarse and c == 1) 2 * per else per;
        const bytes = try mem.alloc(u8, (rows - @intFromBool(short)) * width);
        seed.random().bytes(bytes);
        var shape: @FieldType(fixture.Item, "shape") = .{ .rank = 2 };
        shape.dims[0] = rows - @intFromBool(short);
        shape.dims[1] = width;
        const name = try std.fmt.allocPrint(mem, "model.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ layer, expert, catalog.projections[p], suffix });
        try to[c].append(mem, .{ .name = name, .shape = shape, .dtype = if (c == 0) "U8" else "F8_E4M3", .bytes = bytes });
    }
}

pub const Shape = struct { scale: f32 = 0.25, reorder: bool = false, cut: ?usize = null, short: ?usize = null, coarse: ?usize = null, twice: bool = false, omit: bool = false };

/// Two shards: `cut` names the key whose down_proj starts the second one.
fn write(mem: std.mem.Allocator, dir: std.Io.Dir, shape: Shape) !void {
    var seed = std.Random.DefaultPrng.init(0x35b);
    var shards: [2]std.ArrayList(fixture.Item) = @splat(.empty);
    var which: usize = 0;
    for (0..layers * experts) |key| {
        if (shape.cut == null and key == experts) which = 1;
        const order: [3]usize = if (shape.reorder and key == 4) .{ 2, 0, 1 } else .{ 0, 1, 2 };
        var runs: [2][2]std.ArrayList(fixture.Item) = @splat(@splat(.empty));
        for (order) |p| {
            const second = which == 1 or (shape.cut == key and p == 2);
            if (shape.omit and key == 5 and p == 1) continue;
            try put(mem, &runs[@intFromBool(second)], key / experts, key % experts, p, &seed, shape.short == key and p == 1, shape.coarse == key and p == 1);
        }
        for (&shards, runs) |*shard, run| for (run) |items| try shard.appendSlice(mem, items.items);
        if (shape.cut == key) which = 1;
    }
    for (0..layers * experts * 3) |i| {
        const bytes = try mem.create([4]u8);
        std.mem.writeInt(u32, bytes, @bitCast(shape.scale * @as(f32, @floatFromInt(1 + i))), .little);
        try shards[1].append(mem, .{ .name = try std.fmt.allocPrint(mem, "model.layers.{d}.mlp.experts.{d}.{s}.weight_scale_2", .{ i / 3 / experts, i / 3 % experts, catalog.projections[i % 3] }), .shape = .{ .rank = 0 }, .dtype = "F32", .bytes = bytes });
    }
    if (shape.twice) try shards[1].append(mem, shards[0].items[0]);
    for (shards, [_][]const u8{ "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors" }) |shard, name|
        try dir.writeFile(io, .{ .sub_path = name, .data = try fixture.image(mem, shard.items, null) });
}

pub const Opened = struct {
    ck: core.Checkpoint,
    tmp: std.testing.TmpDir,

    pub fn init(mem: std.mem.Allocator, shape: Shape) !Opened {
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        try write(mem, tmp.dir, shape);
        return .{ .ck = try core.Checkpoint.openModelLazy(t.allocator, io, try tmp.dir.realPathFileAlloc(io, ".", mem)), .tmp = tmp };
    }
    pub fn deinit(o: *Opened) void {
        o.ck.close();
        o.tmp.cleanup();
    }
    /// Skips the calling test where the shards' file system has no direct reads.
    pub fn needDirect(o: *const Opened) !void {
        for (o.ck.files.items) |shard| try fsr.direct_test_support.needDirect(shard.path);
    }
};

/// Every expert through an arena of `slots` slots, half of them read ahead: compared with the checkpoint's tensors.
fn compare(ck: *core.Checkpoint, cat: *const catalog.Catalog, prefix: []const u8, per: usize, slots: usize, step: usize) !usize {
    const a = t.allocator;
    const files = try a.alloc(fsr.file.File, ck.files.items.len);
    defer a.free(files);
    var opened: usize = 0;
    defer for (files[0..opened]) |f| f.close();
    for (ck.files.items, files) |*f, *to| {
        to.* = try fsr.file.File.open(f.path);
        opened += 1;
    }
    var slabs: [catalog.components][]u8 = @splat(&.{});
    defer for (slabs) |slab| a.free(slab);
    for (&slabs, cat.strides) |*slab, stride| slab.* = try a.alloc(u8, slots * stride);
    var pool = try fsr.arena.ArenaOf(Source, catalog.components).init(a, .{ .files = files, .splits = cat.splits }, cat.spans, cat.strides, slabs);
    defer pool.deinit();
    var name: [320]u8 = undefined;
    var same: usize = 0;
    var key: usize = 0;
    while (key < cat.spans.len) : (key += 2 * step) {
        const next = key + step;
        try pool.demand(&.{key});
        if (next < cat.spans.len) {
            try pool.forecast(&.{next});
            try pool.demand(&.{ key, next });
        }
        for ([_]usize{ key, next }) |id| {
            if (id >= cat.spans.len) continue;
            const slot: usize = @intCast(pool.clock.map[id]);
            for (catalog.projections, 0..) |projection, p| for ([_][]const u8{ "weight", "weight_scale" }, 0..) |suffix, c| {
                const mark = ck.lazyMark();
                const want = try ck.get(try std.fmt.bufPrint(&name, "{s}layers.{d}.mlp.experts.{d}.{s}.{s}", .{ prefix, id / per, id % per, projection, suffix }));
                const run = cat.layout[c];
                if (!std.mem.eql(u8, want.bytes, slabs[c][slot * cat.strides[c] + run.offset[p] ..][0..run.length[p]])) return error.ExpertBytesDiffer;
                same += want.bytes.len;
                ck.unmapLazy(mark);
            };
        }
    }
    return same;
}

test "Qwen4 NVFP4 expert source: whole, reordered and shard-cut experts read back as their tensors' exact bytes" {
    if (comptime !fsr.file.supported) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for ([_]Shape{ .{}, .{ .reorder = true }, .{ .cut = 1 }, .{ .cut = 2, .reorder = true } }, [_]usize{ 0, 2, 2, 4 }) |shape, splits| {
        var o = try Opened.init(arena.allocator(), shape);
        defer o.deinit();
        try o.needDirect();
        var cat = try catalog.open(t.allocator, o.ck.files.items, "model.", layers, experts);
        defer cat.deinit();
        try t.expectEqual(splits, cat.splits.len);
        try t.expectEqual([2]usize{ 3 * n * k / 2, 3 * n * k / 16 }, cat.strides);
        try t.expectEqual(layers * experts * (cat.strides[0] + cat.strides[1]), try compare(&o.ck, &cat, "model.", experts, 2, 1));
    }
}

test "Qwen4 NVFP4 expert catalog: missing, repeated and uneven tensors, and scales of another group size, are refused" {
    if (comptime !core.safetensors.File.Lazy.supported) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for ([_]Shape{ .{ .omit = true }, .{ .twice = true }, .{ .short = 3 }, .{ .cut = 0 }, .{ .coarse = 3 } }, [_]anyerror{ error.MissingTensor, error.DuplicateTensor, error.Qwen4ExpertLayoutVaries, error.Qwen4ExpertRunNotContiguous, error.InvalidNvfp4ExpertLayout }) |shape, want| {
        var o = try Opened.init(arena.allocator(), shape);
        defer o.deinit();
        try t.expectError(want, catalog.open(t.allocator, o.ck.files.items, "model.", layers, experts));
    }
}

test "Qwen4 NVFP4 expert source: a request inside a split run reads its part, and one past it is refused" {
    if (comptime !fsr.file.supported) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var o = try Opened.init(arena.allocator(), .{ .cut = 1 });
    defer o.deinit();
    try o.needDirect();
    var cat = try catalog.open(t.allocator, o.ck.files.items, "model.", layers, experts);
    defer cat.deinit();
    const s = try Source.open(t.allocator, o.ck.files.items, cat.splits);
    defer s.close(t.allocator);
    const span = cat.spans[1][0];
    try t.expectEqual(s.files.len, span.file);
    const whole = try arena.allocator().alloc(u8, span.length);
    var stats: fsr.reader.Stats = .{};
    try s.readMany(&.{.{ .span = span, .destination = whole }}, &stats);
    var part: [700]u8 = undefined;
    const from = 2 * n * k / 2 - 300; // across the gate and up piece and the down piece
    try s.readMany(&.{.{ .span = .{ .file = span.file, .offset = span.offset + from, .length = part.len }, .destination = &part }}, &stats);
    try t.expectEqualSlices(u8, whole[from..][0..part.len], &part);
    try t.expectError(error.InvalidTensorSpan, s.readMany(&.{.{ .span = .{ .file = span.file, .offset = span.offset + span.length - 1, .length = 2 }, .destination = part[0..2] }}, &stats));
    try t.expectError(error.InvalidTensorSpan, s.readMany(&.{.{ .span = .{ .file = span.file, .offset = cat.splits.len << catalog.split_shift, .length = 2 }, .destination = part[0..2] }}, &stats));
}

test "Qwen4 NVFP4 expert source: a shard resized after the arena opens is refused for whole and split experts" {
    if (comptime !fsr.file.supported) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    // expert 1 is split over both shards; 0 is whole in the first and 2 in the second
    for ([_]usize{ 0, 1 }, [_]i64{ 1, -1 }, [_]usize{ 0, 2 }) |shard, by, whole| {
        var o = try Opened.init(arena.allocator(), .{ .cut = 1 });
        defer o.deinit();
        try o.needDirect();
        var cat = try catalog.open(t.allocator, o.ck.files.items, "model.", layers, experts);
        defer cat.deinit();
        const s = try Source.open(t.allocator, o.ck.files.items, cat.splits);
        defer s.close(t.allocator);
        var slabs: [catalog.components][]u8 = undefined;
        for (&slabs, cat.strides) |*slab, stride| slab.* = try arena.allocator().alloc(u8, 2 * stride);
        var pool = try fsr.arena.ArenaOf(Source, catalog.components).init(t.allocator, s, cat.spans, cat.strides, slabs);
        defer pool.deinit();
        const file = try o.tmp.dir.openFile(io, std.fs.path.basename(o.ck.files.items[shard].path), .{ .mode = .read_write });
        defer file.close(io);
        try file.setLength(io, @intCast(@as(i64, @intCast(s.files[shard].size)) + by));
        for ([_]usize{ whole, 1 }) |key| {
            try t.expectError(error.CheckpointChanged, pool.demand(&.{key}));
            try t.expectEqual(-1, pool.clock.map[key]);
        }
    }
}

test "Qwen4 NVFP4 expert source: a shard replaced by its copy, or rewritten while it opens with its old mtime, is refused" {
    if (comptime !fsr.file.supported) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for ([_]enum { none, rewrite, copy }{ .none, .rewrite, .copy }) |change| {
        var o = try Opened.init(arena.allocator(), .{});
        defer o.deinit();
        try o.needDirect();
        const shard = &o.ck.files.items[1];
        const name = std.fs.path.basename(shard.path);
        const before = try core.digest_cache.Key.ofHandle(shard.file.handle);
        const was = try shard.file.stat(io);
        switch (change) {
            .none => {},
            .rewrite => {
                // Linux stamps files from a clock whose ticks are up to 10 ms apart
                try std.Io.sleep(io, .fromMilliseconds(30), .awake);
                const file = try o.tmp.dir.openFile(io, name, .{ .mode = .read_write });
                defer file.close(io);
                try file.writePositionalAll(io, "x", was.size - 1);
                try file.setTimestamps(io, .{ .modify_timestamp = .{ .new = was.mtime } });
            },
            .copy => {
                try o.tmp.dir.writeFile(io, .{ .sub_path = "next", .data = try o.tmp.dir.readFileAlloc(io, name, arena.allocator(), .unlimited) });
                try o.tmp.dir.rename("next", o.tmp.dir, name, io);
            },
        }
        const f = try fsr.file.File.open(shard.path);
        defer f.close();
        const refused = error.CheckpointChanged;
        if (change == .none) try source.requireSame(before, was.size, f) else try t.expectError(refused, source.requireSame(before, was.size, f));
        try t.expectError(refused, source.requireSame(before, was.size + 1, f));
        // Not detected: a rewrite that ended before this open and kept the inode and the length.
        const opened = Source.open(t.allocator, o.ck.files.items, &.{});
        if (change == .copy) try t.expectError(refused, opened) else (try opened).close(t.allocator);
    }
}

test "Qwen4 NVFP4 expert source: every expert of the checkpoint in TF_QWEN4_NVFP4_REAL equals its tensors' bytes" {
    if (comptime !fsr.file.supported) return error.SkipZigTest;
    const dir = @import("sys").getenv("TF_QWEN4_NVFP4_REAL") orelse return error.SkipZigTest;
    var ck = try core.Checkpoint.openModelLazy(t.allocator, io, dir);
    defer ck.close();
    const prefix = "model.language_model.";
    var cat = try catalog.open(t.allocator, ck.files.items, prefix, 40, moe.experts);
    defer cat.deinit();
    const same = try compare(&ck, &cat, prefix, moe.experts, 8, 1);
    try t.expectEqual(cat.spans.len * (cat.strides[0] + cat.strides[1]), same);
    std.debug.print("{d} experts, {d} split runs, {d} bytes equal\n", .{ cat.spans.len, cat.splits.len, same });
}
