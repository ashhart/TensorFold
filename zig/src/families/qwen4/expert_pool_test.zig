//! The bounded NVFP4 expert pool on small synthetic checkpoints: its limit, its order of evictions and its failures.
const std = @import("std");
const core = @import("core");
const catalog = @import("expert_catalog.zig");
const pool = @import("expert_pool.zig");
const Source = @import("expert_source.zig").Source;
const fixture = @import("expert_source_test.zig");
const t = std.testing;
const direct = core.fsr.file.supported;

const small: pool.Shape = .{ .layers = 2, .experts = 3, .hidden = 64, .intermediate = 32, .top = 2, .rows = 1 };
const one = 3 * 64 * 32 / 2 + 3 * 64 * 32 / 16;

/// The checkpoint's shards through ordinary reads on any host; reads of a `broken` shard fail.
const Plain = struct {
    const Shard = struct { file: std.Io.File, broken: bool = false };
    files: []Shard,
    splits: []const catalog.Split,

    pub fn open(a: std.mem.Allocator, shards: []const core.safetensors.File, splits: []const catalog.Split) !Plain {
        const files = try a.alloc(Shard, shards.len);
        for (shards, files) |shard, *f| f.* = .{ .file = shard.file };
        return .{ .files = files, .splits = splits };
    }
    pub fn close(s: Plain, a: std.mem.Allocator) void {
        a.free(s.files);
    }
    pub fn fileSize(s: Plain, which: usize) !u64 {
        return if (which == s.files.len) @as(u64, s.splits.len) << catalog.split_shift else s.files[which].file.length(t.io);
    }
    pub fn readAt(s: Plain, which: usize, out: []u8, offset: u64) !usize {
        if (which < s.files.len) return if (s.files[which].broken) error.ReadFailed else s.files[which].file.readPositionalAll(t.io, out, offset);
        const split = s.splits[@intCast(offset >> catalog.split_shift)];
        const from: usize = @intCast(offset & ((1 << catalog.split_shift) - 1));
        for (split.pieces[0..split.count]) |piece| if (from >= piece.slot_offset and from < piece.slot_offset + piece.length) {
            const at = from - piece.slot_offset;
            return s.readAt(piece.file, out[0..@min(out.len, piece.length - at)], piece.offset + at);
        };
        return 0;
    }
};

/// Heap memory in the place of the GPU's shared buffers.
fn Rig(comptime Reader: type) type {
    return struct {
        const Self = @This();
        opened: fixture.Opened,
        plan: pool.Plan,
        pool: pool.PoolOf(Reader),
        spare: ?std.c.fd_t = null, // a write-only descriptor: its size is right and every read of it fails

        fn init(a: std.mem.Allocator, shape: fixture.Shape, limit: u64) !Self {
            var opened = try fixture.Opened.init(a, shape);
            errdefer opened.deinit();
            if (Reader == Source) try opened.needDirect();
            const plan = try pool.Plan.of(small, limit);
            return .{ .plan = plan, .pool = try openPool(Reader, a, &opened.ck, plan), .opened = opened };
        }
        fn deinit(r: *Self) void {
            if (Reader == Source) if (r.spare) |fd| {
                _ = std.c.close(fd);
            };
            r.pool.close();
            r.opened.deinit();
        }

        /// Reads of shard `which` fail until the next call; its size stays right.
        fn toggle(r: *Self, which: usize) !void {
            if (Reader == Plain) {
                r.pool.source.files[which].broken = !r.pool.source.files[which].broken;
                return;
            }
            if (r.spare == null) r.spare = std.c.open(r.opened.ck.files.items[which].path, .{ .ACCMODE = .WRONLY });
            try t.expect(r.spare.? >= 0);
            std.mem.swap(std.c.fd_t, &@constCast(r.pool.source.files)[which].fd, &r.spare.?);
        }

        /// How many experts are mapped, each to a slot of its own that holds its own tensors' bytes and scales.
        fn check(r: *Self) !usize {
            const m = &r.pool.memory;
            var used: [8]bool = @splat(false);
            var mapped: usize = 0;
            var name: [320]u8 = undefined;
            for (m.map, 0..) |at, key| {
                if (at < 0) continue;
                const slot: usize = @intCast(at);
                try t.expect(!used[slot]);
                used[slot] = true;
                mapped += 1;
                for (catalog.projections, 0..) |projection, p| {
                    for ([_][]const u8{ "weight", "weight_scale", "weight_scale_2" }, 0..) |suffix, c| {
                        const want = try r.opened.ck.get(try std.fmt.bufPrint(&name, "model.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ key / small.experts, key % small.experts, projection, suffix }));
                        if (c == 2) {
                            try t.expectEqualSlices(u8, want.bytes, std.mem.asBytes(&m.scales[p][slot]));
                            continue;
                        }
                        const run = r.pool.catalog.layout[c];
                        try t.expectEqualSlices(u8, want.bytes, m.slabs[c][slot * r.pool.catalog.strides[c] + run.offset[p] ..][0..run.length[p]]);
                    }
                }
            }
            return mapped;
        }
    };
}

fn openPool(comptime Reader: type, a: std.mem.Allocator, ck: *core.Checkpoint, plan: pool.Plan) !pool.PoolOf(Reader) {
    var memory: pool.Memory = .{ .slabs = undefined, .map = try a.alloc(i32, try small.keys()), .scales = undefined };
    for (&memory.slabs, 0..) |*slab, i| slab.* = try a.alloc(u8, try plan.slab(small, i));
    for (&memory.scales) |*slots| {
        slots.* = try a.alloc(f32, plan.pool.slots);
        @memset(slots.*, 0);
    }
    return .open(t.allocator, ck, "model.", small, memory);
}

/// `case(Reader, mem)` on the portable reader, and on the pool's own where it runs.
fn onReaders(comptime case: anytype) !void {
    if (comptime !core.safetensors.File.Lazy.supported) return error.SkipZigTest;
    inline for (.{ Plain, Source }) |Reader| if (comptime Reader == Plain or direct) {
        var arena = std.heap.ArenaAllocator.init(t.allocator);
        defer arena.deinit();
        try case(Reader, arena.allocator());
    };
}

test "Qwen4 NVFP4 expert pool: the experts never pass the limit, and one below the widest pass is refused" {
    const serving: pool.Shape = .{ .layers = 40, .experts = 256, .hidden = 2048, .intermediate = 512, .top = 8, .rows = 16 };
    const expert = 1_769_472;
    const least = 128 * expert;
    try t.expectError(error.ExpertPoolTooSmall, pool.Plan.of(serving, 0));
    try t.expectError(error.ExpertPoolTooSmall, pool.Plan.of(serving, least - 1));
    for ([_]u64{ least, least + 1, least + expert - 1, least + expert, 1 << 30, 10240 * expert - 1 }) |limit| {
        const p = try pool.Plan.of(serving, limit);
        try t.expect(p.pool.slabs <= limit and limit - p.pool.slabs < expert);
        try t.expectEqual(p.pool.slabs, try p.slab(serving, 0) + try p.slab(serving, 1));
    }
    // Past every expert the pool stops growing, and past one layer's experts a wider pass needs no more.
    for ([_]u64{ 10240 * expert, std.math.maxInt(u64) }) |limit| try t.expectEqual(10240, (try pool.Plan.of(serving, limit)).pool.slots);
    for ([_]usize{ 1, 16, 31, 32, 128, 8192 }, [_]u64{ 8, 128, 248, 256, 256, 256 }) |rows, slots| {
        var wide = serving;
        wide.rows = rows;
        try t.expectEqual(slots * expert, try pool.Plan.least(wide));
        try t.expectError(error.ExpertPoolTooSmall, pool.Plan.of(wide, slots * expert - 1));
        try t.expectEqual(slots, (try pool.Plan.of(wide, slots * expert)).pool.slots);
    }
}

fn fixedOrder(comptime Reader: type, mem: std.mem.Allocator) !void {
    for ([_]fixture.Shape{ .{}, .{ .cut = 1, .reorder = true } }) |shape| {
        var first: [240][6]i32 = undefined;
        for (0..3) |run| {
            var r = try Rig(Reader).init(mem, shape, 3 * one + one / 2);
            defer r.deinit();
            try t.expectEqual(3, r.plan.pool.slots);
            var prng = std.Random.DefaultPrng.init(35);
            for (&first, 0..) |*seen, i| {
                const layer = i % small.layers;
                const picks = [2]i32{ prng.random().uintLessThan(u8, 3), prng.random().uintLessThan(u8, 3) };
                try r.pool.demand(layer, &picks);
                for (picks) |id| try t.expect(r.pool.memory.map[layer * small.experts + @as(usize, @intCast(id))] >= 0);
                try t.expect(try r.check() <= 3);
                if (run == 0) seen.* = r.pool.memory.map[0..6].* else try t.expectEqualSlices(i32, seen, r.pool.memory.map);
            }
            const clock = &r.pool.arena.clock;
            try t.expect(clock.evictions > 20 and clock.hits > 20);
            try t.expectEqual(r.pool.arena.demand_misses, clock.evictions + 3);
            try t.expectEqual(r.pool.arena.demand_misses * one, r.pool.arena.io.logical_bytes);
        }
    }
}
test "Qwen4 NVFP4 expert pool: a fixed order of demands evicts the same experts every run, and each slot holds its own" {
    try onReaders(fixedOrder);
}

fn everyExpert(comptime Reader: type, mem: std.mem.Allocator) !void {
    var r = try Rig(Reader).init(mem, .{}, std.math.maxInt(u64));
    defer r.deinit();
    for (0..12) |i| try r.pool.demand(i % 2, &.{ @intCast(i % 3), @intCast((i + 1) % 3) });
    try t.expectEqual(6, try r.check());
    try t.expectEqual(0, r.pool.arena.clock.evictions);
    try t.expectEqual(6, r.pool.arena.demand_misses);
}
test "Qwen4 NVFP4 expert pool: a pool of every expert never evicts" {
    try onReaders(everyExpert);
}

fn failedRead(comptime Reader: type, mem: std.mem.Allocator) !void {
    // The second shard holds layer 1 whole, or, cut after key 1's gate and up, that expert's down_proj as well.
    for ([_]struct { shape: fixture.Shape, good: usize, bad: usize, picks: [2]i32 }{
        .{ .shape = .{}, .good = 0, .bad = 1, .picks = .{ 0, 2 } },
        .{ .shape = .{ .cut = 1 }, .good = 1, .bad = 0, .picks = .{ 1, 1 } },
    }) |case| for ([_]usize{ 2, 4 }) |slots| {
        var r = try Rig(Reader).init(mem, case.shape, slots * one);
        defer r.deinit();
        try r.pool.demand(case.good, &.{ 0, 1 });
        try r.toggle(1);
        for (0..2) |_| {
            try t.expectError(error.ReadFailed, r.pool.demand(case.bad, &case.picks));
            for (0..small.experts) |id| try t.expectEqual(-1, r.pool.memory.map[case.bad * small.experts + id]);
            // Free slots were enough: the experts held before are still mapped, and still their own bytes.
            const held = try r.check();
            try t.expect(if (slots == 4) held == 2 else held < 2);
        }
        try r.toggle(1);
        try r.pool.demand(case.bad, &case.picks);
        for (case.picks) |id| try t.expect(r.pool.memory.map[case.bad * small.experts + @as(usize, @intCast(id))] >= 0);
        _ = try r.check();
    };
}
test "Qwen4 NVFP4 expert pool: a failed read publishes nothing, and the next good one does" {
    try onReaders(failedRead);
}

test "Qwen4 NVFP4 expert pool: a shard resized while the pool is open publishes nothing" {
    if (comptime !direct) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var r = try Rig(Source).init(arena.allocator(), .{}, 2 * one);
    defer r.deinit();
    try r.pool.demand(0, &.{ 0, 1 });
    const file = try r.opened.tmp.dir.openFile(t.io, std.fs.path.basename(r.opened.ck.files.items[1].path), .{ .mode = .read_write });
    defer file.close(t.io);
    const size = r.pool.source.files[1].size;
    try file.setLength(t.io, size + 1);
    try t.expectError(error.CheckpointChanged, r.pool.demand(1, &.{ 0, 2 }));
    for ([_]usize{ 3, 4, 5 }) |key| try t.expectEqual(-1, r.pool.memory.map[key]);
    try file.setLength(t.io, size);
    try r.pool.demand(1, &.{ 0, 2 });
    try t.expectEqual(2, try r.check());
}

test "Qwen4 NVFP4 expert pool: a shard resized between the checkpoint's open and the pool's is refused" {
    if (comptime !direct) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    const plan = try pool.Plan.of(small, 2 * one);
    for ([_]bool{ true, false }) |lazy| for (0..2) |which| for ([_]i64{ 0, 1, 4096, -1, -5000 }) |by| {
        var opened = try fixture.Opened.init(mem, .{});
        defer opened.deinit();
        try opened.needDirect();
        const path = opened.ck.files.items[which].path;
        // The engine maps its checkpoint whole unless it is told to map tensors one at a time.
        var whole = try core.Checkpoint.openModel(t.allocator, t.io, std.fs.path.dirname(path).?);
        defer whole.close();
        const file = try opened.tmp.dir.openFile(t.io, std.fs.path.basename(path), .{ .mode = .read_write });
        defer file.close(t.io);
        try file.setLength(t.io, @intCast(@as(i64, @intCast(try file.length(t.io))) + by));
        const made = openPool(Source, mem, if (lazy) &opened.ck else &whole, plan);
        if (by != 0) try t.expectError(error.CheckpointChanged, made) else {
            var p = try made;
            p.close();
        }
    };
}

test "Qwen4 NVFP4 expert pool: a shard replaced under its path after the checkpoint opened is refused" {
    if (comptime !direct) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    const plan = try pool.Plan.of(small, 2 * one);
    for (0..2) |which| {
        var opened = try fixture.Opened.init(mem, .{});
        defer opened.deinit();
        try opened.needDirect();
        const name = std.fs.path.basename(opened.ck.files.items[which].path);
        // The same size and header with another last weight byte, as a requantized shard has.
        const image = try opened.tmp.dir.readFileAlloc(t.io, name, mem, .unlimited);
        image[image.len - 1] ^= 1;
        try opened.tmp.dir.writeFile(t.io, .{ .sub_path = "next", .data = image });
        try opened.tmp.dir.rename("next", opened.tmp.dir, name, t.io);
        try t.expectError(error.CheckpointChanged, openPool(Source, mem, &opened.ck, plan));
    }
}

fn refusals(comptime Reader: type, mem: std.mem.Allocator) !void {
    var r = try Rig(Reader).init(mem, .{}, 2 * one);
    defer r.deinit();
    for ([_]i32{ -1, 3 }) |id| try t.expectError(error.InvalidExpert, r.pool.demand(0, &.{ 0, id }));
    for ([_][]const i32{ &.{}, &.{ 0, 1, 2 } }) |picks| try t.expectError(error.Qwen4RouterShape, r.pool.demand(0, picks));
    try t.expectError(error.Qwen4RouterShape, r.pool.demand(2, &.{0}));
    try t.expectEqual(0, try r.check());
    for ([_]f32{ 0, -1, std.math.inf(f32), std.math.nan(f32) }) |scale|
        try t.expectError(error.Qwen4ExpertScale, Rig(Reader).init(mem, .{ .scale = scale }, 2 * one));
}
test "Qwen4 NVFP4 expert pool: picks outside the plan and unusable scales are refused" {
    try onReaders(refusals);
}
