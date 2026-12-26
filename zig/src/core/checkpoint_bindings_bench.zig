//! Benchmark the production shard binding check on in-memory inventories from a published weight map.
const std = @import("std");
const bindings = @import("checkpoint_bindings.zig");
const st = @import("safetensors.zig");

const entry: st.Entry = .{ .dtype = .u8, .rank = 1, .shape = @splat(1), .begin = 0, .end = 1 };

fn less(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

fn refusal(result: anyerror!void) ![]const u8 {
    result catch |err| {
        if (err != error.IndexTensorShardMismatch) return err;
        return @errorName(err);
    };
    return error.ControlWasAccepted;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var arena: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 3) return error.ExpectedIndexAndIterationCount;
    const iterations = try std.fmt.parseInt(usize, args[2], 10);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, args[1], a, .limited(st.index.max_bytes));
    const map = try st.index.weightMap(try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}));

    var inventories: std.StringArrayHashMapUnmanaged(st.Header) = .empty;
    for (map.keys(), map.values()) |tensor, shard| {
        const slot = try inventories.getOrPut(a, shard.string);
        if (!slot.found_existing) slot.value_ptr.* = .empty;
        try slot.value_ptr.put(a, tensor, entry);
    }
    const names = try a.dupe([]const u8, inventories.keys());
    if (names.len == 0) return error.EmptyInventory;
    std.mem.sort([]const u8, names, {}, less);
    const files = try a.alloc(st.File, names.len);
    for (files, names) |*file, name| file.names = inventories.get(name).?;

    var scratch: std.heap.ArenaAllocator = .init(init.gpa);
    defer scratch.deinit();
    const work = scratch.allocator();
    try bindings.check(work, map, names, files, &.{});
    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        _ = scratch.reset(.retain_capacity);
        try bindings.check(work, map, names, files, &.{});
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;

    const extra = "__bench_unindexed_tensor__";
    if (map.contains(extra)) return error.ControlNameAlreadyIndexed;
    try files[0].names.put(a, extra, entry);
    const extra_result = try refusal(bindings.check(work, map, names, files, &.{}));
    _ = files[0].names.swapRemove(extra);
    const missing = files[0].names.keys()[0];
    _ = files[0].names.swapRemove(missing);
    const missing_result = try refusal(bindings.check(work, map, names, files, &.{}));
    std.debug.print("{d} {d} {d} ok {s} {s}\n", .{ ns, map.count(), names.len, extra_result, missing_result });
}
