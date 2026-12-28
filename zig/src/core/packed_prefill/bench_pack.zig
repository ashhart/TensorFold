//! Linux host microbenchmark: zig build-exe -O ReleaseFast -lc zig/src/core/packed_prefill/bench_pack.zig
const std = @import("std");
const pack = @import("pack.zig");
const cohort = @import("cohort.zig");

const Case = struct { shape: usize, lengths: []const u32, padded: bool = true };
const cases = [_]Case{
    .{ .shape = 0, .lengths = &.{ 59, 69 } },
    .{ .shape = 1, .lengths = &.{ 43, 45, 59, 61 } },
    .{ .shape = 4, .lengths = &.{ 117, 119, 125, 127, 129, 131, 135, 141 } },
    .{ .shape = 7, .lengths = &.{ 189, 211, 241, 257 } },
    .{ .shape = 7, .lengths = &.{ 189, 211, 241, 257 }, .padded = false },
    .{ .shape = 6, .lengths = &.{ 59, 61, 61, 63, 63, 63, 65, 65, 65, 65, 65, 65, 65, 65, 65, 69 } },
};

fn snapshot(io: std.Io, batch: *const pack.PackedPrefillBatch) !void {
    const out = std.Io.File.stdout();
    inline for (.{ batch.lane_count, batch.active_tokens, batch.padded_tokens }) |value|
        try out.writeStreamingAll(io, std.mem.asBytes(&value));
    inline for (.{ batch.tokens, batch.positions, batch.lane_indices, batch.kv_offsets, batch.sample_mask, batch.sample_rows }) |slice|
        try out.writeStreamingAll(io, std.mem.sliceAsBytes(slice));
    for (batch.lanes) |lane| {
        inline for (@typeInfo(pack.LaneDescriptor).@"struct".field_names) |name| {
            const value = @field(lane, name);
            try out.writeStreamingAll(io, std.mem.asBytes(&value));
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2 or args.len > 3) return error.ExpectedCaseAndOptionalDump;
    const id = try std.fmt.parseInt(usize, args[1], 10);
    if (id >= cases.len) return error.UnknownCase;
    const c = cases[id];
    const shape = cohort.default_shapes[c.shape];
    const opts: pack.BuildOptions = .{ .pad_to_shape = c.padded, .pad_token_id = 0xdead_beef };
    var tokens: [1024]u32 = undefined;
    var rng = std.Random.DefaultPrng.init(18128);
    for (&tokens) |*token| token.* = rng.random().uintLessThan(u32, 151936);
    var inputs: [cohort.max_batch]pack.LaneInput = undefined;
    var offset: usize = 0;
    const region_rows = 8192;
    for (c.lengths, inputs[0..c.lengths.len], 0..) |len, *input, i| {
        input.* = .{
            .request_id = 10 + i,
            .lane_id = @intCast(2 * i),
            .offer_index = @intCast(3 * i),
            .tokens = tokens[offset..][0..len],
            .pos_offset = @intCast(if (i % 2 == 0) 0 else 512 + i),
            .kv_base = (@as(u64, 1) << 34) + i * region_rows,
            .kv_capacity = region_rows,
        };
        offset += len;
    }
    var storage: [65536]u8 align(64) = undefined;
    var scratch = std.heap.FixedBufferAllocator.init(&storage);
    const a = scratch.allocator();
    if (args.len == 3) {
        if (!std.mem.eql(u8, args[2], "dump")) return error.ExpectedDump;
        var batch = try pack.PackedPrefillBatch.build(a, shape, inputs[0..c.lengths.len], opts);
        defer batch.deinit(a);
        return snapshot(init.io, &batch);
    }
    const reps = 80_000;
    for (0..2048) |_| try iterate(&scratch, shape, inputs[0..c.lengths.len], opts);
    const wall_start = std.Io.Clock.awake.now(init.io);
    const cpu_start = std.Io.Clock.cpu_thread.now(init.io);
    for (0..reps) |_| try iterate(&scratch, shape, inputs[0..c.lengths.len], opts);
    const cpu = cpu_start.durationTo(std.Io.Clock.cpu_thread.now(init.io)).toNanoseconds();
    const wall = wall_start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds();
    var buf: [128]u8 = undefined;
    const line = try std.fmt.bufPrint(&buf, "{d} {d} {d}\n", .{ reps, cpu, wall });
    try std.Io.File.stdout().writeStreamingAll(init.io, line);
}

noinline fn iterate(scratch: *std.heap.FixedBufferAllocator, shape: cohort.PackedShape, inputs: []const pack.LaneInput, opts: pack.BuildOptions) !void {
    const a = scratch.allocator();
    var batch = try pack.PackedPrefillBatch.build(a, shape, inputs, opts);
    std.mem.doNotOptimizeAway(&batch);
    batch.deinit(a);
    scratch.reset();
}
