//! Sequence-cache buffer allocation, including borrowed carved planes and rollback after failed fills.
const std = @import("std");
const cuda = @import("cuda");

/// Grow sparse attention score storage after draining the old allocation.
pub fn reserveScores(e: anytype, need: usize, origin: @import("cuda_prefill_telemetry.zig").Origin) !u64 {
    var replaced = false;
    if (e.scores) |*b| {
        if (b.len >= need) return b.ptr;
        try e.complete();
        e.prefill_memory.noteScoreReplacementAttempt(origin);
        replaced = true;
        e.round_graph.clear();
        e.graphs.clear(e.gpa);
        b.free();
        e.scores = null;
    }
    e.prefill_memory.noteScoreAllocationAttempt(origin);
    e.scores = cuda.DeviceBuffer.alloc(e.driver, need) catch |err| {
        e.prefill_memory.noteScoreAllocationFailure(origin, replaced);
        return err;
    };
    e.prefill_memory.recordScores(origin, need, replaced);
    return e.scores.?.ptr;
}

/// Grow pass storage after draining the old allocation.
pub fn reserveScratch(comptime S: @import("cuda_shape.zig").Shape, e: anytype, rows: usize, origin: @import("cuda_prefill_telemetry.zig").Origin) !*@import("cuda_batch_state.zig").NS(S).Scratch {
    var cap = rows;
    var replaced = false;
    if (e.batch_s) |*bs| {
        if (@import("cuda_scratch_sizes.zig").NS(S).fits(bs.cap, bs.hc_part_bytes, rows, e.keep_rows)) return bs;
        cap = @max(rows, bs.cap); // a trainer's kept rows grow hc_part, never the rows
        try e.complete();
        e.prefill_memory.noteScratchReplacementAttempt(origin);
        replaced = true;
        e.round_graph.clear();
        e.graphs.clear(e.gpa);
        bs.free(e.gpa);
        e.batch_s = null;
    }
    // head_local: the draft head's lanes on one GPU, a pass's rows split
    const parts = @import("cuda_batch_state.zig").NS(S);
    const z: parts.Sizes = .{ .head_rows = if (e.collective != null) @max(cap, parts.head_rows_one) else parts.head_rows_one, .lane_reduce = !e.batch_k.native_lane.clusters, .slots = e.widths.slots(), .shared = e.widths.shared, .tail = @import("cuda_blockfp8_load.zig").tailRows(e.layers[0..e.n_layers]), .keep_rows = e.keep_rows, .exl3 = e.batch_k.exl3 != null, .exl3_prompt = parts.allExl3Prompt(e.batch_k.exl3 != null, e.layers[0..e.n_layers]), .tp = if (e.collective) |c| c.world else 1 };
    e.prefill_memory.noteScratchAllocationAttempt(origin);
    e.batch_s = parts.Scratch.alloc(e.gpa, e.driver, e.stream.*, cap, z) catch |err| {
        e.prefill_memory.noteScratchAllocationFailure(origin, replaced);
        return err;
    };
    e.prefill_memory.recordScratch(origin, cap, &e.batch_s.?, replaced);
    return &e.batch_s.?;
}

/// `n` allocated buffers; unread capacity retains its allocation contents.
pub fn buffers(gpa: std.mem.Allocator, driver: *cuda.Driver, n: usize, len: usize, carved: []const cuda.DeviceBuffer) ![]cuda.DeviceBuffer {
    const Allocated = struct {
        driver: *cuda.Driver,
        len: usize,
        carved: []const cuda.DeviceBuffer,
        next: *usize,
        pub fn make(a: @This()) !cuda.DeviceBuffer {
            if (a.next.* < a.carved.len) {
                a.next.* += 1;
                return a.carved[a.next.* - 1];
            }
            return cuda.DeviceBuffer.alloc(a.driver, a.len);
        }
    };
    var next: usize = 0;
    return makeBuffers(cuda.DeviceBuffer, gpa, n, Allocated{ .driver = driver, .len = len, .carved = carved, .next = &next }, false);
}

/// `n` zeroed buffers, the fill on the compute stream; the first are the carveout's planes, zeroed already.
pub fn zeros(gpa: std.mem.Allocator, driver: *cuda.Driver, stream: cuda.Stream, n: usize, len: usize, carved: []const cuda.DeviceBuffer) ![]cuda.DeviceBuffer {
    const Zeroed = struct {
        driver: *cuda.Driver,
        stream: cuda.Stream,
        len: usize,
        carved: []const cuda.DeviceBuffer,
        next: *usize,
        pub fn drain(z: @This()) void {
            cuda.completion.drain(z.driver, z.stream, "Flash Next sequence fills did not drain before rollback");
        }
        pub fn make(z: @This()) !cuda.DeviceBuffer {
            if (z.next.* < z.carved.len) {
                z.next.* += 1;
                return z.carved[z.next.* - 1];
            }
            return cuda.DeviceBuffer.alloc(z.driver, z.len);
        }
        pub fn fill(z: @This(), b: *cuda.DeviceBuffer) !void {
            if (b.borrowed) return;
            try b.fill8(0, z.stream.handle);
        }
    };
    var next: usize = 0;
    return made(cuda.DeviceBuffer, gpa, n, Zeroed{ .driver = driver, .stream = stream, .len = len, .carved = carved, .next = &next });
}

/// `n` buffers from `src.make`, each through `src.fill`; on a failure every buffer made so far is freed, the last too.
fn made(comptime B: type, gpa: std.mem.Allocator, n: usize, src: anytype) ![]B {
    return makeBuffers(B, gpa, n, src, true);
}
const makeBuffers = @import("cuda_buffers.zig").makeBuffers;

test "a failed fill frees the buffer it was filling and every one before it" {
    const Fake = struct {
        live: *usize,
        pub fn free(b: *@This()) void {
            b.live.* -= 1;
        }
    };
    const Src = struct {
        live: *usize,
        fills: *usize,
        fail_at: usize,
        pub fn make(s: @This()) !Fake {
            s.live.* += 1;
            return .{ .live = s.live };
        }
        pub fn fill(s: @This(), _: *Fake) !void {
            s.fills.* += 1;
            if (s.fills.* == s.fail_at) return error.FillFailed;
        }
    };
    for ([_]usize{ 1, 2, 4 }) |fail_at| {
        var live: usize = 0;
        var fills: usize = 0;
        try std.testing.expectError(error.FillFailed, made(Fake, std.testing.allocator, 4, Src{ .live = &live, .fills = &fills, .fail_at = fail_at }));
        try std.testing.expectEqual(@as(usize, 0), live);
    }
    var live: usize = 0;
    var fills: usize = 0;
    const all = try made(Fake, std.testing.allocator, 3, Src{ .live = &live, .fills = &fills, .fail_at = 0 });
    defer std.testing.allocator.free(all);
    try std.testing.expectEqual(@as(usize, 3), live);
}
