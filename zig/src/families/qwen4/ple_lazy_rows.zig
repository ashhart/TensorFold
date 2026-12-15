//! A lazy checkpoint's PLE rows (--ple-on-ssd) for a prompt chunk, read by several threads at once.
const std = @import("std");
const st = @import("core").safetensors;
const quant = @import("core").quant;
const dw = @import("device_weights.zig");

/// Fewer reads than this stay on one thread: a drafted verify round reads at most 16 rows x 16 heads, so decode.
pub const least_reads: usize = 512;
pub const most_threads: usize = 16;
const reads_a_thread: usize = 16;
pub const testing = if (@import("builtin").is_test) struct {
    pub var workers: usize = 0;
    pub var spawned: usize = 0;
    pub var joined: usize = 0;
} else struct {};

/// A packed table as its outlines give it: shard_0, every shard, the values a row, and fp8's scale (null: BF16).
pub const Table = struct {
    first: st.Tensor,
    parts: []const st.Tensor,
    width: usize,
    fp8_scale: ?f32,
};

/// Row `id` into `dst`, exactly as a single lazy lookup stages it; `src.read(shard, from, dest)` reads bytes.
pub fn one(src: anytype, t: Table, id: usize, dst: []u16, scratch: []u8) !void {
    const shard = try dw.packedShard(t.first, id, t.width, t.parts.len);
    const part = t.parts[shard];
    const at = try dw.shardSpan(t.first, part, id, t.width);
    if (at.width > scratch.len) return error.Qwen4MoeTableShardShape;
    const row = scratch[0..at.width];
    src.read(shard, at.start, row) catch |err| return if (err == error.ShortRead) error.Qwen4MoeTableShardShape else err;
    const scale = t.fp8_scale orelse {
        if (part.dtype != .bf16) return error.Qwen4MoeTableShardShape;
        for (dst, 0..) |*v, i| v.* = std.mem.readInt(u16, row[i * 2 ..][0..2], .little);
        return;
    };
    if (part.dtype != .f8_e4m3) return error.Qwen4MoeTableShardShape;
    for (dst, row) |*v, code| v.* = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(code))) * scale);
}

/// Rows `ids` into `out` (row i at i * width).
pub fn read(a: std.mem.Allocator, src: anytype, t: Table, ids: []const usize, out: []u16) !void {
    if (out.len != ids.len * t.width) return error.Qwen4LookupShape;
    const row_bytes = t.width * 2;
    const n = threads(ids.len);
    const scratch = try a.alloc(u8, n * row_bytes);
    defer a.free(scratch);
    const Worker = struct {
        src: @TypeOf(src),
        t: Table,
        ids: []const usize,
        out: []u16,
        scratch: []u8,
        from: usize,
        to: usize,
        stopped: ?usize = null,
        fn run(w: *@This()) void {
            for (w.from..w.to) |i| one(w.src, w.t, w.ids[i], w.out[i * w.t.width ..][0..w.t.width], w.scratch) catch {
                w.stopped = i;
                return;
            };
        }
    };
    var workers: [most_threads]Worker = undefined;
    var handles: [most_threads]?std.Thread = @splat(null);
    const chunk = (ids.len + n - 1) / n;
    for (0..n) |k| workers[k] = .{ .src = src, .t = t, .ids = ids, .out = out, .scratch = scratch[k * row_bytes ..][0..row_bytes], .from = @min(ids.len, k * chunk), .to = @min(ids.len, (k + 1) * chunk) };
    for (1..n) |k| handles[k] = std.Thread.spawn(.{}, Worker.run, .{&workers[k]}) catch null;
    for (0..n) |k| if (handles[k] == null) workers[k].run(); // the first chunk, and any a thread did not take
    if (comptime @import("builtin").is_test) {
        testing.workers = n;
        testing.spawned = 0;
        testing.joined = 0;
        for (handles[1..n]) |h| if (h != null) {
            testing.spawned += 1;
        };
    }
    for (handles[1..n]) |h| if (h) |thread| {
        thread.join();
        if (comptime @import("builtin").is_test) testing.joined += 1;
    };
    for (workers[0..n]) |w| if (w.stopped) |at| for (at..w.to) |i|
        try one(src, t, ids[i], out[i * t.width ..][0..t.width], scratch[0..row_bytes]);
}

fn threads(reads: usize) usize {
    if (reads < least_reads) return 1;
    return @min(most_threads, reads / reads_a_thread);
}
