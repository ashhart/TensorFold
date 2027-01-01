//! Qwen3.5 CUDA warm turns: dense, MoE and loop share 15ms wait and retain cold-cut arithmetic guards.
const std = @import("std");
const lanes = @import("lanes");
const E = @import("cuda_engine.zig");
const native = @import("cuda_native.zig");
const moe = @import("cuda_native_moe.zig");
const loop = @import("cuda_native_loop.zig");
const prefill = @import("cuda_prefill.zig");
const reuse = @import("cuda_reuse.zig");

test "Qwen warm turns: dense, MoE and loop share 15ms wait and keep cold-cut warm_usable" {
    inline for (.{ native, moe, loop }) |F| {
        try std.testing.expectEqual(@as(u64, 15 * std.time.ns_per_ms), F.warm_quiet);
        try std.testing.expect(F.warm_usable);
    }
}

test "Qwen warm turns: unqualified off-grid and small-remainder restores are refused while cold cuts restore" {
    const t = std.testing;
    const Cache = struct {
        untaught: bool = false,
        delta: i32 = 0,
        len: usize = 0,
        written: usize = 0,
        pub fn reset(_: *@This(), _: anytype) !void {}
    };
    const Plan = struct { from: usize, marks: []u32 };
    const Prefix = struct {
        pub fn open(_: *@This(), _: []const u32, _: usize, _: u32, _: []const u32, _: ?u64) !?struct { cache: *Cache, plan: Plan } {
            return null;
        }
        pub fn keep(_: *@This(), _: *Cache, _: []const u32, _: ?u64, _: usize) error{QwenLaneTable}!void {}
    };
    const Pages = struct {
        pub fn log(_: *@This(), _: usize, _: usize) void {}
        pub fn isQuarantined(_: *@This()) bool {
            return false;
        }
    };
    const Engine = struct {
        scratch_rows: usize = E.grid_rows,
        layers: [2]void = .{ {}, {} },
        taps: [1]u32 = undefined,
        n_taps: usize = 0,
        learning: ?*const anyopaque = null,
        mlp: ?*const anyopaque = null,
        pockets: struct {
            pub fn any(_: *const @This()) bool {
                return false;
            }
        } = .{},
        int8: struct { on: bool = false } = .{},
        rows: [4]usize = undefined,
        n: usize = 0,
        pub fn forward(e: *@This(), parts: anytype, ids: []const u32, _: E.Keep) !void {
            e.rows[e.n] = ids.len;
            e.n += 1;
            parts[0].cache.len += ids.len;
            parts[0].cache.written += ids.len;
        }
    };
    const Fake = struct {
        gpa: std.mem.Allocator = t.allocator,
        capacity: usize = 1 << 16,
        e: *Engine,
        cache: Cache = .{},
        vision: ?*@import("cuda_vision.zig").Vision = null,
        prefix: ?*Prefix = null,
        pages: ?*Pages = null,
        mtp: ?*anyopaque = null,
        restore_at: usize = 0,
        caches: std.AutoHashMapUnmanaged(*lanes.Stream, *Cache) = .empty,
        seen: std.AutoHashMapUnmanaged(*lanes.Stream, []reuse.Seen) = .empty,
        fills: std.AutoHashMapUnmanaged(*lanes.Stream, prefill.Fill) = .empty,
        pub fn seenOf(f: *@This(), _: anytype) ![]reuse.Seen {
            return f.gpa.alloc(reuse.Seen, 0);
        }
        pub fn take(f: *@This(), _: usize, _: usize) !*Cache {
            return &f.cache;
        }
        pub fn give(_: *@This(), _: *Cache) void {}
        pub fn cacheOf(f: *@This(), s: *lanes.Stream) !*Cache {
            return f.caches.get(s) orelse error.UnknownQwenStream;
        }
        pub fn restoreKept(f: *@This(), cache: *Cache, _: *anyopaque, _: []const reuse.Seen) !void {
            cache.len = f.restore_at;
            cache.written = f.restore_at;
        }
        pub fn deinit(f: *@This()) void {
            var it = f.seen.valueIterator();
            while (it.next()) |v| f.gpa.free(v.*);
            f.seen.deinit(f.gpa);
            f.caches.deinit(f.gpa);
            f.fills.deinit(f.gpa);
        }
    };

    const len: usize = @as(usize, E.grid_rows) + 904;
    const prompt = try t.allocator.alloc(u32, len);
    defer t.allocator.free(prompt);
    @memset(prompt, 7);
    var saved: u8 = 0;

    // Remainders 8 and 1 (<= 16 small-row threshold) and off-grid 913 are refused without chunk starts.
    for ([_]u32{ E.grid_rows - 8, E.grid_rows - 1, 913 }) |bad_at| {
        var stream = try lanes.Stream.init(t.allocator, .{
            .id = "off-grid-refused",
            .prompt = prompt,
            .max_new = 1,
            .reuse = .{ .saved = @ptrCast(&saved), .at = bad_at },
        });
        defer stream.deinit(t.allocator);
        var engine: Engine = .{};
        var fake: Fake = .{ .e = &engine, .restore_at = bad_at };
        defer fake.deinit();
        while (!try prefill.step(&fake, &stream, 0)) {}
        try t.expect(stream.reuse_failed);
        try t.expectEqual(@as(u32, 0), stream.cached);
        try t.expectEqualSlices(usize, &.{ E.grid_rows, 904 }, engine.rows[0..engine.n]);
    }

    // Exact grid cuts and explicit request-start cold cuts restore cleanly with cold-pass chunk widths.
    const good_cases = [_]struct { at: u32, chunks: []const u32, want: []const usize }{
        .{ .at = E.grid_rows, .chunks = &.{}, .want = &.{904} },
        .{ .at = 913, .chunks = &.{913}, .want = &.{len - 913} },
    };
    for (good_cases) |c| {
        var stream = try lanes.Stream.init(t.allocator, .{
            .id = "cold-cut-ok",
            .prompt = prompt,
            .max_new = 1,
            .chunks = c.chunks,
            .reuse = .{ .saved = @ptrCast(&saved), .at = c.at },
        });
        defer stream.deinit(t.allocator);
        var engine: Engine = .{};
        var fake: Fake = .{ .e = &engine, .restore_at = c.at };
        defer fake.deinit();
        while (!try prefill.step(&fake, &stream, 0)) {}
        try t.expect(!stream.reuse_failed);
        try t.expectEqual(c.at, stream.cached);
        try t.expectEqualSlices(usize, c.want, engine.rows[0..engine.n]);
    }
}
