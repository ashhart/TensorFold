//! Read distinct PLE rows in table order, then copy duplicates after the parked readers have joined.
//! When GPU/RAM-resident 4-bit Lloyd-Max PLE (`g.ple4 != null`) is active, bypasses O(N log N) host sorting
//! and fans out lock-free parallel 64 B/row nibble decodes (or launches `thor_ple4.fatbin` directly on GPU).
const std = @import("std");
const cuda = @import("cuda");
const pool = @import("cuda_ple_pool.zig");

pub fn run(g: anytype, ids: []const i64, out: []u16) !void {
    const G = switch (@typeInfo(@TypeOf(g))) {
        .pointer => |p| p.child,
        else => @TypeOf(g),
    };
    // Fast lock-free path for RAM-resident 4-bit PLE (Lloyd-Max or EXL3 K=4 mul1): zero sorting, zero O_DIRECT, direct parallel gather.
    const is_ram_ple4 = (if (comptime @hasField(G, "ple4")) g.ple4 != null else false) or
        (if (comptime @hasField(G, "ple4_exl3")) g.ple4_exl3 != null else false);
    if (is_ram_ple4) {
        const parts = if (g.pool == null) 1 else @max(1, @min(pool.max_parts, ids.len / 16));
        if (parts <= 1 or g.pool == null) {
            try g.fill(ids, out, 0, ids.len);
        } else {
            const SplitPle4 = struct {
                reader: @TypeOf(g),
                ids: []const i64,
                out: []u16,
                per: usize,
                fn part(ctx: *const anyopaque, part_index: usize) anyerror!void {
                    const self: *const @This() = @ptrCast(@alignCast(ctx));
                    const lo = @min(self.ids.len, part_index * self.per);
                    const hi = @min(self.ids.len, lo + self.per);
                    if (lo < hi) try self.reader.fill(self.ids, self.out, lo, hi);
                }
            };
            const sp: SplitPle4 = .{ .reader = g, .ids = ids, .out = out, .per = (ids.len + parts - 1) / parts };
            try g.pool.?.run(parts, .{ .ctx = &sp, .run = SplitPle4.part });
        }
        return;
    }
    var order_stk: [2048]usize = undefined;
    var heads_stk: [2048]usize = undefined;
    const order = if (ids.len <= order_stk.len) order_stk[0..ids.len] else try g.gpa.alloc(usize, ids.len);
    defer if (ids.len > order_stk.len) g.gpa.free(order);
    const heads = if (ids.len <= heads_stk.len) heads_stk[0..ids.len] else try g.gpa.alloc(usize, ids.len);
    defer if (ids.len > heads_stk.len) g.gpa.free(heads);
    for (order, 0..) |*v, i| v.* = i;
    const Sort = struct {
        fn less(keys: []const i64, a: usize, b: usize) bool {
            return keys[a] < keys[b] or (keys[a] == keys[b] and a < b);
        }
    };
    std.sort.pdq(usize, order, ids, Sort.less);
    var count: usize = 0;
    for (order, 0..) |index, i| {
        if (i == 0 or ids[index] != ids[order[i - 1]]) {
            heads[count] = index;
            count += 1;
        }
    }
    const direct_used = if (@hasField(G, "direct")) blk: {
        if (g.direct) |direct| {
            try direct.gather(g, ids, heads[0..count], out);
            break :blk true;
        }
        break :blk false;
    } else false;
    if (!direct_used) {
        const Split = struct {
            reader: @TypeOf(g),
            ids: []const i64,
            out: []u16,
            heads: []const usize,
            per: usize,
            fn part(ctx: *const anyopaque, part_index: usize) anyerror!void {
                const self: *const @This() = @ptrCast(@alignCast(ctx));
                const lo = @min(self.heads.len, part_index * self.per);
                const hi = @min(self.heads.len, lo + self.per);
                for (self.heads[lo..hi]) |index| try self.reader.fill(self.ids, self.out, index, index + 1);
            }
        };
        const parts = if (g.pool == null) 1 else @max(1, @min(pool.max_parts, count / 4));
        const split: Split = .{ .reader = g, .ids = ids, .out = out, .heads = heads[0..count], .per = (count + parts - 1) / parts };
        if (g.pool) |p| try p.run(parts, .{ .ctx = &split, .run = Split.part }) else try Split.part(&split, 0);
    }
    const width = g.hash.dh;
    var first: usize = 0;
    for (order, 0..) |index, i| {
        if (i == 0 or ids[index] != ids[order[i - 1]]) {
            first = index;
        } else @memcpy(out[index * width ..][0..width], out[first * width ..][0..width]);
    }
}

/// On-stream CUDA-graphable 4-bit PLE gather from device token IDs; returns true if handled on GPU.
pub fn runGpuTokens(
    g: anytype,
    stream: cuda.Stream,
    d_tok_ids: u64,
    d_prev_toks: u64,
    prev2: i32,
    prev1: i32,
    d_ple_emb: u64,
    d_ple_xs: u64,
    m: usize,
) !bool {
    const G = switch (@typeInfo(@TypeOf(g))) {
        .pointer => |p| p.child,
        else => @TypeOf(g),
    };
    if (comptime !@hasField(G, "ple4")) return false;
    if (!g.hasGpuPle4()) return false;
    try g.gatherGpuTokens(stream, d_tok_ids, d_prev_toks, prev2, prev1, d_ple_emb, d_ple_xs, m);
    return true;
}

/// On-stream CUDA-graphable 4-bit PLE gather from precomputed device row IDs `[m * 16]`; returns true if handled on GPU.
pub fn runGpuRows(g: anytype, stream: cuda.Stream, d_row_ids: u64, d_ple_emb: u64, d_ple_xs: u64, m: usize) !bool {
    const G = switch (@typeInfo(@TypeOf(g))) {
        .pointer => |p| p.child,
        else => @TypeOf(g),
    };
    if (comptime !@hasField(G, "ple4")) return false;
    if (!g.hasGpuPle4()) return false;
    try g.gatherGpuRows(stream, d_row_ids, d_ple_emb, d_ple_xs, m);
    return true;
}

test "PLE distinct gather: each unique table row is read once and duplicates wait for every reader" {
    const Reader = struct {
        gpa: std.mem.Allocator = std.testing.allocator,
        pool: ?*pool.Pool,
        hash: struct { dh: usize = 2 } = .{},
        hits: [32]std.atomic.Value(u32) = @splat(.init(0)),
        pub fn fill(self: *@This(), ids: []const i64, out: []u16, lo: usize, hi: usize) !void {
            for (lo..hi) |i| {
                const id: usize = @intCast(ids[i]);
                if (self.hits[id].fetchAdd(1, .monotonic) != 0) return error.DuplicateRead;
                out[2 * i] = @intCast(id * 17);
                out[2 * i + 1] = @intCast(id * 19);
            }
        }
    };
    var reader: Reader = .{ .pool = try pool.Pool.create(std.testing.allocator, std.testing.io) };
    defer reader.pool.?.destroy();
    var ids: [257]i64 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast((i * 13) % 32);
    var out: [2 * ids.len + 2]u16 = @splat(0xbeef);
    try run(&reader, &ids, out[1 .. out.len - 1]);
    for (ids, 0..) |id, i| {
        try std.testing.expectEqual(@as(u16, @intCast(id * 17)), out[1 + 2 * i]);
        try std.testing.expectEqual(@as(u16, @intCast(id * 19)), out[2 + 2 * i]);
    }
    for (&reader.hits) |*n| try std.testing.expectEqual(@as(u32, 1), n.load(.monotonic));
    try std.testing.expectEqual(@as(u16, 0xbeef), out[0]);
    try std.testing.expectEqual(@as(u16, 0xbeef), out[out.len - 1]);
}
