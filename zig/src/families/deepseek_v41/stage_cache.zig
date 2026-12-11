//! Raw layer-20 cache rows for the EXL3 Metal stage, gathered in logical position order.
const std = @import("std");
const sessions = @import("kv").sessions;
const Kv = @import("cuda_kv.zig").Kv;
const geometry = @import("handoff/geometry.zig");

pub const PoolRow = [geometry.cuda_record_bytes]u8;
pub const KeyRow = [geometry.cuda_index_fp8_bytes]u8;

pub fn capture(a: std.mem.Allocator, k: *Kv, first: u64, pool: []PoolRow, keys: []KeyRow) !void {
    if (pool.len == 0 or pool.len != keys.len) return error.BadStageCacheShape;
    if (k.layout.opts.split or k.layout.opts.kv != .fp8 or k.layout.opts.index != .fp8)
        return error.UnsupportedStageCache;
    const comp = k.layout.compOf(20) orelse return error.UnsupportedStageCache;
    const index = k.layout.indexOf(20) orelse return error.UnsupportedStageCache;
    const store = k.dev.store();
    try store.waitFence(try store.fence());
    try readRows(a, store, k.slot, comp, first, pool.len, std.mem.sliceAsBytes(pool));
    try readRows(a, store, k.slot, index, first, keys.len, std.mem.sliceAsBytes(keys));
}

fn readRows(a: std.mem.Allocator, store: sessions.PageStore, slot: *const sessions.Slot, family: u32, first: u64, rows: usize, out: []u8) !void {
    const layout = slot.pool.layout.families[family];
    const end = try std.math.add(u64, first, rows);
    if (layout.ratio != 1 or rows == 0 or out.len != rows * layout.row_bytes) return error.BadStageCacheShape;
    if (end > slot.capacity or end > slot.tokens()) return error.BadStageCacheRange;
    const page = slot.pool.page;
    const mapped = slot.mapped()[@intCast(first / page)..@intCast((end - 1) / page + 1)];
    const page_bytes: usize = @intCast(layout.pageBytes(page));
    const scratch = try a.alloc(u8, try std.math.mul(usize, mapped.len, page_bytes));
    defer a.free(scratch);
    try store.read(family, mapped, scratch);
    const offset: usize = @intCast((first % page) * layout.row_bytes);
    @memcpy(out, scratch[offset..][0..out.len]);
}

test "EXL3 stage cache reads a span across noncontiguous CUDA pages" {
    const a = std.testing.allocator;
    const families = [_]sessions.Family{.{ .name = "comp", .ratio = 1, .row_bytes = 2 }};
    var pool = try sessions.Pool.init(a, .{ .families = &families, .page = 16 }, 80, 1, 0);
    defer pool.deinit();
    const slot = try pool.newSlot(48);
    try slot.ensure(32);
    std.mem.swap(u32, &slot.pages[0], &slot.pages[1]);
    var memory = try sessions.HostPool.init(a, &pool);
    defer memory.deinit();
    const store = memory.store();
    var data: [64]u8 = undefined;
    for (&data, 0..) |*byte, i| byte.* = @intCast(i);
    try store.write(0, slot.mapped(), &data);
    var out: [8]u8 = undefined;
    try readRows(a, store, slot, 0, 15, 4, &out);
    try std.testing.expectEqualSlices(u8, data[30..38], &out);
    try std.testing.expectError(error.BadStageCacheRange, readRows(a, store, slot, 0, 31, 4, &out));
}
