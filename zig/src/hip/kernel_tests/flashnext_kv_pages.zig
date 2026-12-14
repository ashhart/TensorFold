//! Live GPU verification of Flash Next's VMM-backed paged KV cache across grow, release and TLB-flushed reuse.
const std = @import("std");
const hip = @import("../kernel_tests.zig");
const rig = @import("rig.zig");

const gpa = rig.gpa;
const cache = hip.cache;
const kv_pages = hip.kv_pages;
const model = hip.model;

fn testDims() model.Dims {
    return .{
        .hidden = 256,
        .streams = 2,
        .low = 64,
        .vocab = 64,
        .layers = 2,
        .eps = 1e-6,
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 256,
        .rotary = 64,
        .theta = 10000.0,
        .key_heads = 2,
        .value_heads = 4,
        .key_dim = 128,
        .value_dim = 128,
        .conv = 4,
        .index_heads = 2,
        .index_dim = 128,
        .index_ratio = 4,
        .index_top = 64,
        .ple_dim = 256,
        .ple_taps = 4,
        .ngram = 2,
        .vocab_rows = 64,
        .gate = .silu,
    };
}

fn fillU32(r: *const hip.Runtime, addr: u64, val: u32, count: usize) !void {
    try hip.runtime.check(r.api.hipMemsetD32Async(@ptrFromInt(addr), @bitCast(val), count, null));
}

fn readU32(r: *const hip.Runtime, addr: u64) !u32 {
    var out: u32 = 0;
    try hip.runtime.check(r.api.hipMemcpyDtoH(std.mem.asBytes(&out).ptr, @ptrFromInt(addr), @sizeOf(u32)));
    return out;
}

test "flashnext kv_pages: live GPU grow, zero-on-map, release and TLB-flushed reuse across streams" {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    const v = hip.vmm.Vmm.open(&r, 0) orelse return error.SkipZigTest;
    const kinds = [_]bool{ false, true };
    const dims = testDims();
    const cap: usize = 8192;
    const layout = cache.Layout.of(dims, &kinds, cap, .bf16);
    const full = kv_pages.pagesFor(layout, cap, v.page);
    const fixed = kv_pages.pagesFor(layout, 0, v.page);
    const shared = try kv_pages.Shared.initDevice(gpa, &r, v, full + 2);
    defer shared.deinit();
    shared.most = full + 2 - fixed;
    var c = try cache.Caches.initWith(gpa, &r, dims, &kinds, cap, .bf16, 0, 0, shared);
    defer c.deinit(gpa);
    const slot = c.paged.?;
    try std.testing.expectEqual(@as(usize, 0), slot.covered);
    // Fixed linear state and n-gram tail are mapped and zeroed before any growing page is mapped.
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, c.linearAt(1).state));
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, c.tail()));
    // Stream 1 grows across 2 MiB K/V/raw/pooled page boundaries, writes sentinels, then releases.
    try slot.admit(cap, 64);
    const sp = c.sparse(0);
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, sp.k));
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, sp.v));
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, sp.raw));
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, sp.pooled));
    try fillU32(&r, sp.k, 0xCAFEBABE, 256);
    try c.prepareWrite(64, 5000);
    const late_k = sp.k + 5000 * layout.head_dim * layout.act;
    try fillU32(&r, late_k, 0xDEADBEEF, 256);
    try ctx.synchronize();
    try std.testing.expectEqual(@as(u32, 0xCAFEBABE), try readU32(&r, sp.k));
    try std.testing.expectEqual(@as(u32, 0xDEADBEEF), try readU32(&r, late_k));
    slot.release();
    try c.reset(0);
    // Stream 2 reuses the same reserved virtual range and must see zeroed fresh pages, never stream 1's bits.
    try slot.admit(cap, 5064);
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, sp.k));
    try std.testing.expectEqual(@as(u32, 0), try readU32(&r, late_k));
    try fillU32(&r, sp.k, 0x13579BDF, 256);
    try ctx.synchronize();
    try std.testing.expectEqual(@as(u32, 0x13579BDF), try readU32(&r, sp.k));
    slot.release();
    try std.testing.expectEqual(shared.pool.total() - fixed, shared.pool.available());
}
