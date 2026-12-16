//! Constant pages under capacity pressure: queued dispatches keep their bytes, and exhaustion refuses.
const std = @import("std");
const cache_mod = @import("metal_encode_cache.zig");

const EncoderCache = cache_mod.EncoderCache;

/// A host stand-in for a shared Metal buffer: bytes and the GPU address of byte 0.
pub const FakeBuf = struct {
    mem: []align(64) u8,
    ptr: [*]u8,
    len: usize,
    gpu_addr: u64,

    pub fn deinit(b: FakeBuf) void {
        std.testing.allocator.free(b.mem);
    }
};

pub const FakeOwner = struct {
    next_addr: u64 = 0x9000_0000,
    made: usize = 0,
    commits: usize = 0,
    fail: bool = false,

    pub fn allocBuffer(o: *FakeOwner, len: usize) error{OutOfMemory}!FakeBuf {
        if (o.fail) return error.OutOfMemory;
        const mem = try std.testing.allocator.alignedAlloc(u8, .@"64", len);
        @memset(mem, 0);
        defer o.next_addr += 0x10_0000;
        o.made += 1;
        return .{ .mem = mem, .ptr = mem.ptr, .len = len, .gpu_addr = o.next_addr };
    }

    pub fn commitResidency(o: *FakeOwner) void {
        o.commits += 1;
    }
};

pub const Pages = cache_mod.ConstPages(FakeBuf);

pub fn pagesOf(owner: *FakeOwner, page_len: usize) !Pages {
    var p: Pages = .{};
    p.pages[0] = try owner.allocBuffer(page_len);
    return p;
}

/// What a dispatch bound to `addr` reads when the GPU finally runs it.
pub fn readAt(pages: *const Pages, addr: u64, n: usize) []const u8 {
    for (pages.pages) |opt| if (opt) |p| {
        if (addr >= p.gpu_addr and addr + n <= p.gpu_addr + p.len) return p.ptr[@intCast(addr - p.gpu_addr)..][0..n];
    };
    @panic("address outside every constants page");
}

test "constant pages keep every queued dispatch's bytes through page pressure and several command buffers" {
    var owner: FakeOwner = .{};
    var pages = try pagesOf(&owner, 4096);
    defer pages.deinit();
    const Reader = struct { addr: u64, want: [48]u8 };
    var readers: std.ArrayList(Reader) = .empty;
    defer readers.deinit(std.testing.allocator);

    // three command buffers, one encoder each, with no idle point between them: nothing may be rewritten
    for (0..3) |cb| {
        var enc = EncoderCache{};
        for (0..120) |i| {
            var payload: [48]u8 = undefined;
            const seed = if (i % 5 == 4) i - 1 else i;
            for (&payload, 0..) |*b, k| b.* = @truncate(cb *% 131 +% seed *% 7 +% k);
            const st = try enc.stageConstant(&pages, &owner, &payload);
            try readers.append(std.testing.allocator, .{ .addr = st.addr, .want = payload });
        }
    }
    try std.testing.expect(owner.made > 1);
    try std.testing.expect(owner.made < cache_mod.max_const_pages);

    // the GPU reads only now, after every later payload was staged
    for (readers.items) |r| try std.testing.expectEqualSlices(u8, &r.want, readAt(&pages, r.addr, 48));
}

test "constant pages refuse, never rewrite, when every page holds live bytes or no page can be made" {
    var owner: FakeOwner = .{};
    var pages = try pagesOf(&owner, 128);
    defer pages.deinit();
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(std.testing.allocator);
    for (0..cache_mod.max_const_pages * 2) |_| {
        const slot = pages.reserve(48, &owner) orelse return error.TestUnexpectedResult;
        try std.testing.expect(!(try seen.getOrPut(std.testing.allocator, slot.addr)).found_existing);
    }
    try std.testing.expect(pages.reserve(48, &owner) == null);
    try std.testing.expect(pages.reserve(1, &owner) == null);
    try std.testing.expect(pages.reserve(129, &owner) == null);

    var dry: FakeOwner = .{};
    var one = try pagesOf(&dry, 128);
    defer one.deinit();
    dry.fail = true;
    try std.testing.expect(one.reserve(64, &dry) != null);
    try std.testing.expect(one.reserve(64, &dry) != null);
    try std.testing.expect(one.reserve(64, &dry) == null);
    try std.testing.expectEqual(@as(usize, 0), dry.commits);
}

test "EncoderCache invalidates constant entries across ConstPages recycle so recycled bytes cannot be clobbered" {
    var owner: FakeOwner = .{};
    var pages = try pagesOf(&owner, 256);
    defer pages.deinit();
    var enc = EncoderCache{};

    const a_bytes = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88 };
    const b_bytes = [_]u8{ 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x12, 0x34 };
    const c_bytes = [_]u8{ 0x99, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22 };

    const first_a = try enc.stageConstant(&pages, &owner, &a_bytes);
    const first_b = try enc.stageConstant(&pages, &owner, &b_bytes);
    try std.testing.expect(!first_a.hit and !first_b.hit);
    try std.testing.expectEqual(@as(usize, 128), pages.bump);

    pages.recycle();

    // After recycle, page 0 still holds a_bytes in RAM; a stale hit would leave bump == 0 so c_bytes overwrites it.
    const next_a = try enc.stageConstant(&pages, &owner, &a_bytes);
    try std.testing.expect(!next_a.hit);
    try std.testing.expectEqual(@as(usize, 64), pages.bump);

    const next_c = try enc.stageConstant(&pages, &owner, &c_bytes);
    try std.testing.expect(!next_c.hit);
    try std.testing.expect(next_c.addr != next_a.addr);
    try std.testing.expectEqualSlices(u8, &a_bytes, readAt(&pages, next_a.addr, a_bytes.len));
    try std.testing.expectEqualSlices(u8, &c_bytes, readAt(&pages, next_c.addr, c_bytes.len));

    // Same-generation deduplication still hits after re-staging in the new generation.
    const next_a_dup = try enc.stageConstant(&pages, &owner, &a_bytes);
    try std.testing.expect(next_a_dup.hit);
    try std.testing.expectEqual(next_a.addr, next_a_dup.addr);
    try std.testing.expectEqual(@as(usize, 128), pages.bump);

    // Explicit invalidation forces a fresh reservation even within the same generation.
    enc.invalidateConstants();
    const fresh_a = try enc.stageConstant(&pages, &owner, &a_bytes);
    try std.testing.expect(!fresh_a.hit);
    try std.testing.expectEqual(@as(usize, 192), pages.bump);
}

test "ConstPages deinit resets page/bump and bumps generation so reused pages never hit freed buffers" {
    var owner: FakeOwner = .{};
    var pages = try pagesOf(&owner, 256);
    defer pages.deinit();
    var enc = EncoderCache{};

    const payload = [_]u8{ 0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4 };
    const first = try enc.stageConstant(&pages, &owner, &payload);
    try std.testing.expect(!first.hit);
    try std.testing.expectEqual(@as(usize, 64), pages.bump);

    const gen_before = pages.generation;
    pages.deinit();
    try std.testing.expectEqual(@as(usize, 0), pages.page);
    try std.testing.expectEqual(@as(usize, 0), pages.bump);
    try std.testing.expect(pages.generation != gen_before);

    // Re-attaching a fresh page 0 in place must miss and stage into the new buffer, never returning freed addr.
    pages.pages[0] = try owner.allocBuffer(256);
    const second = try enc.stageConstant(&pages, &owner, &payload);
    try std.testing.expect(!second.hit);
    try std.testing.expect(second.addr != first.addr);
    try std.testing.expectEqual(@as(usize, 64), pages.bump);
    try std.testing.expectEqualSlices(u8, &payload, readAt(&pages, second.addr, payload.len));
}

test "ConstPages reserve guards bump<=len on non-64B pages, rejects near-maxInt len, and bounds page index" {
    var owner: FakeOwner = .{};
    var pages = try pagesOf(&owner, 100);
    defer pages.deinit();

    // Non-64B-multiple page: 80 bytes fit in 100B, and bump must clamp to page len instead of exceeding it.
    const s0 = pages.reserve(80, &owner) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(pages.pages[0].?.gpu_addr, s0.addr);
    try std.testing.expect(pages.bump <= pages.pages[0].?.len);

    // Near-maxInt len must return null without integer overflow.
    try std.testing.expect(pages.reserve(std.math.maxInt(usize) - 10, &owner) == null);

    // Out-of-range page index returns null cleanly.
    pages.page = cache_mod.max_const_pages;
    try std.testing.expect(pages.reserve(16, &owner) == null);
    pages.page = 0;
}
