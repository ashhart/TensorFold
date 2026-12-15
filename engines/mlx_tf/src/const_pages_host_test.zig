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
