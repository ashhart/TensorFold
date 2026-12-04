// ! The mailbox region for 2 to 8 ranks on one host: control words, then one inbox a rank (mailbox.zig maps it). ! !...
const std = @import("std");

/// The most ranks one region serves (the kernel's tables are this long).
pub const max_world = 8;
/// The largest grid (mailbox.blocksFor); one flag line a block.
pub const max_blocks = 16;
/// One flag a cache line, so pollers of different flags never share one.
pub const line_bytes = 128;
/// Shared control words at the start: [0] abort, a failure record a rank at word 16 + 8 r.
pub const ctrl_bytes = 4096;
/// Slots are whole pages: 16-byte vector copies and page-sized host registration.
pub const slot_align = 4096;
/// The page of copy-engine flag lines a source has in a destination's inbox (data line, ack line).
pub const ce_flag_bytes = 4096;
/// One source's flags in an inbox: both parities, one line a block.
pub const source_flag_bytes = 2 * max_blocks * line_bytes;

comptime {
    // the control page holds every rank's failure record (8 words each, from word 16)
    std.debug.assert(4 * (16 + 8 * max_world) <= ctrl_bytes);
}

/// Grid for `n` bytes a rank: one block per 16 KiB, a power of two, at most `max_blocks` (every rank picks the same).
pub fn blocksFor(n: usize) u32 {
    const want = std.math.divCeil(usize, @max(n, 1), 16 * 1024) catch 1;
    return @intCast(@min(std.math.ceilPowerOfTwoAssert(usize, want), max_blocks));
}

test "grids grow with the shard and stay powers of two" {
    try std.testing.expectEqual(@as(u32, 1), blocksFor(4096));
    try std.testing.expectEqual(@as(u32, 1), blocksFor(16 * 1024));
    try std.testing.expectEqual(@as(u32, 2), blocksFor(16 * 1024 + 1));
    try std.testing.expectEqual(@as(u32, 4), blocksFor(64 * 1024));
    try std.testing.expectEqual(@as(u32, 16), blocksFor(4 << 20));
}

pub const Layout = struct {
    world: u32,
    /// Bytes of one data slot: the largest shard a rank sends, rounded up to whole pages.
    slot_bytes: usize,
    /// Bytes of one LL slot (two ranks' small calls, tp_mailbox_ll: twice the shard), after the data slots; 0: none.
    ll_bytes: usize = 0,
    /// Bytes of one copy-engine slot (two ranks' large calls, tp_ce_*: one slot a peer, no parity), after the LL slo...
    ce_bytes: usize = 0,

    /// The layout for `world` ranks sending at most `max_bytes` each; Unsupported outside 2..max_world.
    pub fn init(world: u32, max_bytes: usize) error{Unsupported}!Layout {
        return initFull(world, max_bytes, 0, false);
    }

    /// `init` with LL slots for shards of at most `ll_max` bytes (two ranks only: more ranks get none).
    pub fn initLL(world: u32, max_bytes: usize, ll_max: usize) error{Unsupported}!Layout {
        return initFull(world, max_bytes, ll_max, false);
    }

    /// `initLL` and, for two ranks with `ce`, a copy-engine slot of a data slot's size.
    pub fn initFull(world: u32, max_bytes: usize, ll_max: usize, ce: bool) error{Unsupported}!Layout {
        if (world < 2 or world > max_world) return error.Unsupported;
        const ll: usize = if (world == 2 and ll_max > 0) std.mem.alignForward(usize, 2 * ll_max, slot_align) else 0;
        const slot_size = std.mem.alignForward(usize, @max(max_bytes, 1), slot_align);
        return .{ .world = world, .slot_bytes = slot_size, .ll_bytes = ll, .ce_bytes = if (world == 2 and ce) slot_size else 0 };
    }

    /// Bytes of one rank's inbox: a flag block, two data slots and two LL slots for each of the other ranks, then th...
    pub fn inboxBytes(l: Layout) usize {
        return (l.world - 1) * (source_flag_bytes + 2 * l.slot_bytes + 2 * l.ll_bytes) + l.ceArea();
    }

    /// Bytes of the whole region: ctrl + world * (world - 1) * (flags + 2 slots + 2 LL slots).
    pub fn len(l: Layout) usize {
        return ctrl_bytes + l.world * l.inboxBytes();
    }

    /// Where rank `dst`'s inbox starts.
    pub fn inbox(l: Layout, dst: u32) usize {
        std.debug.assert(dst < l.world);
        return ctrl_bytes + dst * l.inboxBytes();
    }

    /// `src`'s place among `dst`'s sources: the ranks other than `dst`, in rank order.
    pub fn source(src: u32, dst: u32) usize {
        std.debug.assert(src != dst);
        return if (src < dst) src else src - 1;
    }

    /// The flag line `src` stores `seq` into for `block` of a launch of `parity`, in `dst`'s inbox.
    pub fn flag(l: Layout, src: u32, dst: u32, parity: u1, block: u32) usize {
        std.debug.assert(src < l.world and block < max_blocks);
        return l.inbox(dst) + ((source(src, dst) * 2 + parity) * max_blocks + block) * line_bytes;
    }

    /// The data slot `src` writes its shard into for a launch of `parity`, in `dst`'s inbox.
    pub fn slot(l: Layout, src: u32, dst: u32, parity: u1) usize {
        std.debug.assert(src < l.world);
        return l.inbox(dst) + (l.world - 1) * source_flag_bytes + (source(src, dst) * 2 + parity) * l.slot_bytes;
    }

    /// The LL slot `src` writes into for a launch of `parity`, in `dst`'s inbox (ll_bytes > 0).
    pub fn llSlot(l: Layout, src: u32, dst: u32, parity: u1) usize {
        std.debug.assert(src < l.world and l.ll_bytes > 0);
        return l.inbox(dst) + (l.world - 1) * (source_flag_bytes + 2 * l.slot_bytes) + (source(src, dst) * 2 + parity) * l.ll_bytes;
    }

    /// The page of flag lines `src` writes into `dst`'s inbox for the copy-engine protocol: the data line at 0 and t...
    pub fn ceFlags(l: Layout, src: u32, dst: u32) usize {
        std.debug.assert(src < l.world and l.ce_bytes > 0);
        return l.inbox(dst) + (l.world - 1) * (source_flag_bytes + 2 * l.slot_bytes + 2 * l.ll_bytes) + source(src, dst) * ce_flag_bytes;
    }

    /// The copy-engine slot `src` writes its shard into, in `dst`'s inbox (ce_bytes > 0).
    pub fn ceSlot(l: Layout, src: u32, dst: u32) usize {
        std.debug.assert(src < l.world and l.ce_bytes > 0);
        return l.inbox(dst) + (l.world - 1) * (source_flag_bytes + 2 * l.slot_bytes + 2 * l.ll_bytes + ce_flag_bytes) + source(src, dst) * l.ce_bytes;
    }

    fn ceArea(l: Layout) usize {
        return if (l.ce_bytes > 0) (l.world - 1) * (ce_flag_bytes + l.ce_bytes) else 0;
    }
};

const testing = std.testing;
const Span = struct { at: usize, len: usize };

fn byStart(_: void, a: Span, b: Span) bool {
    return a.at < b.at;
}

test "mailbox layout: every (src, dst, parity, block) flag line and (src, dst, parity) slot once, tiling the region" {
    const sizes = [_]usize{ 1, 16, 4096, 4097, 64 * 1024, 256 * 1024, 1 << 20, 16 << 20 };
    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(testing.allocator);
    for (2..max_world + 1) |w| for (sizes) |max_bytes| {
        const world: u32 = @intCast(w);
        const l = try Layout.init(world, max_bytes);
        try testing.expect(l.slot_bytes >= max_bytes and l.slot_bytes % slot_align == 0);
        try testing.expectEqual(ctrl_bytes + world * (world - 1) * (source_flag_bytes + 2 * l.slot_bytes), l.len());
        spans.clearRetainingCapacity();
        try spans.append(testing.allocator, .{ .at = 0, .len = ctrl_bytes });
        for (0..world) |d| for (0..world) |s| {
            if (s == d) continue;
            const src: u32 = @intCast(s);
            const dst: u32 = @intCast(d);
            for ([_]u1{ 0, 1 }) |parity| {
                const at = l.slot(src, dst, parity);
                try testing.expectEqual(@as(usize, 0), at % slot_align);
                try spans.append(testing.allocator, .{ .at = at, .len = l.slot_bytes });
                for (0..max_blocks) |b| {
                    const f = l.flag(src, dst, parity, @intCast(b));
                    try testing.expectEqual(@as(usize, 0), f % line_bytes);
                    // the kernel steps from the parity-0, block-0 line by whole lines
                    try testing.expectEqual(l.flag(src, dst, 0, 0) + (@as(usize, parity) * max_blocks + b) * line_bytes, f);
                    try spans.append(testing.allocator, .{ .at = f, .len = line_bytes });
                }
            }
            try testing.expectEqual(l.slot(src, dst, 0) + l.slot_bytes, l.slot(src, dst, 1));
        };
        // sorted, each span starts where the last ended and the last ends at len: no overlap, no gap, nothing outside
        std.mem.sort(Span, spans.items, {}, byStart);
        var end: usize = 0;
        for (spans.items) |s| {
            try testing.expectEqual(end, s.at);
            end = s.at + s.len;
        }
        try testing.expectEqual(l.len(), end);
        try testing.expectEqual(@as(usize, 2 + 2 * max_blocks) * world * (world - 1) + 1, spans.items.len);
    };
}

test "mailbox layout: two ranks keep the two-rank kernel's region and offsets" {
    for ([_]usize{ 4096, 256 * 1024, 1 << 20 }) |max_bytes| {
        const l = try Layout.init(2, max_bytes);
        const slot = std.mem.alignForward(usize, max_bytes, 4096);
        // the two-rank region: ctrl + 2 * (flags + 2 slots), inbox r at ctrl + r * (flags + 2 slots)
        try testing.expectEqual(ctrl_bytes + 2 * (source_flag_bytes + 2 * slot), l.len());
        for ([_]u32{ 0, 1 }) |me| {
            const peer = 1 - me;
            try testing.expectEqual(ctrl_bytes + peer * (source_flag_bytes + 2 * slot), l.flag(me, peer, 0, 0));
            try testing.expectEqual(ctrl_bytes + peer * (source_flag_bytes + 2 * slot) + source_flag_bytes, l.slot(me, peer, 0));
            try testing.expectEqual(ctrl_bytes + me * (source_flag_bytes + 2 * slot), l.flag(peer, me, 0, 0));
            try testing.expectEqual(ctrl_bytes + me * (source_flag_bytes + 2 * slot) + source_flag_bytes, l.slot(peer, me, 0));
        }
    }
}

test "mailbox layout: two ranks' LL slots follow each inbox's data slots, tile it, and move no flag or data slot" {
    for ([_]usize{ 4096, 4 << 20 }) |max_bytes| for ([_]usize{ 8, 40 * 1024, 64 * 1024 + 8 }) |ll_max| {
        const plain = try Layout.init(2, max_bytes);
        const l = try Layout.initLL(2, max_bytes, ll_max);
        try testing.expect(l.ll_bytes >= 2 * ll_max and l.ll_bytes % slot_align == 0);
        try testing.expectEqual(plain.len() + 2 * 2 * l.ll_bytes, l.len());
        for ([_]u32{ 0, 1 }) |dst| {
            const src = 1 - dst;
            // inbox dst: [flags][data 0][data 1][ll 0][ll 1], nothing past it
            try testing.expectEqual(l.inbox(dst), l.flag(src, dst, 0, 0));
            try testing.expectEqual(l.inbox(dst) + source_flag_bytes, l.slot(src, dst, 0));
            try testing.expectEqual(l.slot(src, dst, 1) + l.slot_bytes, l.llSlot(src, dst, 0));
            try testing.expectEqual(l.llSlot(src, dst, 0) + l.ll_bytes, l.llSlot(src, dst, 1));
            try testing.expectEqual(l.inbox(dst) + l.inboxBytes(), l.llSlot(src, dst, 1) + l.ll_bytes);
            try testing.expectEqual(@as(usize, 0), l.llSlot(src, dst, 0) % slot_align);
        }
    };
    // above two ranks the LL ask is ignored: the N-rank kernel has no LL path
    const four = try Layout.initLL(4, 4096, 40 * 1024);
    try testing.expectEqual(@as(usize, 0), four.ll_bytes);
    try testing.expectEqual((try Layout.init(4, 4096)).len(), four.len());
}

test "mailbox layout: two ranks' copy-engine flags and slot close each inbox after the LL slots and move nothing before them" {
    for ([_]usize{ 4096, 4 << 20 }) |max_bytes| for ([_]usize{ 0, 24 * 1024 }) |ll_max| {
        const before = try Layout.initLL(2, max_bytes, ll_max);
        const l = try Layout.initFull(2, max_bytes, ll_max, true);
        try testing.expectEqual(before.slot_bytes, l.ce_bytes);
        try testing.expectEqual(before.len() + 2 * (ce_flag_bytes + l.ce_bytes), l.len());
        for ([_]u32{ 0, 1 }) |dst| {
            const src = 1 - dst;
            // inside its own inbox every earlier offset is where it was (later inboxes shift by the added area)
            try testing.expectEqual(before.slot(src, dst, 0) - before.inbox(dst), l.slot(src, dst, 0) - l.inbox(dst));
            try testing.expectEqual(before.flag(src, dst, 1, 3) - before.inbox(dst), l.flag(src, dst, 1, 3) - l.inbox(dst));
            if (ll_max > 0) try testing.expectEqual(before.llSlot(src, dst, 1) - before.inbox(dst), l.llSlot(src, dst, 1) - l.inbox(dst));
            // inbox dst: [..before..][ce flags page][ce slot], ending at the inbox's end, both page-aligned
            try testing.expectEqual(before.inboxBytes(), l.ceFlags(src, dst) - l.inbox(dst));
            try testing.expectEqual(l.ceFlags(src, dst) + ce_flag_bytes, l.ceSlot(src, dst));
            try testing.expectEqual(l.inbox(dst) + l.inboxBytes(), l.ceSlot(src, dst) + l.ce_bytes);
            try testing.expectEqual(@as(usize, 0), l.ceSlot(src, dst) % slot_align);
            try testing.expect(line_bytes * 2 <= ce_flag_bytes); // the data and ack lines fit the page
        }
    };
    // more than two ranks: no copy-engine area
    const four = try Layout.initFull(4, 4096, 0, true);
    try testing.expectEqual(@as(usize, 0), four.ce_bytes);
    try testing.expectEqual((try Layout.init(4, 4096)).len(), four.len());
}

test "mailbox layout: one rank and more than eight are refused" {
    try testing.expectError(error.Unsupported, Layout.init(0, 4096));
    try testing.expectError(error.Unsupported, Layout.init(1, 4096));
    try testing.expectError(error.Unsupported, Layout.init(max_world + 1, 4096));
    try testing.expectEqual(@as(usize, 0), Layout.source(0, 3));
    try testing.expectEqual(@as(usize, 2), Layout.source(2, 3));
    try testing.expectEqual(@as(usize, 3), Layout.source(4, 3));
}
