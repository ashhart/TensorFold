//! Host unit tests for TP mailbox ABI structs, argument binding, LL/slot partitioning, and probes.
const std = @import("std");
const abi = @import("mailbox_abi.zig");
const mailbox = @import("mailbox.zig");
const DevicePtr = abi.DevicePtr;
const layout = abi.layout;
const Layout = abi.Layout;
const Places = abi.Places;
const MailArgs = abi.MailArgs;
const MailArgsN = abi.MailArgsN;
const MailMoeArgs = abi.MailMoeArgs;
const MailMoeWbArgs = abi.MailMoeWbArgs;
const Parts = abi.Parts;
const max_blocks = abi.max_blocks;
const max_world = abi.max_world;
const pairArgs = abi.pairArgs;
const tableArgs = abi.tableArgs;
const llArgs = abi.llArgs;
const Mailbox = mailbox.Mailbox;

test {
    _ = layout;
    _ = @import("mailbox_emulate_test.zig");
}

test "the kernels' argument structs keep mailbox.cu's and mailbox_n.cuh's layouts" {
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(MailArgs));
    try std.testing.expectEqual(@as(usize, 96), @offsetOf(MailArgs, "row_bytes"));
    try std.testing.expectEqual(@as(usize, 352), @sizeOf(MailArgsN));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(MailArgsN, "out_slots"));
    try std.testing.expectEqual(@as(usize, 288), @offsetOf(MailArgsN, "nbytes"));
    try std.testing.expectEqual(@as(usize, 328), @offsetOf(MailArgsN, "row_bytes"));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(MailMoeArgs));
    try std.testing.expectEqual(@as(usize, 88), @offsetOf(MailMoeArgs, "slot_bytes"));
    try std.testing.expectEqual(@as(usize, 104), @offsetOf(MailMoeArgs, "rank"));
    try std.testing.expectEqual(@as(usize, 124), @offsetOf(MailMoeArgs, "has_shared"));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(MailMoeWbArgs));
    try std.testing.expectEqual(@as(usize, 112), @offsetOf(MailMoeWbArgs, "slot_bytes"));
    try std.testing.expectEqual(@as(usize, 128), @offsetOf(MailMoeWbArgs, "rank"));
    try std.testing.expectEqual(@as(usize, 152), @offsetOf(MailMoeWbArgs, "has_shared"));
}

test "mailbox arguments: two ranks point where the two-rank kernel always did, N ranks at every peer's part" {
    const dev: DevicePtr = 0x7f00_0000_0000;
    const l2 = try Layout.init(2, 256 * 1024);
    const slot: usize = 256 * 1024;
    const flags: usize = 2 * max_blocks * 128;
    for ([_]u32{ 0, 1 }) |me| {
        const a = pairArgs(l2, Places.region(l2, dev), me);
        const peer = 1 - me;
        // mailbox.zig's two-rank formulas before the layout: inbox(r) = 4096 + r * (flags + 2 slot), data after flags
        try std.testing.expectEqual(dev + 4096 + peer * (flags + 2 * slot) + flags, a.peer_slots);
        try std.testing.expectEqual(dev + 4096 + peer * (flags + 2 * slot), a.peer_flags);
        try std.testing.expectEqual(dev + 4096 + me * (flags + 2 * slot) + flags, a.my_slots);
        try std.testing.expectEqual(dev + 4096 + me * (flags + 2 * slot), a.my_flags);
        try std.testing.expectEqual(dev, a.ctrl);
        try std.testing.expectEqual(@as(u64, slot), a.slot_bytes);
    }
    for (3..max_world + 1) |w| {
        const l = try Layout.init(@intCast(w), 64 * 1024);
        for (0..w) |i| {
            const me: u32 = @intCast(i);
            const a = tableArgs(l, Places.region(l, dev), me);
            try std.testing.expectEqual(@as(u32, @intCast(w)), a.world);
            for (0..max_world) |j| {
                const r: u32 = @intCast(j);
                if (r == me or r >= w) {
                    try std.testing.expectEqual(@as(DevicePtr, 0), a.out_slots[r] | a.out_flags[r] | a.in_slots[r] | a.in_flags[r]);
                    continue;
                }
                try std.testing.expectEqual(dev + l.slot(me, r, 0), a.out_slots[r]);
                try std.testing.expectEqual(dev + l.flag(me, r, 0, 0), a.out_flags[r]);
                try std.testing.expectEqual(dev + l.slot(r, me, 0), a.in_slots[r]);
                try std.testing.expectEqual(dev + l.flag(r, me, 0, 0), a.in_flags[r]);
                // what this rank writes for r is what r reads from this rank
                try std.testing.expectEqual(a.out_slots[r], tableArgs(l, Places.region(l, dev), r).in_slots[me]);
                try std.testing.expectEqual(a.out_flags[r], tableArgs(l, Places.region(l, dev), r).in_flags[me]);
            }
        }
    }
}

test "mailbox arguments, device inboxes: each rank writes into the peer's own allocation and polls its own, at the region's offsets within an inbox" {
    const ctrl: DevicePtr = 0x1000;
    // the two processes' views: each its own inbox at its allocation, the peer's at the address its IPC open gave
    const own = [2]DevicePtr{ 0x7a00_0000_0000, 0x7b00_0000_0000 };
    const seen_by = [2][2]DevicePtr{ .{ own[0], 0x7c00_0000_0000 }, .{ 0x7d00_0000_0000, own[1] } };
    for ([_]usize{ 4096, 4 << 20 }) |slot| {
        const l = try Layout.init(2, slot);
        for ([_]u32{ 0, 1 }) |me| {
            var p: Places = .{ .ctrl = ctrl };
            p.inbox = @splat(0);
            p.inbox[0] = seen_by[me][0];
            p.inbox[1] = seen_by[me][1];
            const a = pairArgs(l, p, me);
            const peer = 1 - me;
            // flags first, slots after them, inside an inbox of (flags + 2 slots)
            try std.testing.expectEqual(seen_by[me][peer], a.peer_flags);
            try std.testing.expectEqual(seen_by[me][peer] + layout.source_flag_bytes, a.peer_slots);
            try std.testing.expectEqual(own[me], a.my_flags);
            try std.testing.expectEqual(own[me] + layout.source_flag_bytes, a.my_slots);
            try std.testing.expectEqual(ctrl, a.ctrl);
            try std.testing.expect(a.peer_slots + 2 * slot <= seen_by[me][peer] + l.inboxBytes());
        }
    }
    // three ranks: rank r's part of rank q's inbox is the region's offset within q's inbox, on q's own allocation
    const l3 = try Layout.init(3, 64 * 1024);
    var p3: Places = .{ .ctrl = ctrl };
    for (0..3) |q| p3.inbox[q] = 0x7000_0000_0000 + q * 0x10_0000_0000;
    const a = tableArgs(l3, p3, 1);
    try std.testing.expectEqual(p3.inbox[2] + (l3.slot(1, 2, 0) - l3.inbox(2)), a.out_slots[2]);
    try std.testing.expectEqual(p3.inbox[1] + (l3.flag(0, 1, 0, 0) - l3.inbox(1)), a.in_flags[0]);
    try std.testing.expectEqual(p3.inbox[0] + (l3.slot(1, 0, 0) - l3.inbox(0)), a.out_slots[0]);
}

test "mailbox LL: small two-rank calls in whole 8-byte units take the LL slots, the rest the data slots" {
    const lay = try Layout.initLL(2, 4 << 20, 24 * 1024);
    // the expert sum: 2,560 fp32 a row (10 KiB); LL to 2 rows (20 KiB a rank, 40 KiB of LL words)
    const a8: DevicePtr = 0x7000_0000_0000;
    try std.testing.expect(Mailbox.llTakes(true, lay, .sum_f32, 2 * 10240, .{}, a8, a8 + 4096));
    try std.testing.expect(!Mailbox.llTakes(true, lay, .sum_f32, 3 * 10240, .{}, a8, a8));
    try std.testing.expect(Mailbox.llTakes(true, lay, .pick, 8, .{}, a8, a8));
    try std.testing.expect(Mailbox.llTakes(true, lay, .gather_rows, 2 * 6144, .{ .row_bytes = 6144, .pitch = 12288, .rank_stride = 6144 }, a8, a8 + 64));
    try std.testing.expect(!Mailbox.llTakes(true, lay, .gather_rows, 2 * 6148, .{ .row_bytes = 6148, .pitch = 12296, .rank_stride = 6148 }, a8, a8));
    try std.testing.expect(!Mailbox.llTakes(true, lay, .gather_rows, 2 * 6144, .{ .row_bytes = 6144, .pitch = 12292, .rank_stride = 6144 }, a8, a8)); // pitch not whole units
    try std.testing.expect(!Mailbox.llTakes(true, lay, .gather, 12, .{}, a8, a8)); // not whole 8-byte units
    try std.testing.expect(!Mailbox.llTakes(true, lay, .sum_q16, 528, .{}, a8, a8)); // Q16 never takes LL
    // the suite's buffers sit at 4-byte offsets: the uint2 accesses would fault (CUDA_ERROR_MISALIGNED_ADDRESS, 24 N...
    try std.testing.expect(!Mailbox.llTakes(true, lay, .sum_f32, 1000, .{}, a8 + 4, a8));
    try std.testing.expect(!Mailbox.llTakes(true, lay, .sum_f32, 1000, .{}, a8, a8 + 4));
    try std.testing.expect(!Mailbox.llTakes(false, lay, .gather, 8, .{}, a8, a8)); // an image without tp_mailbox_ll
    try std.testing.expect(!Mailbox.llTakes(true, try Layout.init(2, 4 << 20), .gather, 8, .{}, a8, a8)); // TF_TP_MAILBOX_LL_KB=0
    // the LL pointers: rank me writes its LL slot in the peer's inbox and reads the peer's in its own; device inboxes
    var p: Places = .{ .ctrl = 0x1000 };
    p.inbox[0] = 0x7a00_0000_0000;
    p.inbox[1] = 0x7b00_0000_0000;
    for ([_]u32{ 0, 1 }) |me| {
        const peer = 1 - me;
        var a = pairArgs(lay, p, me);
        const peer_flags = a.peer_flags;
        const my_flags = a.my_flags;
        llArgs(&a, lay, p, me);
        try std.testing.expectEqual(p.inbox[peer] + (lay.llSlot(me, peer, 0) - lay.inbox(peer)), a.peer_slots);
        try std.testing.expectEqual(p.inbox[me] + (lay.llSlot(peer, me, 0) - lay.inbox(me)), a.my_slots);
        try std.testing.expectEqual(@as(u64, lay.ll_bytes), a.slot_bytes);
        try std.testing.expectEqual(peer_flags, a.peer_flags);
        try std.testing.expectEqual(my_flags, a.my_flags);
        // what this rank writes is what the peer reads
        var b = pairArgs(lay, p, peer);
        llArgs(&b, lay, p, peer);
        try std.testing.expectEqual(a.peer_slots, b.my_slots);
    }
}

test "mailbox parts: a call past a slot runs as whole units of at most a slot, in order, covering every byte once" {
    const Case = struct { total: usize, unit: usize, slot: usize, launches: usize };
    for ([_]Case{
        .{ .total = 100, .unit = 1, .slot = 4096, .launches = 1 },
        .{ .total = 12 << 20, .unit = 6144, .slot = 4 << 20, .launches = 4 }, // 2,048 prompt rows of a 3,072-wide bf16 gather: 682 rows a launch
        .{ .total = 64 * 248320, .unit = 248320, .slot = 4 << 20, .launches = 4 }, // 64 rows of a card's logits: 16 rows a launch
        .{ .total = 2048 * 11 * 2560 * 4, .unit = 16, .slot = 4 << 20, .launches = 55 }, // verification mode's fp32 slots
        .{ .total = 8 * 4096, .unit = 16, .slot = 4096, .launches = 8 },
        .{ .total = 0, .unit = 16, .slot = 4096, .launches = 0 },
    }) |c| {
        var it: Parts = .{ .total = c.total, .unit = c.unit, .slot = c.slot };
        var at: usize = 0;
        var n: usize = 0;
        while (it.next()) |p| {
            try std.testing.expectEqual(at, p.at);
            try std.testing.expect(p.len <= c.slot and p.len > 0);
            try std.testing.expect(p.len % c.unit == 0 or p.at + p.len == c.total);
            at += p.len;
            n += 1;
        }
        try std.testing.expectEqual(c.total, at);
        try std.testing.expectEqual(c.launches, n);
    }
}

test "mailbox probe: every size at most a slot, rising, with a whole slot last; patterns differ by rank, size and byte" {
    var buf: [4]usize = undefined;
    try std.testing.expectEqualSlices(usize, &.{ 16, 4096, 64 * 1024 + 16, 4 << 20 }, Mailbox.probeSizes(4 << 20, &buf));
    try std.testing.expectEqualSlices(usize, &.{ 16, 4096 }, Mailbox.probeSizes(4096, &buf));
    var same: usize = 0;
    for (0..4096) |i| {
        same += @intFromBool(Mailbox.pattern(0, 4096, i) == Mailbox.pattern(1, 4096, i));
        same += @intFromBool(Mailbox.pattern(0, 4096, i) == Mailbox.pattern(0, 4097, i));
    }
    // two independent bytes agree 1 time in 256: a pattern that ignored rank or size would agree 4,096 times
    try std.testing.expect(same < 100);
}
