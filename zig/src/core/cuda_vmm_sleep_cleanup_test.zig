//! CUDA VMM sleep/wake cleanup and placement: failed unmaps keep ownership, alignment holds for absolute addresses.
const std = @import("std");
const vmm = @import("cuda_vmm_sleep.zig");
const Fake = @import("cuda_vmm_sleep_fake.zig").Fake;
const t = std.testing;

const granularity: usize = 64 << 10;
const chunks = 6;
const kv_len: usize = 4096 + 9;

const Src = struct {
    short: bool = false,
    corrupt: bool = false,

    fn byte(offset: usize) u8 {
        return @truncate((offset *% 0x9e3779b97f4a7c15) >> 56);
    }
    fn read(ctx: *anyopaque, _: usize, offset: usize, out: []u8) bool {
        const s: *Src = @ptrCast(@alignCast(ctx));
        if (s.short) return false;
        for (out, 0..) |*b, i| b.* = byte(offset + i);
        if (s.corrupt and offset == 0) out[0] ^= 0x40;
        return true;
    }
    fn source(s: *Src) vmm.Source {
        return .{ .ctx = s, .read = read };
    }
};

/// A loaded region of six chunks: one tensor over five of them, one KV range in the last, one graph exec.
const Rig = struct {
    fake: Fake,
    region: vmm.Region,
    src: Src = .{},
    weight: u64 = 0,
    kv: u64 = 0,

    fn setup(r: *Rig) !void {
        r.* = .{ .fake = .init(t.allocator), .region = undefined };
        errdefer r.fake.deinit();
        r.region = try vmm.Region.init(t.allocator, r.fake.driver(), .{ .bytes = chunks * granularity, .granularity = granularity, .staging = 4093 });
        errdefer r.region.deinit() catch {};
        r.weight = try r.region.place("w", 5 * granularity - 100, 256);
        r.kv = try r.region.placeKv(kv_len, 4096);
        try r.region.load(r.src.source());
        try r.region.capture(7);
    }
    fn chunkVa(r: *const Rig, i: usize) u64 {
        return r.region.va + i * r.region.chunk;
    }
    /// The region's books agree with the driver's: a chunk it holds is a live handle, one it calls mapped is mapped.
    fn expectOwned(r: *Rig) !void {
        var held: usize = 0;
        for (r.region.handles, r.region.mapped, 0..) |h, m, i| {
            held += @intFromBool(h != null);
            if (m) try t.expect(h != null);
            var found = false;
            for (r.fake.maps.items) |x| if (x.va == r.chunkVa(i)) {
                found = true;
                try t.expectEqual(h.?, x.handle);
            };
            try t.expectEqual(m, found);
        }
        try t.expectEqual(held, r.fake.live());
        try t.expect(!r.fake.misuse);
    }
    fn launch(r: *Rig) !void {
        try r.region.admitLaunch(7);
        var buf: [4096]u8 = undefined;
        var off: usize = 0;
        while (off < 5 * granularity - 100) : (off += buf.len) {
            const n = @min(buf.len, 5 * granularity - 100 - off);
            try t.expect(r.fake.peek(r.weight + off, buf[0..n]));
            for (buf[0..n], 0..) |b, i| try t.expectEqual(Src.byte(off + i), b);
        }
    }
    fn close(r: *Rig) !void {
        defer r.fake.deinit();
        try r.region.deinit();
        try t.expectEqual(@as(usize, 0), r.fake.live());
        try t.expectEqual(@as(usize, 0), r.fake.maps.items.len);
        try t.expect(r.fake.reserved == null);
        try t.expect(!r.fake.misuse);
    }
};

const Fault = enum { create_third, map_fourth, access, short, corrupt };

fn plant(r: *Rig, fault: Fault, access_chunk: usize) void {
    switch (fault) {
        .create_third => r.fake.fail_create = r.fake.creates + 2,
        .map_fourth => r.fake.fail_map = r.fake.maps_made + 3,
        .access => r.fake.fail_access = r.fake.accesses + access_chunk,
        .short => r.src.short = true,
        .corrupt => r.src.corrupt = true,
    }
}

fn expected(fault: Fault) anyerror {
    return switch (fault) {
        .create_third => error.OutOfMemory,
        .map_fourth => error.MapFailed,
        .access => error.AccessFailed,
        .short => error.ShortSource,
        .corrupt => error.SourceHashMismatch,
    };
}

/// The cleanup call CUDA keeps refusing for one chunk: its unmap, or the release of its unmapped handle.
const Stuck = enum { unmap, release };

test "cuda vmm sleep cleanup: a wake fault whose cleanup unmap or release keeps failing stays broken and owns the chunk" {
    for (std.enums.values(Stuck)) |kind| for (std.enums.values(Fault)) |fault| for ([_]usize{ 0, 1 }) |stuck| {
        var rig: Rig = undefined;
        try rig.setup();
        try rig.region.sleep(0);
        plant(&rig, fault, stuck);
        switch (kind) {
            .unmap => rig.fake.stuck_unmap = rig.chunkVa(stuck),
            .release => rig.fake.stuck_release = rig.chunkVa(stuck),
        }
        const err: anyerror = if (kind == .unmap) error.UnmapFailed else error.ReleaseFailed;
        try t.expectError(expected(fault), rig.region.wake(rig.src.source()));
        try t.expectEqual(vmm.State.broken, rig.region.state);
        try t.expectEqual(kind == .unmap, rig.region.mapped[stuck]);
        try t.expect(rig.region.handles[stuck] != null);
        try t.expectEqual(rig.region.chunk, rig.region.residentBytes());
        try rig.expectOwned();
        try t.expectError(error.GraphsBlocked, rig.region.admitLaunch(7));
        try t.expectError(error.Broken, rig.region.wake(rig.src.source()));
        for (0..3) |_| {
            try t.expectError(err, rig.region.recover());
            try t.expectError(err, rig.region.deinit());
            try rig.expectOwned();
        }
        try t.expectEqual(@as(usize, 0), rig.fake.frees);
        try t.expect(rig.fake.reserved != null);
        rig.fake.stuck_unmap = null;
        rig.fake.stuck_release = null;
        rig.src = .{};
        try rig.region.recover();
        try t.expectEqual(vmm.State.asleep, rig.region.state);
        try t.expectEqual(@as(usize, 0), rig.fake.live());
        try rig.region.wake(rig.src.source());
        try rig.launch();
        try rig.close();
    };
}

test "cuda vmm sleep cleanup: a refused release during sleep keeps its handle; recover retries it, then wake restores KV" {
    var rig: Rig = undefined;
    try rig.setup();
    var kv: [kv_len]u8 = undefined;
    for (&kv, 0..) |*b, i| b.* = @truncate(i *% 29);
    try t.expect(rig.fake.poke(rig.kv, &kv));
    rig.fake.fail_release = rig.fake.releases + 1;
    try t.expectError(error.ReleaseFailed, rig.region.sleep(0));
    try t.expectEqual(vmm.State.broken, rig.region.state);
    try t.expect(rig.region.handles[1] != null and !rig.region.mapped[1]);
    try t.expect(rig.region.handles[0] == null and rig.region.mapped[2]);
    try rig.expectOwned();
    try t.expectError(error.GraphsBlocked, rig.region.admitLaunch(7));
    try t.expectError(error.Broken, rig.region.wake(rig.src.source()));
    rig.fake.stuck_release = rig.chunkVa(3);
    try t.expectError(error.ReleaseFailed, rig.region.recover());
    try t.expect(rig.region.handles[1] == null and rig.region.handles[3] != null and !rig.region.mapped[3]);
    try rig.expectOwned();
    try t.expectError(error.ReleaseFailed, rig.region.deinit());
    try t.expectEqual(@as(usize, 0), rig.fake.frees);
    try t.expectEqual(@as(usize, 1), rig.fake.live());
    rig.fake.stuck_release = null;
    try rig.region.recover();
    try t.expectEqual(@as(usize, 0), rig.fake.live());
    try rig.region.wake(rig.src.source());
    var back: [kv_len]u8 = undefined;
    try t.expect(rig.fake.peek(rig.kv, &back));
    try t.expectEqualSlices(u8, &kv, &back);
    try rig.launch();
    try rig.close();
}

test "cuda vmm sleep cleanup: a failed first load whose release is refused stays broken and reloads after recover" {
    var fake = Fake.init(t.allocator);
    defer fake.deinit();
    var region = try vmm.Region.init(t.allocator, fake.driver(), .{ .bytes = 3 * granularity, .granularity = granularity });
    var open = true;
    defer if (open) region.deinit() catch {};
    _ = try region.place("w", 2 * granularity, 64);
    var src: Src = .{ .short = true };
    fake.stuck_release = region.va;
    try t.expectError(error.ShortSource, region.load(src.source()));
    try t.expectEqual(vmm.State.broken, region.state);
    try t.expect(region.handles[0] != null and region.handles[1] == null);
    try t.expectEqual(@as(usize, 1), fake.live());
    try t.expectError(error.NotAsleep, region.load(src.source()));
    try t.expectError(error.ReleaseFailed, region.deinit());
    try t.expect(fake.reserved != null);
    fake.stuck_release = null;
    try region.recover();
    src.short = false;
    try region.load(src.source());
    open = false;
    try region.deinit();
    try t.expectEqual(@as(usize, 0), fake.live());
    try t.expect(fake.reserved == null and !fake.misuse);
}

test "cuda vmm sleep cleanup: a primary sleep unmap failure keeps its chunk; recover retries until clean, then wake restores KV" {
    var rig: Rig = undefined;
    try rig.setup();
    var kv: [kv_len]u8 = undefined;
    for (&kv, 0..) |*b, i| b.* = @truncate(i *% 13);
    try t.expect(rig.fake.poke(rig.kv, &kv));
    rig.fake.fail_unmap = rig.fake.unmaps + 1;
    try t.expectError(error.UnmapFailed, rig.region.sleep(0));
    try t.expectEqual(vmm.State.broken, rig.region.state);
    try rig.expectOwned();
    rig.fake.stuck_unmap = rig.chunkVa(3);
    try t.expectError(error.UnmapFailed, rig.region.recover());
    try t.expect(rig.region.mapped[3] and !rig.region.mapped[1]);
    try rig.expectOwned();
    rig.fake.stuck_unmap = null;
    try rig.region.recover();
    try t.expectEqual(@as(usize, 0), rig.region.residentBytes());
    try rig.region.wake(rig.src.source());
    var back: [kv_len]u8 = undefined;
    try t.expect(rig.fake.peek(rig.kv, &back));
    try t.expectEqualSlices(u8, &kv, &back);
    try rig.launch();
    try t.expectError(error.NotAsleep, rig.region.recover());
    try rig.close();
}

test "cuda vmm sleep cleanup: a failed reservation free is reported and kept, and a retry frees it once" {
    var rig: Rig = undefined;
    try rig.setup();
    rig.fake.fail_free = 0;
    try t.expectError(error.FreeFailed, rig.region.deinit());
    try t.expect(rig.fake.reserved != null);
    try t.expectEqual(@as(usize, 0), rig.fake.live());
    try rig.close();
    try t.expectEqual(@as(usize, 2), rig.fake.frees);
}

test "cuda vmm sleep placement: alignment holds for the absolute address when the base only meets the granularity" {
    var fake = Fake.init(t.allocator);
    defer fake.deinit();
    fake.base = 0x7f00_0001_0000;
    var region = try vmm.Region.init(t.allocator, fake.driver(), .{ .bytes = 8 << 20, .granularity = granularity });
    var open = true;
    defer if (open) region.deinit() catch {};
    try t.expect(region.va % granularity == 0 and region.va % (2 << 20) != 0);
    const Want = struct { len: usize, alignment: usize, kv: bool = false };
    for ([_]Want{ .{ .len = 100, .alignment = 64 }, .{ .len = 4096, .alignment = 2 << 20 }, .{ .len = 4096, .alignment = 1 << 20, .kv = true }, .{ .len = 1, .alignment = 8 << 20 } }) |w| {
        const at = if (w.kv) try region.placeKv(w.len, w.alignment) else try region.place("w", w.len, w.alignment);
        try t.expectEqual(@as(u64, 0), at % w.alignment);
        try t.expect(at >= region.va and at + w.len <= region.va + region.len);
    }
    try t.expectEqual(region.va + (2 << 20) - granularity, (region.tensors.items[1].offset) + region.va);
    try t.expectError(error.OutOfRange, region.place("past", 1, 16 << 20));
    var src: Src = .{};
    try region.load(src.source());
    open = false;
    try region.deinit();
    try t.expect(!fake.misuse);
}
