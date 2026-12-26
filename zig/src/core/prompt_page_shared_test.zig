//! Two paged stores over real pools and one shared folder: what one keeps, the other resumes byte for byte.
const std = @import("std");
const builtin = @import("builtin");
const radix = @import("prompt_radix.zig");
const shared = @import("prompt_page_shared.zig");
const rig = @import("prompt_page_disk_test.zig");
const files = @import("shm_prefix/files.zig");
const t = std.testing;
const c = @import("sys").c;
const windows = builtin.os.tag == .windows;
const prompt = rig.prompt_a;

/// A process of the test: its own store and pool, the shared tier attached and the disk tier taken off.
const Side = struct {
    r: rig.Rig,
    tier: *shared.Tier,

    fn open(place: *const Place, id: @import("prompt_page_disk.zig").Identity) !Side {
        const r = try rig.Rig.open(place.disk, id);
        errdefer r.close();
        const codec = r.tier.codec;
        r.tier.close();
        const tier = try shared.Tier.open(r.s, place.shm, id, codec, .{ .cap = 1 << 22, .floor = 0 });
        tier.rescan_ns = 0;
        return .{ .r = r, .tier = tier };
    }
    fn close(s: Side) void {
        s.r.close();
    }
    /// Keeps the cut at `at` and shows it, as a request does that ends a pass there.
    fn show(s: Side, q: radix.Query, at: u32) !void {
        try s.r.keep(q, at);
        s.tier.flush();
        try t.expect(s.tier.waiting.items.len == 0 and s.tier.out == null);
    }
    /// Resumes `q` and holds the recurrence it brought back against a fresh pass.
    fn expectResume(s: Side, q: radix.Query, at: u32) !void {
        s.r.f.live = .{};
        try t.expectEqual(at, try s.r.begin(q));
        try t.expectEqual(if (at == 0) 0 else rig.hash(q.key[0..at]), s.r.f.live.hash);
    }
};

const Place = struct {
    tmp: t.TmpDir,
    disk: [:0]u8,
    shm: []u8,

    fn open() !Place {
        if (windows) return error.SkipZigTest;
        var tmp = t.tmpDir(.{});
        errdefer tmp.cleanup();
        const disk = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        errdefer t.allocator.free(disk);
        return .{ .tmp = tmp, .disk = disk, .shm = try std.fmt.allocPrint(t.allocator, "{s}/shared", .{disk}) };
    }
    fn close(p: *Place) void {
        t.allocator.free(p.shm);
        t.allocator.free(p.disk);
        p.tmp.cleanup();
    }
};

test "page shared: a cut one store kept resumes another store's request with the same pages and state" {
    var place = try Place.open();
    defer place.close();
    const a = try Side.open(&place, rig.identity_base);
    defer a.close();
    const b = try Side.open(&place, rig.identity_base);
    defer b.close();
    const q = radix.Query.of(&prompt);
    try b.expectResume(q, 0);
    try a.show(q, 16);
    try t.expectEqual(@as(u64, 1), a.tier.counts.published);
    try b.expectResume(q, 16);
    try t.expectEqual(@as(usize, 4), b.r.f.imports);
    try t.expectEqual(@as(u64, 1), b.tier.counts.restored);
    // The store has it now: the next request reads no shared page.
    try b.expectResume(q, 16);
    try t.expectEqual(@as(usize, 4), b.r.f.imports);
    try t.expectEqual(@as(u64, 1), b.tier.counts.restored);
}

test "page shared: a second store extends the first one's cut and uploads only the pages it lacks" {
    var place = try Place.open();
    defer place.close();
    const a = try Side.open(&place, rig.identity_base);
    defer a.close();
    const b = try Side.open(&place, rig.identity_base);
    defer b.close();
    const q = radix.Query.of(&prompt);
    try a.show(q, 8);
    try b.expectResume(q, 8);
    try b.show(q, 16);
    try t.expectEqual(@as(u64, 1), b.tier.counts.published);
    try a.expectResume(q, 16);
    try t.expectEqual(@as(usize, 2), a.r.f.imports);
    var other = prompt;
    other[13] = 99; // the last page of the deeper cut differs, so only the shallower one is this prompt's
    try b.r.evict(q);
    try b.expectResume(.of(&other), 8);
}

test "page shared: a cut some process already shows is not written again" {
    var place = try Place.open();
    defer place.close();
    const a = try Side.open(&place, rig.identity_base);
    defer a.close();
    const b = try Side.open(&place, rig.identity_base);
    defer b.close();
    const q = radix.Query.of(&prompt);
    try a.show(q, 16);
    const held = a.tier.publisher.held;
    try b.show(q, 16);
    try t.expectEqual(@as(u64, 1), b.tier.counts.known);
    try t.expectEqual(@as(u64, 0), b.tier.publisher.held);
    try a.r.evict(q);
    try a.show(q, 16);
    try t.expectEqual(@as(u64, 1), a.tier.counts.known);
    try t.expectEqual(held, a.tier.publisher.held);
}

test "page shared: another checkpoint, profile, salt, namespace, schedule or image request finds nothing" {
    var place = try Place.open();
    defer place.close();
    const a = try Side.open(&place, rig.identity_base);
    defer a.close();
    const b = try Side.open(&place, rig.identity_base);
    defer b.close();
    const q = radix.Query.of(&prompt);
    try a.show(q, 16);
    for (0..4) |case| {
        var x = q;
        switch (case) {
            0 => x.salt = 0,
            1 => x.namespace = 8,
            2 => x.starts = &.{ 4, 8, 12, 16 },
            else => x.frame = 1,
        }
        try b.expectResume(x, 0);
    }
    for (0..2) |case| {
        var id = rig.identity_base;
        if (case == 0) id.checkpoint[31] ^= 1 else id.profile[31] ^= 1;
        const other = try Side.open(&place, id);
        defer other.close();
        try other.expectResume(q, 0);
        try t.expectEqual(@as(usize, 1), other.tier.reader.peers.items.len); // its own
    }
    try t.expectEqual(@as(usize, 0), b.r.f.imports);
    // The whole salt counts, its top bit too.
    var salted = q;
    salted.salt = 7;
    try a.show(salted, 16);
    salted.salt = 7 ^ (@as(u64, 1) << 63);
    try b.expectResume(salted, 0);
    salted.salt = 7;
    try b.expectResume(salted, 16);
}

/// Turns one bit of the first payload of a store's first extent over.
fn damage(a: Side) !void {
    if (comptime windows) return error.SkipZigTest;
    var buf: files.Name = undefined;
    const p = a.tier.publisher;
    const name = files.extentName(&buf, p.owner, 1);
    try t.expectEqual(@as(c_int, 0), c.fchmodat(p.dir, name, 0o600, 0));
    const fd = c.openat(p.dir, name, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, @as(c.mode_t, 0));
    try t.expect(fd >= 0);
    defer _ = c.close(fd);
    var byte: [1]u8 = undefined;
    try t.expectEqual(@as(isize, 1), c.pread(fd, &byte, 1, 16384));
    byte[0] ^= 1;
    try t.expectEqual(@as(isize, 1), c.pwrite(fd, &byte, 1, 16384));
    try t.expectEqual(@as(c_int, 0), c.fchmod(fd, 0o400));
}

test "page shared: a damaged page or a failed upload leaves the store empty, and the request prefills" {
    for (0..3) |case| {
        var place = try Place.open();
        defer place.close();
        const a = try Side.open(&place, rig.identity_base);
        defer a.close();
        const b = try Side.open(&place, rig.identity_base);
        defer b.close();
        const q = radix.Query.of(&prompt);
        try a.show(q, 16);
        switch (case) {
            0 => try damage(a),
            1 => b.r.f.fail_page = 2,
            else => b.r.f.fail_state = true,
        }
        try b.expectResume(q, 0);
        try t.expectEqual(@as(u64, 1), b.tier.counts.failed);
        try t.expectEqual(@as(u64, 0), b.tier.counts.restored);
        try t.expectEqual(@as(usize, 64), b.r.f.pool.available());
        try t.expectEqual(b.r.f.blanks, b.r.f.drops);
        // The pass it runs instead keeps the cut, and the store resumes that one.
        try b.r.keep(q, 16);
        try b.expectResume(q, 16);
    }
}

test "page shared: a cut goes out in slices, pinned and unseen until it is whole, and memory pressure drops it" {
    var place = try Place.open();
    defer place.close();
    const a = try Side.open(&place, rig.identity_base);
    defer a.close();
    const b = try Side.open(&place, rig.identity_base);
    defer b.close();
    const q = radix.Query.of(&prompt);
    try a.r.keep(q, 8);
    try a.r.keep(q, 16);
    const deep = a.r.s.find(q).?.node;
    try t.expectEqual(@as(u32, 1), deep.pins);
    try t.expectEqual(@as(usize, 2), a.tier.waiting.items.len);
    a.tier.slice = 1; // one payload a boundary
    var boundaries: usize = 0;
    while (a.tier.counts.published == 0) : (boundaries += 1) {
        try t.expect(boundaries < 10);
        try b.expectResume(q, 0);
        a.tier.flush();
    }
    try t.expect(boundaries >= 3); // two pages and the state
    try b.expectResume(q, 8);
    // The second cut is on its way out; what it holds comes back.
    try t.expect(a.tier.out != null and deep.pins == 1);
    const held = a.tier.publisher.held;
    a.tier.pressure();
    try t.expectEqual(@as(u32, 0), deep.pins);
    a.tier.flush();
    try t.expectEqual(@as(u64, 1), a.tier.counts.published);
    try t.expectEqual(held, a.tier.publisher.held);
    a.tier.slice = 1 << 20;
    for (0..2) |_| try a.r.evict(q);
    try t.expectEqual(@as(usize, 64), a.r.f.pool.available()); // neither cut left a page referenced
    try a.show(q, 16);
    try b.expectResume(q, 16);
}

test "page shared: a flush lets go of waiting cuts and withdraws the shown ones; forgetting one prefix is refused" {
    for ([_]u32{ 0, 1 }) |retain| {
        var place = try Place.open();
        defer place.close();
        const a = try Side.open(&place, rig.identity_base);
        defer a.close();
        const b = try Side.open(&place, rig.identity_base);
        defer b.close();
        const q = radix.Query.of(&prompt);
        try a.show(q, 8);
        try a.r.keep(q, 12);
        try a.r.keep(q, 16);
        a.tier.slice = 1;
        a.tier.flush();
        try t.expect(a.tier.waiting.items.len == 1 and a.tier.out != null); // one waits, one is halfway out
        try t.expectError(error.PageDiskUnsupported, a.r.s.forgetPrefix(prompt[0..4], null));
        _ = try a.r.s.flush(retain);
        try t.expect(a.tier.waiting.items.len == 0 and a.tier.out == null);
        try t.expectEqual(@as(u64, 0), a.tier.publisher.held);
        a.tier.flush(); // the next boundary reads no node that is gone
        try t.expectEqual(@as(u64, 1), a.tier.counts.published);
        try b.expectResume(q, 0);
        try a.expectResume(q, if (retain == 0) 0 else 16);
        a.tier.slice = 1 << 20;
        try a.show(q, 8); // a segment that was withdrawn takes new cuts
        try b.expectResume(q, 8);
    }
}

test "page shared: a segment without room, or a mount below its floor, publishes nothing and serving goes on" {
    var place = try Place.open();
    defer place.close();
    const a = try Side.open(&place, rig.identity_base);
    defer a.close();
    const b = try Side.open(&place, rig.identity_base);
    defer b.close();
    const q = radix.Query.of(&prompt);
    a.tier.floor = std.math.maxInt(u64);
    try a.show(q, 8);
    a.tier.floor = 0;
    a.tier.publisher.cap = 32768;
    try a.show(q, 16);
    try t.expectEqual(@as(u64, 2), a.tier.counts.room);
    try t.expectEqual(@as(u64, 0), a.tier.publisher.held);
    try b.expectResume(q, 0);
    try a.expectResume(q, 16);
}

test "page shared: a store that closes takes its cuts away and leaves the others' alone" {
    var place = try Place.open();
    defer place.close();
    const b = try Side.open(&place, rig.identity_base);
    defer b.close();
    const q = radix.Query.of(&prompt);
    {
        const a = try Side.open(&place, rig.identity_base);
        defer a.close();
        try a.show(q, 16);
        try b.show(.of(prompt[1..]), 12);
        try b.expectResume(q, 16);
        try b.r.evict(q);
        try a.expectResume(.of(prompt[1..]), 12);
    }
    try b.expectResume(q, 0);
    try t.expectEqual(@as(usize, 1), b.tier.reader.peers.items.len);
    const d = try Side.open(&place, rig.identity_base);
    defer d.close();
    try d.expectResume(.of(prompt[1..]), 12);
}
