//! Real radix store, real page pool, real background files, and an exact deterministic recurrence oracle.
const std = @import("std");
const disk = @import("prompt_page_disk.zig");
const radix = @import("prompt_radix.zig");
const kv = @import("kv_pool.zig");
const clock = @import("rows_io.zig");
const t = std.testing;
const State = extern struct { at: u32 = 0, reserved: u32 = 0, hash: u64 = 0 };
const Fake = struct {
    pool: kv.Pool,
    data: [64][16]u8 = @splat(@splat(0)),
    live: State = .{},
    imports: usize = 0,
    fail_page: ?usize = null,
    fail_state: bool = false,
    blanks: usize = 0,
    drops: usize = 0,
    fn of(p: *anyopaque) *Fake {
        return @ptrCast(@alignCast(p));
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return @sizeOf(State);
    }
    fn save(p: *anyopaque, _: ?*anyopaque, at: u32) !radix.Saved {
        const s = try t.allocator.create(State);
        s.* = of(p).live;
        s.at = at;
        return s;
    }
    fn restore(p: *anyopaque, _: ?*anyopaque, saved: radix.Saved) !void {
        const s: *State = @ptrCast(@alignCast(saved));
        of(p).live = s.*;
    }
    fn drop(p: *anyopaque, saved: radix.Saved) void {
        const s: *State = @ptrCast(@alignCast(saved));
        of(p).drops += 1;
        t.allocator.destroy(s);
    }
    fn family(f: *Fake) radix.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
    fn readPage(p: *anyopaque, id: u32, out: []u8) !void {
        @memcpy(out, &of(p).data[id]);
    }
    fn writePage(p: *anyopaque, id: u32, in: []const u8) !void {
        if (of(p).fail_page == of(p).imports) return error.InjectedCodec;
        @memcpy(&of(p).data[id], in);
        of(p).imports += 1;
    }
    fn stateSize(_: *anyopaque, _: radix.Saved) !u64 {
        return @sizeOf(State);
    }
    fn readState(_: *anyopaque, saved: radix.Saved, off: u64, out: []u8) !void {
        const s: *State = @ptrCast(@alignCast(saved));
        @memcpy(out, std.mem.asBytes(s)[@intCast(off)..][0..out.len]);
    }
    fn blank(p: *anyopaque, at: u32, len: u64) !radix.Saved {
        if (len != @sizeOf(State)) return error.Corrupt;
        const s = try t.allocator.create(State);
        s.* = .{ .at = at };
        of(p).blanks += 1;
        return s;
    }
    fn writeState(p: *anyopaque, saved: radix.Saved, off: u64, in: []const u8) !void {
        const s: *State = @ptrCast(@alignCast(saved));
        if (of(p).fail_state) return error.InjectedCodec;
        @memcpy(std.mem.asBytes(s)[@intCast(off)..][0..in.len], in);
    }
    fn finish(_: *anyopaque, saved: radix.Saved) !void {
        const s: *State = @ptrCast(@alignCast(saved));
        if (s.reserved != 0) return error.Corrupt;
    }
    fn codec(f: *Fake) disk.Codec {
        return .{ .ctx = f, .page_bytes = 16, .read_page = readPage, .write_page = writePage, .state_size = stateSize, .read_state = readState, .state_blank = blank, .write_state = writeState, .state_finish = finish };
    }
};
pub const Rig = struct {
    f: *Fake,
    s: *radix.Store,
    tier: *disk.Tier,
    pub fn open(root: []const u8, id: disk.Identity) !Rig {
        if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
        const f = try t.allocator.create(Fake);
        errdefer t.allocator.destroy(f);
        f.* = .{ .pool = try kv.Pool.init(t.allocator, 64, 16) };
        errdefer f.pool.deinit();
        const s = try t.allocator.create(radix.Store);
        errdefer t.allocator.destroy(s);
        s.* = try radix.Store.init(t.allocator, f.family(), radix.pagesOf(kv.Pool, &f.pool, 16), .{ .page = 4, .grid = 4, .planned = true, .min_gap = 0 });
        errdefer s.deinit();
        s.limit(.{ .pages = 64, .snaps = 2 });
        return .{ .f = f, .s = s, .tier = try disk.Tier.open(s, root, id, f.codec(), .{ .cap = 1 << 26, .daily = 1 << 27, .floor = 0, .staging = 1 << 20, .reads = 1 << 20 }) };
    }
    pub fn close(r: Rig) void {
        r.s.deinit();
        t.allocator.destroy(r.s);
        r.f.pool.deinit();
        t.allocator.destroy(r.f);
    }
    pub fn keep(r: Rig, q: radix.Query, at: u32) !void {
        const n = at / 4;
        const ids = try t.allocator.alloc(u32, n);
        defer t.allocator.free(ids);
        try t.expect(r.f.pool.hold(ids));
        defer for (ids) |id| r.f.pool.release(id);
        for (ids, 0..) |id, i| @memcpy(&r.f.data[id], std.mem.sliceAsBytes(q.key[i * 4 ..][0..4]));
        r.f.live = .{ .at = at, .hash = hash(q.key[0..at]) };
        const path = try t.allocator.alloc(u32, n);
        defer t.allocator.free(path);
        try t.expect(r.s.keep(q, at, null, ids, path).held);
    }
    pub fn flush(r: Rig) !void {
        const until = clock.nowNs() + 5 * std.time.ns_per_s;
        while (true) {
            r.tier.flush();
            if (r.tier.pending.items.len == 0 and r.tier.worker.idle()) {
                r.tier.flush();
                break;
            }
            if (clock.nowNs() > until) return error.DiskTimeout;
            clock.nap();
        }
    }
    pub fn evict(r: Rig, q: radix.Query) !void {
        const f = r.s.find(q) orelse return error.NoState;
        r.s.tree.evictAt(f);
    }
    pub fn begin(r: Rig, q: radix.Query) !u32 {
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(t.allocator);
        defer for (adopt.items) |id| r.f.pool.release(id);
        const p = try r.s.begin(t.allocator, q, 0, &.{}, null, &adopt);
        defer p.deinit(t.allocator);
        for (adopt.items, 0..) |id, i| try t.expectEqualSlices(u8, std.mem.sliceAsBytes(q.key[i * 4 ..][0..4]), &r.f.data[id]);
        return p.from;
    }
};
pub fn hash(tokens: []const u32) u64 {
    var h: u64 = 0;
    for (tokens) |v| h = (h ^ v) *% 0x100000001b3;
    return h;
}
pub const identity_base: disk.Identity = .{ .checkpoint = @splat(1), .profile = @splat(2) };
test "page disk: eviction restores exact page and recurrence bytes on the actual radix begin path" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    const prompt = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
    const q = radix.Query.of(&prompt);
    try r.keep(q, 16);
    try r.flush();
    try r.evict(q);
    try t.expectEqual(@as(usize, 64), r.f.pool.available());
    r.f.live = .{};
    try t.expectEqual(@as(u32, 16), try r.begin(q));
    try t.expectEqual(hash(prompt[0..16]), r.f.live.hash);
    try t.expectEqual(@as(u64, 1), r.tier.counts.restored);
}

pub const prompt_a = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
test "page disk: full checkpoint/profile digests, exact optional salt, namespace and cut schedule isolate identical keys" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    var q = radix.Query.of(&prompt_a);
    try r.keep(q, 16);
    try r.flush();
    try r.evict(q);
    for (0..5) |case| {
        switch (case) {
            0 => r.tier.identity.checkpoint[31] ^= 1,
            1 => r.tier.identity.profile[31] ^= 1,
            2 => q.salt = 0,
            3 => q.namespace = 8,
            4 => q.starts = &.{ 4, 8, 12, 16 },
            else => unreachable,
        }
        try t.expectEqual(@as(u32, 0), try r.begin(q));
        try t.expectEqual(@as(usize, 0), r.f.imports);
        r.tier.identity = identity_base;
        q = .of(&prompt_a);
    }
    // The same masked token words still need the complete tenant salt, including a high-bit change.
    q.salt = 7;
    try r.keep(q, 16);
    try r.flush();
    try r.evict(q);
    q.salt = 7 ^ (@as(u64, 1) << 63);
    try t.expectEqual(@as(u32, 0), try r.begin(q));
    q.salt = 7;
    try t.expectEqual(@as(u32, 16), try r.begin(q));
    try t.expectEqual(hash(prompt_a[0..16]), r.f.live.hash);
}

const Fault = enum { truncate, payload, footer, torn };
fn plant(r: Rig, fault: Fault) !void {
    const c = @import("sys").c;
    var d = try std.Io.Dir.cwd().openDir(t.io, r.tier.worker.dir, .{ .iterate = true });
    defer d.close(t.io);
    var it = d.iterate();
    while (try it.next(t.io)) |ent| {
        if (!std.mem.endsWith(u8, ent.name, ".pblk")) continue;
        var buf: [1400]u8 = undefined;
        const path = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ r.tier.worker.dir, ent.name }, 0);
        const fd = c.open(path, .{ .ACCMODE = .RDWR }, @as(c.mode_t, 0));
        if (fd < 0) return error.FixtureOpen;
        defer _ = c.close(fd);
        const end = c.lseek(fd, 0, c.SEEK.END);
        if (fault == .truncate) {
            try t.expectEqual(@as(c_int, 0), c.ftruncate(fd, 7));
        } else if (fault == .torn) {
            var dst: [1400]u8 = undefined;
            const part = try std.fmt.bufPrintSentinel(&dst, "{s}.part", .{path}, 0);
            try t.expectEqual(@as(c_int, 0), c.rename(path, part));
        } else {
            const off = if (fault == .footer) end - 48 else 0;
            var byte: [1]u8 = undefined;
            try t.expectEqual(@as(isize, 1), c.pread(fd, &byte, 1, off));
            byte[0] ^= 0x80;
            try t.expectEqual(@as(isize, 1), c.pwrite(fd, &byte, 1, off));
        }
        return;
    }
    return error.FixtureFileMissing;
}
test "page disk: truncated, torn, corrupted payload and wrong-key files recompute before any page is published" {
    for ([_]Fault{ .truncate, .torn, .payload, .footer }) |fault| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(root);
        const r = try Rig.open(root, identity_base);
        defer r.close();
        const q = radix.Query.of(&prompt_a);
        try r.keep(q, 16);
        try r.flush();
        try r.evict(q);
        try plant(r, fault);
        try t.expectEqual(@as(u32, 0), try r.begin(q));
        try t.expectEqual(@as(usize, 0), r.f.imports);
        try t.expectEqual(@as(usize, 64), r.f.pool.available());
        try t.expectEqual(@as(u64, 0), r.tier.counts.restored);
        const misses = r.tier.counts;
        try t.expect(misses.no_page + misses.corrupt + misses.key_mismatch > 0);
        try r.keep(q, 16); // A miss recomputes and repairs the rejected page on the writer.
        try r.flush();
        try r.evict(q);
        try t.expectEqual(@as(u32, 16), try r.begin(q));
    }
}

test "page disk: writes run on a different thread and pending immutable cuts pin their pages until staging" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    const q = radix.Query.of(&prompt_a);
    try r.keep(q, 16);
    const found = r.s.find(q).?;
    try t.expectEqual(@as(u32, 1), found.node.pins);
    try t.expectEqual(@as(u64, 0), r.tier.worker.writes.load(.acquire));
    try r.flush();
    try t.expectEqual(@as(u32, 0), found.node.pins);
    try t.expect(r.tier.worker.io_thread != std.Thread.getCurrentId());
    try t.expect(r.tier.worker.writes.load(.acquire) >= 6);
    try r.evict(q);
}

fn unnamed(_: *anyopaque, _: [32]u8) bool {
    return false;
}
test "page disk: queued read completes before lookup, cancellation frees its credit, and a later identical request can read" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    const q = radix.Query.of(&prompt_a);
    try r.keep(q, 16);
    try r.flush();
    try r.evict(q);
    r.tier.prefetch(q);
    var owner: u8 = 0;
    r.tier.sweep(&owner, unnamed);
    const until = clock.nowNs() + std.time.ns_per_s;
    while (!r.tier.worker.idle() and clock.nowNs() < until) clock.nap();
    r.tier.sweep(&owner, unnamed);
    try t.expect(r.tier.worker.readJob(r.tier.requestName(q)) == null);
    try t.expectEqual(@as(u64, 0), r.tier.worker.read_used);
    r.tier.prefetch(q);
    while (!r.tier.worker.idle() and clock.nowNs() < until) clock.nap();
    try t.expect(r.tier.worker.readJob(r.tier.requestName(q)).?.done.load(.acquire));
    try t.expectEqual(@as(usize, 0), r.f.imports); // Prefetch is file-only; it never calls the page codec.
    try t.expectEqual(@as(u32, 16), try r.begin(q));
    try r.evict(q);
    try t.expectEqual(@as(u32, 16), try r.begin(q));
}

test "page disk: cap, daily cap and read credits refuse work and remain fresh-pass exact" {
    for (0..3) |case| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(root);
        const r = try Rig.open(root, identity_base);
        defer r.close();
        if (case == 0) r.tier.worker.limits.cap = 0;
        if (case == 1) r.tier.worker.limits.daily = 0;
        const q = radix.Query.of(&prompt_a);
        try r.keep(q, 16);
        try r.flush();
        try r.evict(q);
        if (case == 2) r.tier.worker.limits.reads = 0;
        try t.expectEqual(@as(u32, 0), try r.begin(q));
        try t.expect(r.tier.counts.budget > 0);
        try t.expectEqual(@as(usize, 0), r.f.imports);
        try t.expectEqual(@as(usize, 64), r.f.pool.available());
    }
}

fn advance(h_: u64, tokens: []const u32) u64 {
    var h = h_;
    for (tokens) |v| h = (h ^ v) *% 0x100000001b3;
    return h;
}
fn reply(h_: u64) [8]u32 {
    var h = h_;
    var out: [8]u32 = undefined;
    for (&out) |*v| {
        h = h *% 6364136223846793005 +% 1442695040888963407;
        v.* = @truncate(h >> 17);
    }
    return out;
}
test "page disk: seeded multi-turn replay raises reused rows while exact reply tokens equal cache-off" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    var prompt: [129]u32 = undefined;
    var seed: u64 = 0x57219;
    for (&prompt) |*v| {
        seed = seed *% 2862933555777941757 +% 3037000493;
        v.* = @truncate(seed >> 19);
    }
    var reused: usize = 0;
    var total: usize = 0;
    for (0..16) |turn| {
        const tokens = prompt[0 .. 9 + turn * 8];
        const q = radix.Query.of(tokens);
        r.f.live = .{};
        const from = try r.begin(q);
        total += tokens.len;
        reused += from;
        const resumed = advance(r.f.live.hash, tokens[from..]);
        try t.expectEqualSlices(u32, &reply(hash(tokens)), &reply(resumed));
        const at: u32 = @intCast((tokens.len - 1) / 4 * 4);
        try r.keep(q, at);
        try r.flush();
        try r.evict(q); // More pressure than the retained VRAM budget: each turn loses every saved cut.
    }
    try t.expect(reused > total / 2);
    try t.expectEqual(@as(u64, 15), r.tier.counts.restored);
    std.debug.print("page disk replay: turns=16 reused={d}/{d}; cache-off reused=0; exact synthetic replies=16\n", .{ reused, total });
}

test "page disk: request memory pressure abandons pinned staging without any filesystem or device copy" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    try r.keep(.of(&prompt_a), 16);
    try t.expect(r.s.reclaim(64));
    try t.expectEqual(@as(usize, 0), r.tier.pending.items.len);
    try t.expectEqual(@as(u64, 0), r.tier.worker.writes.load(.acquire));
    try t.expect(r.tier.counts.budget > 0);
    try t.expectEqual(@as(usize, 64), r.f.pool.available());
}

test "page disk: a flush of the store lets go of a cut that still waits for the write thread" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    for ([_]u32{ 0, 1 }) |retain| {
        try r.keep(.of(&prompt_a), 8);
        try r.keep(.of(&prompt_a), 16);
        _ = try r.s.flush(retain);
        try t.expectEqual(@as(usize, 0), r.tier.pending.items.len);
        r.tier.flush(); // the next boundary reads no node that is gone
        try t.expectEqual(@as(u64, 0), r.tier.worker.writes.load(.acquire));
        try t.expectEqual(@as(usize, retain), r.s.tree.snaps);
    }
}

test "page disk: a process restart reuses durable cuts and another checkpoint with the same shape stays cold" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const q = radix.Query.of(&prompt_a);
    {
        const r = try Rig.open(root, identity_base);
        defer r.close();
        try r.keep(q, 16);
        try r.flush();
    }
    {
        var other = identity_base;
        other.checkpoint[31] ^= 1;
        const r = try Rig.open(root, other);
        defer r.close();
        try t.expectEqual(@as(u32, 0), try r.begin(q));
        try t.expectEqual(@as(usize, 0), r.f.imports);
    }
    const r = try Rig.open(root, identity_base);
    defer r.close();
    try t.expectEqual(@as(u32, 16), try r.begin(q));
    try t.expectEqual(hash(prompt_a[0..16]), r.f.live.hash);
}

test "page disk: consecutive pages retain one name as a grid-scheduled conversation grows" {
    const chain = @import("rows_chain.zig");
    var a_names: [2]chain.Name = undefined;
    var b_names: [4]chain.Name = undefined;
    const key: chain.Keying = .{ .identity = 0, .context = @splat(0x57), .block = 4, .grid = 8, .planned = true };
    chain.blocks(key, &prompt_a, &.{}, &.{}, 8, 0, 2, &a_names);
    chain.blocks(key, &prompt_a, &.{}, &.{}, 16, 0, 4, &b_names);
    try t.expectEqualSlices(chain.Name, &a_names, b_names[0..2]);
}

test "page disk: the actual lane queue starts a salt-keyed prefetch without a legacy snapshot cache" {
    const api = @import("engine_api.zig");
    const fetch = @import("lane_host_fetch.zig");
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    var q = radix.Query.of(&prompt_a);
    q.salt = 9;
    try r.keep(q, 16);
    try r.flush();
    try r.evict(q);
    var request: api.Request = .{ .prompt = &prompt_a, .max_tokens = 8, .salted = true, .cache_salt = 9 };
    var job: api.LaneHost.Job = undefined;
    job.request = &request;
    job.fetch = .{};
    var jobs = [_]*api.LaneHost.Job{&job};
    var h: api.LaneHost = undefined;
    h.page_disk = r.tier;
    h.cache = null;
    h.queued = .empty;
    h.queued.items = &jobs;
    h.queued.capacity = 1;
    h.admitted = .empty;
    fetch.queue(&h);
    try t.expect(job.fetch.page_looked);
    try t.expectEqual(r.tier.requestName(q), job.fetch.page_name.?);
    const until = clock.nowNs() + std.time.ns_per_s;
    while (!r.tier.worker.idle() and clock.nowNs() < until) clock.nap();
    try t.expect(r.tier.worker.readJob(job.fetch.page_name.?).?.done.load(.acquire));
    try t.expectEqual(@as(usize, 0), r.f.imports);
    try t.expectEqual(@as(u32, 16), try r.begin(q));
}

test "page disk: lookup extends a surviving VRAM prefix and uploads only consecutive missing pages" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);
    const r = try Rig.open(root, identity_base);
    defer r.close();
    const q = radix.Query.of(&prompt_a);
    try r.keep(q, 16);
    try r.flush();
    try r.keep(q, 8);
    try r.flush();
    try r.evict(q);
    try t.expectEqual(@as(u32, 8), r.s.find(q).?.at());
    try t.expectEqual(@as(u32, 16), try r.begin(q));
    try t.expectEqual(@as(usize, 2), r.f.imports);
    try t.expectEqual(hash(prompt_a[0..16]), r.f.live.hash);
}

comptime {
    _ = @import("page_disk_faults_test.zig");
}

test "page disk: Windows refuses the tier by name" {
    if (@import("builtin").os.tag != .windows) return error.SkipZigTest;
    try t.expectError(error.PageDiskPlatform, @import("page_disk_files.zig").mkdir("page-disk-refused"));
}
