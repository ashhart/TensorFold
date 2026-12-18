const std = @import("std");
const m = @import("shared_mtp_owned.zig");
const p = @import("shared_mtp_absorb.zig");
const r = @import("shared_mtp_records.zig");
const s = @import("shared_mtp_segments.zig");
const o = @import("shared_mtp_oracle.zig");
const t = std.testing;
const Sha = std.crypto.hash.sha2.Sha256;
const first = [2]u64{ 60, 34 };
/// Packed candidate. Canonical bytes: SHA-256 of rows (position u64, token u32, 2 x u16, LE), then position, finish.
const Fake = struct {
    hist: [2][256]Sha = undefined,
    pos: [2]u64 = first,
    absorbed: [2]bool = .{ false, false },
    bug: enum { none, shifted, mixed, no_token, no_flag, tail, stale } = .none,
    fail_at: ?usize = null,
    fail_rewind: bool = false,
    waves: usize = 0,
    fn init() Fake {
        var k: Fake = .{};
        for (0..2) |i| k.hist[i][first[i]] = Sha.init(.{});
        return k;
    }
    fn row(k: *Fake, lane: usize, at: u64, stamp: u64, token: u32, feat: []const u16) !void {
        if (at > k.pos[lane]) return error.Gap;
        var h = k.hist[lane][at];
        h.update(std.mem.asBytes(&stamp));
        if (k.bug != .no_token) h.update(std.mem.asBytes(&token));
        h.update(std.mem.sliceAsBytes(feat));
        k.hist[lane][at + 1] = h;
        k.pos[lane] = at + 1;
        k.absorbed[lane] = false;
    }
    fn wave(ptr: *anyopaque, view: m.View, w: p.Wave, finish: [8]bool) !void {
        const k: *Fake = @ptrCast(@alignCast(ptr));
        k.waves += 1;
        for (w.items[0..w.count], 0..) |seg, i| {
            const src = if (k.bug == .mixed and w.count > 1) w.items[(i + 1) % w.count] else seg;
            for (0..seg.rows) |j| {
                if (k.fail_at == k.waves - 1 and j == seg.rows / 2) return error.Injected;
                const off = src.offset + @min(j, src.rows - 1);
                const stamp = (if (k.bug == .shifted) seg.at else seg.head_at) + j;
                const token = view.follow[off] +% @intFromBool(k.bug == .tail and seg.head_at + j == first[0] + 128); // lane 0's last row
                try k.row(seg.index, seg.head_at + j, stamp, token, view.features[off * 2 ..][0..2]);
            }
            k.absorbed[seg.index] = finish[i];
        }
    }
    fn digest(ptr: *anyopaque, lane: usize) [32]u8 {
        const k: *Fake = @ptrCast(@alignCast(ptr));
        var h = k.hist[lane][k.pos[lane]];
        h.update(std.mem.asBytes(&k.pos[lane]));
        if (k.bug != .no_flag) h.update(&.{@intFromBool(k.absorbed[lane])});
        return h.finalResult();
    }
    fn rewind(ptr: *anyopaque, lane: usize, key: r.Key, to: u64, finish: bool) !void {
        const k: *Fake = @ptrCast(@alignCast(ptr));
        _ = key;
        if (k.fail_rewind) return error.Injected;
        if (k.bug != .stale) k.pos[lane] = to; // planted stale: the old position and its rows stay visible
        k.absorbed[lane] = finish;
    }
    fn exec(k: *Fake) s.Exec {
        return .{ .ptr = k, .run = wave, .rewind = rewind };
    }
    fn probe(k: *Fake) o.Probe {
        return .{ .ptr = k, .digest = digest };
    }
};
/// Independent serial reference head: one running hash per lane, its own byte encoding, contiguous passes only.
const Ref = struct {
    sha: [2]Sha = .{ Sha.init(.{}), Sha.init(.{}) },
    pos: [2]u64,
    done: [2]bool = .{ false, false },
    fn pass(ptr: *anyopaque, lane: usize, head_at: u64, features: []const u16, follow: []const u32, finish: bool) !void {
        const k: *Ref = @ptrCast(@alignCast(ptr));
        if (head_at != k.pos[lane] or features.len != 2 * follow.len) return error.Gap;
        for (follow, 0..) |token, j| {
            var b: [16]u8 = undefined;
            std.mem.writeInt(u64, b[0..8], head_at + j, .little);
            std.mem.writeInt(u32, b[8..12], token, .little);
            std.mem.writeInt(u16, b[12..14], features[2 * j], .little);
            std.mem.writeInt(u16, b[14..16], features[2 * j + 1], .little);
            k.sha[lane].update(&b);
        }
        k.pos[lane] = head_at + follow.len;
        k.done[lane] = finish;
    }
    fn digest(ptr: *anyopaque, lane: usize) [32]u8 {
        const k: *Ref = @ptrCast(@alignCast(ptr));
        var b: [9]u8 = undefined;
        std.mem.writeInt(u64, b[0..8], k.pos[lane], .little);
        b[8] = @intFromBool(k.done[lane]);
        var h = k.sha[lane];
        h.update(&b);
        return h.finalResult();
    }
    fn serial(k: *Ref) o.Serial {
        return .{ .ptr = k, .pass = pass, .probe = .{ .ptr = k, .digest = digest } };
    }
};
const Fixture = struct {
    slots: m.Slots = .{},
    ledger: m.Ledger,
    facts: [2]r.SelectedLane = undefined,
    features: [2][258]u16 = undefined,
    follow: [2][129]u32 = undefined,
    rows: [2]usize = .{ 129, 127 },
    ring: [2]usize = .{ 0, 0 },
    heads: [2]s.Head = undefined,
    owner: ?*m.Owner = null,
    fn init() !Fixture {
        var f: Fixture = .{ .ledger = try m.Ledger.init(.{ .host = 1 << 20, .device = 10000, .pinned = 1024 }, .{ .weights = 100, .state = 20, .last = 8, .pinned = 64, .host = 12 }, 16) };
        f.facts = .{ .{ .key = try f.slots.open(2), .context = 512, .head_enabled = true }, .{ .key = try f.slots.open(9), .context = 1024, .sampled = true } };
        for (&f.features, 0..) |*v, i| for (v, 0..) |*x, j| {
            x.* = @intCast(1 + i * 300 + j);
        };
        for (&f.follow, 0..) |*v, i| for (v, 0..) |*x, j| {
            x.* = @intCast(1000 + i * 200 + j);
        };
        return f;
    }
    fn inputs(f: *Fixture) [2]m.Input {
        return .{ .{ .key = f.facts[0].key, .at = 100, .shift = 40, .features = &f.features[0], .follow = f.follow[0][0..f.rows[0]], .ring_start = f.ring[0] }, .{ .key = f.facts[1].key, .at = 130, .shift = 96, .features = &f.features[1], .follow = f.follow[1][0..f.rows[1]], .ring_start = f.ring[1] } };
    }
    fn run(f: *Fixture, a: std.mem.Allocator) !s.Run {
        const frame: r.Frame = .{ .round = 42, .geometry = .{ .runnable = 16, .selected = 2, .heads = 1, .context_min = 512, .context_max = 1024, .sampled = true, .mix = @splat(7) }, .slots = &f.facts };
        const source = f.inputs();
        f.owner = try m.Owner.create(a, &f.ledger, &f.slots, frame, &source, 2);
        f.heads = .{ .{ .key = f.facts[0].key, .pos = first[0] }, .{ .key = f.facts[1].key, .pos = first[1] } };
        return s.Run.init(f.owner.?, &f.heads);
    }
    fn expected(f: *Fixture, a: std.mem.Allocator, out: []o.Checkpoint) ![]o.Checkpoint {
        var ref: Ref = .{ .pos = first };
        const source = f.inputs();
        return o.reference(a, ref.serial(), &source, 2, out);
    }
    /// Main's serial bytes for lane's first `rows` rows: the original ring through the reference alone.
    fn prefix(f: *Fixture, lane: usize, rows: usize) ![32]u8 {
        var src = f.inputs()[lane];
        src.follow = src.follow[0..rows];
        var ref: Ref = .{ .pos = .{ first[lane], 0 } };
        var buf: [2]o.Checkpoint = undefined;
        _ = try o.reference(t.allocator, ref.serial(), (&src)[0..1], 2, &buf);
        if (rows < f.rows[lane]) ref.done[0] = false; // only the span's last row stays finished after a rewind
        return Ref.digest(&ref, 0);
    }
    fn deinit(f: *Fixture) void {
        const w = f.owner orelse return;
        if (w.flight) |x| w.completeDrained(x.ticket, false) catch unreachable;
        w.destroy() catch unreachable;
        f.owner = null;
    }
    fn idle(f: *Fixture) !void {
        for (f.slots.pins) |pin| try t.expectEqual(@as(u16, 0), pin);
        try t.expect(f.owner.?.flight == null);
    }
};
fn last(cs: []const o.Checkpoint, lane: usize) [32]u8 {
    var d: [32]u8 = @splat(0);
    for (cs) |c| if (c.lane == lane) {
        d = c.digest;
    };
    return d;
}
/// The candidate's probed bytes for lane equal main's serial prefix at the head's logical position.
fn restored(f: *Fixture, k: *Fake, lane: usize) !bool {
    return std.mem.eql(u8, &try f.prefix(lane, f.heads[lane].pos - first[lane]), &Fake.digest(k, lane));
}
fn finishAll(run: *s.Run, k: *Fake, cs: []const o.Checkpoint, f: *Fixture) !void {
    while (try run.step(k.exec())) {}
    for (0..2) |lane| {
        try t.expectEqual(first[lane] + f.rows[lane], run.heads[lane].pos);
        try t.expectEqual(f.rows[lane] > 0, run.heads[lane].absorbed);
        if (f.rows[lane] > 0) try t.expectEqualSlices(u8, &last(cs, lane), &Fake.digest(k, lane));
    }
    try f.idle();
}

test "shared MTP segments: packed 16-row waves equal main's serial 128-row passes byte for byte, five repeats" {
    const cases = [_][4]usize{ .{ 129, 127, 0, 0 }, .{ 128, 128, 127, 5 }, .{ 16, 17, 120, 128 }, .{ 1, 0, 0, 0 }, .{ 0, 0, 0, 0 } };
    const counts = [_]usize{ 3, 2, 2, 1, 0 };
    for (cases, counts) |c, count| {
        var f = try Fixture.init();
        f.rows = .{ c[0], c[1] };
        f.ring = .{ c[2], c[3] };
        var buf: [8]o.Checkpoint = undefined;
        const cs = try f.expected(t.allocator, &buf);
        try t.expectEqual(count, cs.len);
        for (0..5) |_| {
            var k = Fake.init();
            var run = try f.run(t.allocator);
            defer f.deinit();
            try o.drain(&run, k.exec(), k.probe(), cs);
            try finishAll(&run, &k, cs, &f);
        }
        try t.expectEqual(@as(usize, 0), f.ledger.owners);
    }
}

test "shared MTP segments: the independent oracle fails each planted candidate-only head fault" {
    // wrong position stamp, a peer's rows, no follow token, no finish byte, a wrong final partial row
    inline for (.{ .shifted, .mixed, .no_token, .no_flag, .tail }) |bug| {
        var f = try Fixture.init();
        var buf: [8]o.Checkpoint = undefined;
        const cs = try f.expected(t.allocator, &buf);
        var k = Fake.init();
        k.bug = bug;
        var run = try f.run(t.allocator);
        defer f.deinit();
        try t.expectError(error.ByteMismatch, o.drain(&run, k.exec(), k.probe(), cs));
        try f.idle();
    }
}

test "shared MTP segments: drain refuses empty, partial, foreign or misordered checkpoints before any pass" {
    var g = try Fixture.init();
    var buf: [8]o.Checkpoint = undefined;
    const cs = try g.expected(t.allocator, &buf);
    try t.expectEqual([3]u64{ 188, 189, 161 }, [3]u64{ cs[0].pos, cs[1].pos, cs[2].pos });
    var unknown = cs[0..3].*;
    unknown[2].lane = 2;
    var late = cs[0..3].*;
    late[0].pos -= 1;
    const swapped = [_]o.Checkpoint{ cs[1], cs[0], cs[2] };
    const twice = [_]o.Checkpoint{ cs[0], cs[0], cs[1], cs[2] };
    // none with work pending, lane 1 omitted, lane 0's final tail omitted, its 128-row pass omitted, then the rest
    const bad = [_][]const o.Checkpoint{ &.{}, cs[0..2], &.{ cs[0], cs[2] }, cs[1..3], &unknown, &late, &swapped, &twice };
    for (bad) |e| {
        var f = try Fixture.init();
        var k = Fake.init();
        k.bug = .tail; // a wrong final partial row is never green when its checkpoint is missing
        var run = try f.run(t.allocator);
        defer f.deinit();
        try t.expectError(error.Coverage, o.drain(&run, k.exec(), k.probe(), e));
        try t.expectEqual(@as(usize, 0), k.waves);
        try f.idle();
    }
}

test "shared MTP segments: shifted rounds, unrewound holds and mixed or reused slots refuse before execution" {
    for ([_][2]u64{ .{ 61, 34 }, .{ 59, 34 }, .{ 60, 33 }, .{ 60, 35 } }) |pos| {
        var f = try Fixture.init();
        var k = Fake.init();
        var run = try f.run(t.allocator);
        defer f.deinit();
        f.heads[0].pos = pos[0];
        f.heads[1].pos = pos[1];
        try t.expectError(error.Shifted, run.step(k.exec()));
        try t.expectEqual(@as(usize, 0), k.waves);
        try t.expectEqual(@as(usize, 0), f.owner.?.spans[0].done + f.owner.?.spans[1].done);
        try f.idle();
    }
    var f = try Fixture.init();
    var k = Fake.init();
    var run = try f.run(t.allocator);
    defer f.deinit();
    std.mem.swap(s.Head, &f.heads[0], &f.heads[1]);
    try t.expectError(error.SlotMismatch, s.Run.init(f.owner.?, &f.heads));
    try t.expectError(error.SlotMismatch, run.step(k.exec()));
    try t.expectError(error.SlotMismatch, s.Run.init(f.owner.?, f.heads[0..1]));
    std.mem.swap(s.Head, &f.heads[0], &f.heads[1]);
    try t.expect(try run.step(k.exec()));
    f.heads[0].pos += 3; // a hold's draft rows, not rewound after verify
    f.heads[0].held = 3;
    try t.expectError(error.Shifted, run.step(k.exec()));
    try t.expectError(error.Rollback, f.heads[0].rewind(80));
    try f.heads[0].rewind(76);
    try t.expectEqual(@as(u8, 0), f.heads[0].held);
    try t.expect(try run.step(k.exec()));
    try f.slots.close(f.facts[1].key);
    _ = try f.slots.open(9);
    try t.expectError(error.StaleSlot, run.step(k.exec()));
    try t.expectEqual(@as(usize, 2), k.waves);
    try f.idle();
}

test "shared MTP segments: rollback at every seam, tails included, restores main's prefix bytes before replay" {
    var g = try Fixture.init();
    var buf: [8]o.Checkpoint = undefined;
    const cs = try g.expected(t.allocator, &buf);
    var seams: usize = 0;
    for (0..10) |waves| for (0..2) |lane| for (0..10) |seam| {
        if (seam > 0 and (seam - 1) * 16 >= g.rows[lane]) continue; // past the final partial seam
        var f = try Fixture.init();
        var k = Fake.init();
        var run = try f.run(t.allocator);
        defer f.deinit();
        var before: [10][32]u8 = undefined; // lane's bytes at each wave boundary, before absorbing past it
        for (0..waves + 1) |w| {
            before[w] = Fake.digest(&k, lane);
            if (w < waves) try t.expect(try run.step(k.exec()));
        }
        const to = first[lane] + @min(seam * 16, f.rows[lane]);
        if (to > f.heads[lane].pos) continue;
        const peer = 1 - lane;
        const peer_head = f.heads[peer];
        const peer_bytes = Fake.digest(&k, peer);
        try t.expectError(error.BeforeSpan, run.rollback(k.exec(), lane, first[lane] - 1));
        try t.expectError(error.Rollback, run.rollback(k.exec(), lane, f.heads[lane].pos + 1));
        try run.rollback(k.exec(), lane, to);
        try t.expectEqual(s.Head{ .key = f.facts[lane].key, .pos = to, .absorbed = to - first[lane] == f.rows[lane] }, f.heads[lane]);
        try t.expectEqual(to - first[lane], f.owner.?.spans[lane].done);
        try t.expect(try restored(&f, &k, lane)); // immediately, before any replay
        try t.expectEqualSlices(u8, &before[seam], &Fake.digest(&k, lane));
        try t.expectEqual(peer_head, f.heads[peer]);
        try t.expectEqualSlices(u8, &peer_bytes, &Fake.digest(&k, peer));
        try finishAll(&run, &k, cs, &f);
        seams += 1;
    };
    try t.expectEqual(@as(usize, 109), seams); // lane 0: 45 + 10, lane 1: 36 + 9 + 9
    var f = try Fixture.init();
    var k = Fake.init();
    var run = try f.run(t.allocator);
    defer f.deinit();
    try t.expectError(error.SlotMismatch, run.rollback(k.exec(), 2, 60));
    const w = (try f.owner.?.next()).?;
    try t.expectError(error.Busy, run.rollback(k.exec(), 0, 60));
    try f.owner.?.completeDrained(w.ticket, false);
    try t.expect(try run.step(k.exec()));
    k.fail_rewind = true; // the state rewind fails: the lane is poisoned and keeps its rows and progress
    try t.expectError(error.Injected, run.rollback(k.exec(), 0, 60));
    try t.expect(f.heads[0].poisoned and f.heads[0].pos == 76 and f.owner.?.spans[0].done == 16);
    try t.expectError(error.Poisoned, run.step(k.exec()));
    try f.idle();
    k.fail_rewind = false;
    k.bug = .stale; // planted candidate: the rewind keeps row 76 visible to Probe
    try run.rollback(k.exec(), 0, 60);
    try t.expect(!try restored(&f, &k, 0));
    try finishAll(&run, &k, cs, &f); // replay hides it, so only the immediate check catches a stale rewind
}

test "shared MTP segments: a failed pass at every wave keeps pins, spans and peers, then rolls back to the seam" {
    var g = try Fixture.init();
    var buf: [8]o.Checkpoint = undefined;
    const cs = try g.expected(t.allocator, &buf);
    for (0..9) |fail| {
        var f = try Fixture.init();
        var k = Fake.init();
        k.fail_at = fail;
        var run = try f.run(t.allocator);
        defer f.deinit();
        for (0..fail) |_| try t.expect(try run.step(k.exec()));
        const before = [2]usize{ f.owner.?.spans[0].done, f.owner.?.spans[1].done };
        try t.expectError(error.Injected, run.step(k.exec()));
        try f.idle();
        try t.expectEqual(before, [2]usize{ f.owner.?.spans[0].done, f.owner.?.spans[1].done });
        const tail = fail == 8; // lane 1's 127 rows end one wave before lane 0's 129
        try t.expect(f.heads[0].poisoned and f.heads[1].poisoned != tail);
        try t.expectError(error.Poisoned, run.step(k.exec()));
        try t.expectEqual(fail + 1, k.waves);
        k.fail_at = null;
        for (0..2) |lane| if (f.heads[lane].poisoned) {
            try run.rollback(k.exec(), lane, f.heads[lane].pos);
            try t.expect(try restored(&f, &k, lane)); // the failed wave's partial rows are gone before replay
        };
        try finishAll(&run, &k, cs, &f);
    }
    try t.checkAllAllocationFailures(t.allocator, allocationCase, .{});
}
fn allocationCase(a: std.mem.Allocator) !void {
    var f = try Fixture.init();
    var buf: [8]o.Checkpoint = undefined;
    const cs = try f.expected(a, &buf);
    var k = Fake.init();
    var run = f.run(a) catch |err| {
        try t.expectEqual(@as(usize, 0), f.ledger.owners);
        try t.expectEqual(@as(usize, 12), f.ledger.used.host);
        return err;
    };
    defer f.deinit();
    try o.drain(&run, k.exec(), k.probe(), cs);
}
