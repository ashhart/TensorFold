const std = @import("std");
const api = @import("engine_api");
const suffix = @import("suffix_cut.zig");

pub const Decision = enum { ordinary, lead, skip };

pub const Gate = struct {
    mutex: std.Io.Mutex = .init,
    active: usize = 0,
    tag: u64 = 0,

    pub fn enter(g: *Gate, io: std.Io, r: *const api.Request) Decision {
        if (r.salted or r.scope != 0 or r.background or r.chunks.len != 1) return .ordinary;
        const at = suffix.position(r.prompt.len) orelse return .ordinary;
        if (r.chunks[0] != at or at > r.cacheKey().len) return .ordinary;
        const tag = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(r.cacheKey()[0..at]));
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        if (g.active != 0 and g.tag != tag) return .skip;
        g.active += 1;
        g.tag = tag;
        return .lead;
    }

    /// `enter` as a lease: `defer lease.release()` gives a `.lead` back on every exit, early returns included.
    pub fn lease(g: *Gate, io: std.Io, r: *const api.Request) Lease {
        const decision = g.enter(io, r);
        return .{ .decision = decision, .held = if (decision == .lead) .{ .gate = g, .io = io } else null };
    }

    /// Gives one `.lead` back; with none active it changes nothing, so a stray call cannot wrap the count.
    pub fn leave(g: *Gate, io: std.Io) void {
        g.mutex.lockUncancelable(io);
        defer g.mutex.unlock(io);
        if (g.active == 0) return;
        g.active -= 1;
        if (g.active == 0) g.tag = 0;
    }
};

/// One request's gate decision; a `.lead` holds the gate until the first `release`, and later calls do nothing.
pub const Lease = struct {
    decision: Decision,
    held: ?struct { gate: *Gate, io: std.Io } = null,

    pub const ordinary: Lease = .{ .decision = .ordinary };

    pub fn release(l: *Lease) void {
        const h = l.held orelse return;
        l.held = null;
        h.gate.leave(h.io);
    }
};

test "turn starts: concurrent raw prompts only speculate for the active prefix" {
    const t = std.testing;
    var gate: Gate = .{};
    var ids: [2048]u32 = @splat(7);
    var r: api.Request = .{ .prompt = &ids, .max_tokens = 8, .chunks = &.{1920} };
    try t.expectEqual(Decision.lead, gate.enter(t.io, &r));
    ids[1920] = 8;
    try t.expectEqual(Decision.lead, gate.enter(t.io, &r));
    ids[1919] = 8;
    try t.expectEqual(Decision.skip, gate.enter(t.io, &r));
    gate.leave(t.io);
    try t.expectEqual(Decision.skip, gate.enter(t.io, &r));
    gate.leave(t.io);
    try t.expectEqual(@as(u64, 0), gate.tag);
    try t.expectEqual(Decision.lead, gate.enter(t.io, &r));
    gate.leave(t.io);
    r.salted = true;
    try t.expectEqual(Decision.ordinary, gate.enter(t.io, &r));
    r.salted = false;
    r.chunks = &.{1921};
    try t.expectEqual(Decision.ordinary, gate.enter(t.io, &r));
    try t.expectEqual(@as(usize, 0), gate.active);
}

/// A raw prompt of 2048 tokens whose speculated prefix (its first 1920) is `tag` throughout.
const Prompt = struct {
    ids: [2048]u32,
    fn of(tag: u32) Prompt {
        return .{ .ids = @splat(tag) };
    }
    fn request(p: *const Prompt) api.Request {
        return .{ .prompt = &p.ids, .max_tokens = 8, .chunks = &.{1920} };
    }
};

fn expectIdle(gate: *Gate) !void {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), gate.active);
    try t.expectEqual(@as(u64, 0), gate.tag);
}

test "suffix gate: a lease releases once, however often release runs" {
    const t = std.testing;
    var gate: Gate = .{};
    const a = Prompt.of(7);
    const b = Prompt.of(9);
    const ra = a.request();
    const rb = b.request();
    var first = gate.lease(t.io, &ra);
    var second = gate.lease(t.io, &ra);
    try t.expectEqual(Decision.lead, first.decision);
    try t.expectEqual(Decision.lead, second.decision);
    try t.expectEqual(@as(usize, 2), gate.active);
    first.release();
    first.release();
    first.release();
    try t.expectEqual(@as(usize, 1), gate.active);
    try t.expectEqual(Decision.skip, gate.enter(t.io, &rb));
    second.release();
    second.release();
    try expectIdle(&gate);
    var other = gate.lease(t.io, &rb);
    defer other.release();
    try t.expectEqual(Decision.lead, other.decision);
}

test "suffix gate: skip and ordinary leases hold nothing, and a stray leave cannot wrap the count" {
    const t = std.testing;
    var gate: Gate = .{};
    const a = Prompt.of(7);
    const b = Prompt.of(9);
    const ra = a.request();
    var rb = b.request();
    gate.leave(t.io);
    try expectIdle(&gate);
    var lead = gate.lease(t.io, &ra);
    var skip = gate.lease(t.io, &rb);
    try t.expectEqual(Decision.skip, skip.decision);
    try t.expect(skip.held == null);
    skip.release();
    try t.expectEqual(@as(usize, 1), gate.active);
    rb.salted = true;
    var plain = gate.lease(t.io, &rb);
    try t.expectEqual(Decision.ordinary, plain.decision);
    plain.release();
    var none: Lease = .ordinary;
    none.release();
    try t.expectEqual(@as(usize, 1), gate.active);
    lead.release();
    gate.leave(t.io);
    gate.leave(t.io);
    try expectIdle(&gate);
    try t.expectEqual(Decision.lead, gate.enter(t.io, &ra));
    try t.expectEqual(@as(usize, 1), gate.active);
    gate.leave(t.io);
    try expectIdle(&gate);
}

/// A request handler's shape: lease, `defer release`, then fail after the lease at `fail_at` (0: never).
fn handle(gate: *Gate, io: std.Io, r: *const api.Request, fail_at: u8) error{ Early, Late }!Decision {
    var lease = gate.lease(io, r);
    defer lease.release();
    if (fail_at == 1) return error.Early;
    if (lease.decision == .lead and fail_at == 2) return error.Late;
    return lease.decision;
}

test "suffix gate: a lead that returns early with an error lets a new prefix lead" {
    const t = std.testing;
    var gate: Gate = .{};
    const a = Prompt.of(7);
    const b = Prompt.of(9);
    const ra = a.request();
    const rb = b.request();
    try t.expectError(error.Early, handle(&gate, t.io, &ra, 1));
    try expectIdle(&gate);
    try t.expectError(error.Late, handle(&gate, t.io, &rb, 2));
    try expectIdle(&gate);
    var held = gate.lease(t.io, &ra);
    try t.expectEqual(Decision.skip, try handle(&gate, t.io, &rb, 2));
    try t.expectError(error.Early, handle(&gate, t.io, &rb, 1));
    try t.expectEqual(Decision.lead, try handle(&gate, t.io, &ra, 0));
    try t.expectError(error.Late, handle(&gate, t.io, &ra, 2));
    try t.expectEqual(@as(usize, 1), gate.active);
    held.release();
    try expectIdle(&gate);
    try t.expectEqual(Decision.lead, try handle(&gate, t.io, &rb, 0));
    try expectIdle(&gate);
}

const Racer = struct {
    gate: *Gate,
    prompts: *const [3]Prompt,
    seed: u32,
    leads: usize = 0,
    skips: usize = 0,
    mixed: usize = 0,

    fn run(r: *Racer) void {
        const io = std.testing.io;
        var x = r.seed;
        for (0..400) |_| {
            x = x *% 1664525 +% 1013904223;
            const which = (x >> 16) % 3;
            const req = r.prompts[which].request();
            var lease = r.gate.lease(io, &req);
            defer lease.release();
            switch (lease.decision) {
                .lead => r.leads += 1,
                .skip => r.skips += 1,
                .ordinary => r.mixed += 1,
            }
            if (lease.decision == .lead) {
                r.gate.mutex.lockUncancelable(io);
                const want = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(req.cacheKey()[0..1920]));
                if (r.gate.active == 0 or r.gate.tag != want) r.mixed += 1;
                r.gate.mutex.unlock(io);
            }
            if ((x >> 8) % 4 == 0) lease.release();
            if ((x >> 10) % 8 == 0) std.Io.sleep(io, .fromMicroseconds(50), .awake) catch {};
        }
    }
};

test "suffix gate: concurrent leases with early releases leave the gate idle, and leads never share a gate" {
    const t = std.testing;
    var gate: Gate = .{};
    const prompts: [3]Prompt = .{ Prompt.of(7), Prompt.of(9), Prompt.of(11) };
    var racers: [8]Racer = undefined;
    var threads: [8]std.Thread = undefined;
    for (&racers, &threads, 0..) |*r, *th, i| {
        r.* = .{ .gate = &gate, .prompts = &prompts, .seed = @intCast(i * 7919 + 1) };
        th.* = try std.Thread.spawn(.{}, Racer.run, .{r});
    }
    for (threads) |th| th.join();
    var leads: usize = 0;
    for (racers) |r| {
        try t.expectEqual(@as(usize, 0), r.mixed);
        try t.expectEqual(@as(usize, 400), r.leads + r.skips);
        leads += r.leads;
    }
    try t.expect(leads > 0);
    try expectIdle(&gate);
    for (&prompts) |*p| {
        const req = p.request();
        var lease = gate.lease(t.io, &req);
        try t.expectEqual(Decision.lead, lease.decision);
        lease.release();
    }
    try expectIdle(&gate);
}
