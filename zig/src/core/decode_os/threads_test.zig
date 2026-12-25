//! The whole protocol between two real threads, the device's ring stores relaxed as a shader's are.
const std = @import("std");
const cb = @import("control_block.zig");
const host = @import("host.zig");
const ring = @import("ring.zig");
const round = @import("round.zig");
const tree_round = @import("../tree_round.zig");

const Counter = std.atomic.Value(u32);
const vocab = 1000;
const budget = 20_000;
const burst_rounds = 16;
const window = 3;
/// Polls before a wait gives up, so a lost record fails the test instead of hanging it.
const patience = 1 << 24;

/// Token `k` of the reply; its period shares no factor with the ring, so a stale slot shows.
fn reply(k: u32) u32 {
    return k *% 7 % (vocab - 1);
}

const Rig = struct {
    block: cb.DecodeControlBlock = undefined,
    words: [8]u32 = undefined,
    /// The newest launch submitted, and the newest whose rounds have all run.
    submitted: Counter = .init(0),
    completed: Counter = .init(0),
    stop: std.atomic.Value(bool) = .init(false),

    fn wait(self: *Rig, counter: *const Counter, value: u32) bool {
        for (0..patience) |_| {
            if (counter.load(.acquire) >= value) return true;
            if (self.stop.load(.acquire)) return false;
            std.Thread.yield() catch {};
        }
        return false;
    }

    fn device(self: *Rig) void {
        var launch: u24 = 1;
        while (self.wait(&self.submitted, launch)) : (launch += 1) {
            for (0..burst_rounds) |_| self.oneRound(launch) catch return;
            self.completed.store(launch, .release);
        }
    }

    /// Verifies a chain of right drafts, so a round keeps every row the gate gives it.
    fn oneRound(self: *Rig, launch: u24) !void {
        const block = &self.block;
        const slots: ring.Slots = .{ .words = &self.words };
        const rows = round.open(&block.setup, &block.device, &block.host, launch, window, slots);
        if (rows == 0) return;
        const first = block.device.emitted;
        var tokens: [window]u32 = undefined;
        var parents: [window]i32 = undefined;
        var picks: [window]tree_round.Pick = undefined;
        for (0..rows) |r| {
            const k = first + @as(u32, @intCast(r));
            tokens[r] = if (r == 0) block.device.pending else reply(k - 1);
            parents[r] = @as(i32, @intCast(r)) - 1;
            picks[r] = .{ .token = reply(k) };
        }
        const match = block.device.round;
        const verdict = try tree_round.oracle(match, tokens[0..rows], parents[0..rows], picks[0..rows], &.{});
        round.commit(&block.setup, &block.device, launch, &verdict, slots);
    }
};

test "two threads pass a long reply through an eight-slot ring, launch after launch, and lose nothing" {
    var rig: Rig = .{};
    var stream = try host.Stream.open(&rig.block, &rig.words, .{
        .ring_address = 0,
        .table_address = 0,
        .vocab = vocab,
        .page_rows = budget + 1,
        .budget = budget,
        .burst_rounds = burst_rounds,
        .window = window,
        .kv_rows = 1,
        .pending = 0,
    });
    const thread = try std.Thread.spawn(.{}, Rig.device, .{&rig});
    defer thread.join();
    defer rig.stop.store(true, .release);
    var next: u32 = 0;
    var out: [5]u32 = undefined;
    while (true) {
        const launch = try stream.arm(1);
        rig.submitted.store(launch, .release);
        if (launch % 5 == 0) stream.requestYield();
        var polls: usize = 0;
        while (stream.end == null) : (polls += 1) {
            if (polls == patience) return error.EndNeverLanded;
            const got = try stream.drain(out[0 .. 1 + polls % out.len]);
            for (got.tokens) |id| {
                try std.testing.expectEqual(reply(next), id);
                next += 1;
            }
            if (got.tokens.len == 0) std.Thread.yield() catch {};
        }
        if (!rig.wait(&rig.completed, launch)) return error.LaunchNeverCompleted;
        const settled = try stream.settle();
        if (settled.phase.resumable()) continue;
        try std.testing.expectEqual(cb.Phase.length, settled.phase);
        break;
    }
    try std.testing.expectEqual(@as(u32, budget), next);
}
