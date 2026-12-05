//! A switch meeting the idle manager's own close (#4816): it waits it out, and a persistent pool does not brick it.
const std = @import("std");
const api = @import("engine_api");
const idle = @import("idle_unload.zig");
const Harness = @import("idle_unload_test.zig").Harness;
const t = std.testing;

const gib: u64 = 1 << 30;

/// The harness's ledger: `device` is what the backend says this process owns when it is read.
const Ledger = struct {
    var device: std.atomic.Value(u64) = .init(0);
    fn read() api.Owned {
        return .{ .device = device.load(.acquire), .host = 0 };
    }
};

/// The switch's call on its own thread, so a test can see that it waits.
const Closer = struct {
    var man: *idle.Manager = undefined;
    var persistent: api.Owned = .{};
    var result: idle.CloseResult = .stay_resident;
    var done: std.atomic.Value(bool) = .init(false);
    fn run() void {
        result = idle.closeForSwitch(man, persistent);
        done.store(true, .release);
    }
};

/// A harness whose park is checked against the ledger, with a baseline of nothing owned before the load.
fn setup(h: *Harness) !*idle.Manager {
    try h.setup(3600);
    Ledger.device.store(8 * gib, .release);
    const m = h.man.?;
    m.mutex.lockUncancelable(h.io);
    m.baseline = .{ .device = 0, .host = 0 };
    m.owned = Ledger.read;
    m.mutex.unlock(h.io);
    return m;
}

test "idle switch: a switch arriving mid-park waits for the close and then reads a proven release" {
    var h: Harness = .{};
    defer h.deinit();
    const m = try setup(&h);
    h.gate_close.store(true, .release);
    h.expire();
    try h.waitEvent(&h.close_entered);
    // the park is under way: the stub serves, but `close_held` has not returned and A's bytes are still charged
    try t.expect(m.isParked());
    try t.expectEqual(@as(u64, 8 * gib), Ledger.device.load(.acquire));
    try t.expect(!idle.parkProven(m));
    // a switch's close now waits that park out instead of reporting a release the close never made
    Closer.man = m;
    Closer.persistent = .{};
    Closer.done.store(false, .release);
    const thread = try std.Thread.spawn(.{}, Closer.run, .{});
    std.Io.sleep(h.io, .fromMilliseconds(50), .awake) catch {};
    try t.expect(!Closer.done.load(.acquire)); // still waiting: the close owns the engine
    Ledger.device.store(0, .release); // the close returns A's bytes as it completes
    h.close_release.set(h.io);
    thread.join();
    try t.expectEqual(idle.CloseResult.nothing_resident, Closer.result);
    try t.expect(idle.parkProven(m)); // read after the close, so the proof is the close's own
    try t.expect(idle.parkedSettled(m));
    try t.expectEqual(idle.State.unloaded, h.state());
}

test "idle switch: a documented persistent pool parks, proves and reloads instead of bricking the manager" {
    var h: Harness = .{};
    defer h.deinit();
    const m = try setup(&h);
    // the served model's plan documents a 4 MiB pool its close keeps: without that allowance the park would fail
    idle.notePersistent(m, .{ .device = 4 << 20 });
    Ledger.device.store(4 << 20, .release);
    h.expire();
    try h.waitUnloaded(2000);
    try t.expect(idle.parkProven(m));
    try t.expect(!m.release_refused);
    var problem: []const u8 = "";
    try h.reload(&problem);
    try t.expectEqual(idle.State.resident, h.state());
}

test "idle switch: a switch's close uses the candidate's allowance and leaves the manager's own rule alone" {
    var h: Harness = .{};
    defer h.deinit();
    const m = try setup(&h);
    // resident A closes for a switch whose plan documents the 4 MiB pool: that close proves
    Ledger.device.store(4 << 20, .release);
    try t.expectEqual(idle.CloseResult.closed, idle.closeForSwitch(m, .{ .device = 4 << 20 }));
    try t.expect(idle.parkProven(m));
    try t.expectEqual(api.Owned{}, m.persistent); // the timer's own parks go back to the served model's plan
    // a close the switch cannot prove never bricks the manager: the switch itself reports that failure
    var problem: []const u8 = "";
    try h.reload(&problem);
    try t.expectEqual(idle.State.resident, h.state());
    Ledger.device.store(4 << 20, .release);
    try t.expectEqual(idle.CloseResult.closed, idle.closeForSwitch(m, .{}));
    try t.expect(!idle.parkProven(m));
    try t.expect(!m.release_refused);
}
