//! The two control stages of a device round, `open` and `commit`: what a shader ports, and what the tests run.
const cb = @import("control_block.zig");
const ring = @import("ring.zig");
const tree_round = @import("../tree_round.zig");

const Setup = cb.Setup;
const Device = cb.Device;

/// Gates one encoded round and returns the rows to verify; on zero, no other stage of the round may be dispatched.
pub fn open(setup: *const Setup, device: *Device, host: *const cb.Host, launch: u24, drafted: u32, out: anytype) u32 {
    if (@atomicLoad(u32, &device.state, .acquire) != cb.stateWord(launch, .running)) return 0;
    const unread = device.head -% @atomicLoad(u32, &host.tail, .acquire);
    if (unread >= setup.ring_slots) return 0;
    const ring_room = setup.ring_slots - 1 - unread; // the last slot is kept for the end record
    const kv_room = @as(u64, setup.kv_pages) * setup.page_rows -| device.kv_rows;
    const stop: ?cb.Phase = if (@atomicLoad(u32, &host.cancel, .acquire) != 0)
        .cancelled
    else if (@atomicLoad(u32, &host.yield, .acquire) != 0)
        .yielded
    else if (ring_room == 0)
        .ring_full
    else if (kv_room == 0)
        .kv_full
    else
        null;
    if (stop) |phase| {
        halt(setup, device, launch, phase, out);
        return 0;
    }
    const left = setup.budget - device.emitted;
    const wanted: u32 = if (device.undrafted != 0) 1 else @max(drafted, 1);
    const rows: u32 = @intCast(@min(wanted, setup.window, left, ring_room, kv_room));
    device.round = .{ .rows = rows, .vocab = setup.vocab, .budget = left, .eos_count = setup.stop_count };
    device.accept_mask = 0;
    return rows;
}

/// Lands an open round's verdict: publishes the kept tokens, moves every counter by them, and halts when due.
pub fn commit(setup: *const Setup, device: *Device, launch: u24, result: *const tree_round.Result, out: anytype) void {
    const match = device.round;
    if (match.rows == 0 or @atomicLoad(u32, &device.state, .acquire) != cb.stateWord(launch, .running)) return;
    device.round = cb.no_round;
    device.rounds += 1;
    const verdict = tree_round.decode(result, match) catch return fail(setup, device, launch, .bad_result, out);
    switch (verdict.status) {
        .ok => {},
        .nonfinite => {
            // The serial loop never runs a draft row, so only the pending row alone may fault the stream.
            if (match.rows == 1) return fail(setup, device, launch, .nonfinite, out);
            device.undrafted = 1;
            device.retries +%= 1;
            return rest(setup, device, launch, out);
        },
        .bad_tree => return fail(setup, device, launch, .bad_tree, out),
        .bad_pick => return fail(setup, device, launch, .bad_pick, out),
    }
    for (verdict.path, verdict.tokens) |row, id| {
        device.accept_mask |= @as(u64, 1) << @intCast(row);
        out.put(device.head, ring.encode(device.head, setup.ring_slots, .{ .token = id }));
        device.head +%= 1;
    }
    const kept: u32 = @intCast(verdict.tokens.len);
    device.emitted += kept;
    device.kv_rows += kept;
    device.draw_at += kept;
    device.pending = verdict.tokens[kept - 1];
    device.undrafted = 0;
    switch (verdict.stop) {
        .eos => halt(setup, device, launch, .eos, out),
        .length => halt(setup, device, launch, .length, out),
        .bonus, .invalid => rest(setup, device, launch, out),
    }
}

/// Ends the launch once its rounds are spent, so the last encoded round always leaves an end record.
fn rest(setup: *const Setup, device: *Device, launch: u24, out: anytype) void {
    if (device.rounds >= setup.burst_rounds) halt(setup, device, launch, .burst_done, out);
}

fn fail(setup: *const Setup, device: *Device, launch: u24, fault: cb.Fault, out: anytype) void {
    device.fault = @backingInt(fault);
    halt(setup, device, launch, .fault, out);
}

fn halt(setup: *const Setup, device: *Device, launch: u24, phase: cb.Phase, out: anytype) void {
    out.put(device.head, ring.encode(device.head, setup.ring_slots, .{ .end = phase }));
    device.head +%= 1;
    @atomicStore(u32, &device.state, cb.stateWord(launch, phase), .release);
}
