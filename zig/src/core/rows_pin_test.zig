//! Regression tests for prompt-cache spill pins, worker completion fences, and restore disk-pin protection.
const std = @import("std");
const t = std.testing;
const pc = @import("prompt_cache.zig");
const shed = @import("prompt_cache_shed.zig");
const rows = @import("rows_store.zig");
const fx = @import("rows_async_fixture.zig");
const fresh = @import("rows_fake.zig").fresh;
const Fixture = fx.Fixture;
const Gate = fx.Gate;

fn keepQueued(x: *Fixture, tokens: []const u32, at: u32) !void {
    x.f.prompt = tokens;
    x.f.at = at;
    try t.expect(x.s.keep(tokens, at, null, x.f.starts, x.f.spans));
}

fn hasAt(s: *const pc.Store, tokens: []const u32, at: u32) bool {
    for (s.entries.items) |e| {
        if (!e.expired and e.at == at and std.mem.eql(u32, e.tokens, tokens[0 .. at + s.rules.lookahead])) return true;
    }
    return false;
}

fn verifyRestore(x: *Fixture, tokens: []const u32, want_from: u32) !void {
    x.f.prompt = tokens;
    const plan = try x.s.begin(fx.a, tokens, 0, &.{}, x.f.starts, null, x.f.spans);
    defer fx.a.free(plan.marks);
    try t.expectEqual(want_from, plan.from);
    try t.expectEqual(fresh(tokens), x.f.pass(&x.s, plan));
}

test "rows_pin prompt_cache: eviction skips spill-pinned mid-gather candidate in main and decayed_resume" {
    for ([_]pc.Eviction{ .main, .decayed_resume }) |eviction| {
        const tag = if (eviction == .main) "pin-skip-main" else "pin-skip-decay";
        const x = try Fixture.sized(tag, .finish, false, 6000, 1100);
        defer x.close();
        // One 512-token block and the own-state file fit the bounded two-slot handoff while I/O is held.
        x.r.keying.block = 512;
        x.s.most = 2;
        x.s.eviction = eviction;
        var gate: Gate = .{};
        defer gate.release.store(true, .release);
        x.r.file_io = gate.io();

        const pa = fx.prompt(301);
        const pb = fx.prompt(302);
        const pc_tok = fx.prompt(303);

        // Keep A first (older in LRU), start its sliced gather behind Gate so A is spill-pinned, then keep B.
        try keepQueued(x, &pa, 900);
        try t.expect(rows.write.stepBudget(x.r, 0));
        try t.expect(x.r.sliced.active != null);
        try Gate.wait(&gate.entered);
        try t.expectEqual(@as(u16, 1), x.r.sliced.active.?.entry.spill_pins);

        try keepQueued(x, &pb, 850);
        try t.expectEqual(@as(usize, 2), x.s.entries.items.len);

        // Keeping C forces 1 eviction: older pinned A must be skipped, unpinned B evicted instead.
        try keepQueued(x, &pc_tok, 800);
        try t.expect(hasAt(&x.s, &pa, 900));
        try t.expect(!hasAt(&x.s, &pb, 850));
        try t.expect(hasAt(&x.s, &pc_tok, 800));
        try t.expect(x.r.sliced.active != null);
        try t.expectEqual(@as(u64, 0), x.r.sliced.abandoned);

        gate.release.store(true, .release);
        try x.idle(3);
        try x.settle();
        try t.expectEqual(@as(u64, 0), x.r.sliced.abandoned);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

        // Clear RAM (via shed) and prove A restores bit-exact from SSD.
        while (shed.shed(&x.s, 0)) {}
        try t.expectEqual(@as(usize, 0), x.s.entries.items.len);
        try verifyRestore(x, &pa, 900);
    }
}

fn releaseAfterEntered(gate: *Gate) void {
    Gate.wait(&gate.entered) catch {};
    var i: usize = 0;
    while (i < 5) : (i += 1) rows.write.io.nap();
    gate.release.store(true, .release);
}

test "rows_pin prompt_cache: pressure skips pinned gather and allocation keeps its explicit fence" {
    for ([_]bool{ false, true }) |via_shed| {
        const tag = if (via_shed) "pin-fence-shed" else "pin-fence-keep";
        const x = try Fixture.sized(tag, .finish, false, 6000, 1100);
        defer x.close();
        x.s.most = 1;
        var gate: Gate = .{};
        defer gate.release.store(true, .release);
        x.r.file_io = gate.io();

        const pa = fx.prompt(311);
        const pb = fx.prompt(312);

        try keepQueued(x, &pa, 950);
        try t.expect(rows.write.stepBudget(x.r, 0));
        try t.expect(x.r.sliced.active != null);
        try Gate.wait(&gate.entered);
        try t.expectEqual(@as(u16, 1), x.r.sliced.active.?.entry.spill_pins);

        const releaser = try std.Thread.spawn(.{}, releaseAfterEntered, .{&gate});
        defer releaser.join();

        if (via_shed) {
            try t.expect(!shed.shed(&x.s, 0));
            try t.expectEqual(@as(usize, 1), x.s.entries.items.len);
            try t.expect(@import("rows_pin.zig").finishAndFence(&x.s));
            try t.expect(shed.shed(&x.s, 0));
            try t.expectEqual(@as(usize, 0), x.s.entries.items.len);
        } else {
            try keepQueued(x, &pb, 800);
            try t.expectEqual(@as(usize, 1), x.s.entries.items.len);
            try t.expect(hasAt(&x.s, &pb, 800));
        }

        // Gather completed and worker fence reaped cleanly before eviction: zero aborts, zero skips, A is on SSD.
        try t.expect(x.r.sliced.active == null);
        try t.expectEqual(@as(u64, 0), x.r.sliced.abandoned);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
        try t.expectEqual(@as(usize, 1), x.r.states.items.len);
        try verifyRestore(x, &pa, 950);
    }
}

test "rows_pin prompt_cache: restore disk-pin prevents RAM-making spill from evicting target state" {
    const x = try Fixture.sized("pin-restore-disk", .finish, false, 1 << 20, 1100);
    defer x.close();
    x.s.most = 1;

    const px = fx.prompt(321);
    const py = fx.prompt(322);

    // Keep state X and publish it cleanly onto SSD.
    try keepQueued(x, &px, 800);
    try x.idle(1);
    try x.settle();
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    const x_name = x.r.states.items[0].name;
    const x_disk_bytes = x.r.held();

    // Tighten disk cap so X fits alone, while spilling Y (1000 tokens) would exceed cap even if X stayed.
    x.r.cap = x_disk_bytes + 1;

    // Keep Y in RAM (evicts X from RAM; X is already on SSD so no spill occurs; Y remains queued in RAM).
    try keepQueued(x, &py, 1000);
    try t.expect(hasAt(&x.s, &py, 1000));
    try t.expect(!hasAt(&x.s, &px, 800));
    try t.expect(x.r.find(x_name) != null);

    // Restore X from SSD: making RAM room evicts Y, whose spill exceeds cap, yet disk-pinned X stays intact.
    try verifyRestore(x, &px, 800);
    try t.expect(x.r.find(x_name) != null);
    try t.expect(x.r.pinned_disk == null);
    try t.expectEqual(@as(u64, 0), x.r.sliced.abandoned);
}

test "rows_pin prompt_cache: 200-round randomized stress has zero leaks, zero EntryDropped, 100% exact restore" {
    const x = try Fixture.sized("pin-stress", .finish, false, 6000, 1100);
    defer x.close();
    x.s.most = 2;

    var prompts: [6][1100]u32 = undefined;
    const ats: [6]u32 = .{ 600, 700, 800, 850, 900, 950 };
    var refs: [6]u64 = undefined;
    for (0..6) |k| {
        prompts[k] = fx.prompt(@intCast(400 + k));
        refs[k] = fresh(&prompts[k]);
    }

    var prng = std.Random.DefaultPrng.init(0x5A17_BEEF_1234_5678);
    const rnd = prng.random();
    var restored_checks: usize = 0;

    for (0..200) |_| {
        const op = rnd.intRangeAtMost(u8, 0, 9);
        const k = rnd.uintLessThan(usize, prompts.len);
        if (op <= 3) {
            try keepQueued(x, &prompts[k], ats[k]);
        } else if (op <= 5) {
            _ = rows.write.stepBudget(x.r, 0);
        } else if (op == 6) {
            _ = shed.shed(&x.s, 0);
        } else {
            x.f.prompt = &prompts[k];
            const plan = try x.s.begin(fx.a, &prompts[k], 0, &.{}, x.f.starts, null, x.f.spans);
            defer fx.a.free(plan.marks);
            try t.expectEqual(refs[k], x.f.pass(&x.s, plan));
            restored_checks += 1;
        }
    }

    // Drain any remaining pending writes and verify every failure record has zero EntryDropped.
    while (rows.write.pending(x.r)) {
        if (!rows.write.step(x.r)) rows.write.io.nap();
    }
    try x.settle();
    try t.expect(restored_checks > 0);
    try t.expectEqual(@as(u64, 0), x.r.sliced.abandoned);
    for (x.r.failures.records) |rec| if (rec) |f| try t.expect(f.err != error.EntryDropped);
    for (x.s.entries.items) |e| try t.expectEqual(@as(u16, 0), e.spill_pins);

    // Final bit-exact check across every prompt after settling.
    for (0..6) |k| {
        x.f.prompt = &prompts[k];
        const plan = try x.s.begin(fx.a, &prompts[k], 0, &.{}, x.f.starts, null, x.f.spans);
        defer fx.a.free(plan.marks);
        try t.expectEqual(refs[k], x.f.pass(&x.s, plan));
    }
}
