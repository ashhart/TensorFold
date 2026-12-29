//! Exercise the planner across prompt boundaries and simulated decode rounds.
const std = @import("std");
const sched = @import("sched.zig");
const Planner = sched.Planner;
const Piece = sched.Piece;
const snapshotPoint = sched.snapshotPoint;

test "a round whose last piece rounds up past the budget left ends the round (batch.py: budget <= 0)" {
    // a piece rounding up past the budget left ends the round (an unsigned budget once overflowed here)
    var p = Planner.init(std.testing.allocator, .{});
    defer p.deinit();
    try p.seqs.append(p.gpa, .{ .key = 1, .n = 2045, .submitted = 1, .done = 0, .save_at = null });
    try p.seqs.append(p.gpa, .{ .key = 2, .n = 9000, .submitted = 2, .done = 3, .save_at = null });
    try p.seqs.append(p.gpa, .{ .key = 3, .n = 9500, .submitted = 3, .done = 0, .save_at = null });
    var out: std.ArrayList(Piece) = .empty;
    defer out.deinit(p.gpa);
    var finals: std.ArrayList(usize) = .empty;
    defer finals.deinit(p.gpa);
    try p.plan(null, &out, &finals);
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqual(Piece{ .key = 1, .start = 0, .end = 2044, .save = false }, out.items[0]);
    try std.testing.expectEqual(Piece{ .key = 2, .start = 3, .end = 16, .save = false }, out.items[1]);
    try std.testing.expectEqualSlices(usize, &.{1}, finals.items);
}

test "a prompt that leaves mid-prefill is kept at its last grid point, if that is new and before its replay point" {
    var p = Planner.init(std.testing.allocator, .{});
    defer p.deinit();
    try p.seqs.append(p.gpa, .{ .key = 1, .n = 9000, .submitted = 0, .done = 4096, .cached = 0, .save_at = snapshotPoint(9000) });
    try p.seqs.append(p.gpa, .{ .key = 2, .n = 9000, .submitted = 0, .done = 4096, .cached = 4096, .save_at = snapshotPoint(9000) });
    try p.seqs.append(p.gpa, .{ .key = 3, .n = 9000, .submitted = 0, .done = 4100, .cached = 0, .save_at = snapshotPoint(9000) });
    try p.seqs.append(p.gpa, .{ .key = 4, .n = 9000, .submitted = 0, .done = 8992, .cached = 0, .save_at = null });
    try p.seqs.append(p.gpa, .{ .key = 5, .n = 9000, .submitted = 0, .done = 48, .cached = 0, .save_at = snapshotPoint(9000) });
    try p.seqs.append(p.gpa, .{ .key = 6, .n = 9000, .submitted = 0, .done = 4096, .cached = 0, .save_at = snapshotPoint(9000), .decoding = true });
    try std.testing.expectEqual(@as(?u64, 4096), p.leaving(1));
    try std.testing.expectEqual(@as(?u64, null), p.leaving(2)); // nothing past what it resumed from
    try std.testing.expectEqual(@as(?u64, null), p.leaving(3)); // off the grid
    try std.testing.expectEqual(@as(?u64, null), p.leaving(4)); // its replay point is saved already
    try std.testing.expectEqual(@as(?u64, null), p.leaving(5)); // under session_min
    try std.testing.expectEqual(@as(?u64, null), p.leaving(6)); // its prompt is in
    try std.testing.expectEqual(@as(?u64, null), p.leaving(99));
}

fn turnsBeside(p: *Planner, turns: usize, new: u64, pause_s: f64) !struct { read: f64, wrote: f64, worst_wait: f64 } {
    const round_s = 0.04;
    var out: std.ArrayList(Piece) = .empty;
    defer out.deinit(p.gpa);
    var finals: std.ArrayList(usize) = .empty;
    defer finals.deinit(p.gpa);
    try p.seqs.append(p.gpa, .{ .key = 1, .n = 9, .submitted = 1, .done = 8, .save_at = null, .decoding = true });
    var read: f64 = 0;
    var wrote: f64 = 0;
    var worst: f64 = 0;
    for (0..turns) |i| {
        const key = i + 2;
        try p.seqs.append(p.gpa, .{ .key = key, .n = new + 1, .submitted = @floatFromInt(key), .done = 0, .save_at = null });
        var waited: f64 = 0;
        while (p.seq(key)) |x| {
            if (waited > 2) return error.NoProgress;
            const started = x.done > 0;
            try p.plan(null, &out, &finals);
            var piece_s: f64 = 0;
            for (out.items) |q| piece_s += 0.0004 * @as(f64, @floatFromInt(q.end - q.start));
            if (!started and piece_s == 0) waited += round_s;
            read += piece_s;
            wrote += round_s;
            if (finals.items.len > 0) p.ended(key); // a reply of one token
            p.after(piece_s, round_s);
        }
        worst = @max(worst, waited);
        var idle: f64 = 0;
        while (idle < pause_s) : (idle += round_s) {
            try p.plan(null, &out, &finals);
            p.after(0, round_s);
        }
    }
    return .{ .read = read, .wrote = wrote, .worst_wait = worst };
}

test "TF_DSV41_PREFILL_CARRY_S: turns sent back to back repay the streams that write, and a pause owes nothing" {
    const t = std.testing;
    for ([_]u64{ 1460, 400 }) |new| {
        var today = Planner.init(t.allocator, .{});
        defer today.deinit();
        const a = try turnsBeside(&today, 20, new, 0);
        try t.expect(a.wrote < 0.3 * a.read); // forgiven at the end of every turn
        try t.expectEqual(@as(f64, 0), a.worst_wait);
        var carry = Planner.init(t.allocator, .{ .carry_s = 1.0 });
        defer carry.deinit();
        const b = try turnsBeside(&carry, 20, new, 0);
        try t.expectEqual(a.read, b.read);
        try t.expect(b.wrote > 0.9 * b.read); // the last turn still owes
        try t.expect(b.worst_wait > 0 and b.worst_wait <= 1.04);
        var paused = Planner.init(t.allocator, .{ .carry_s = 1.0 });
        defer paused.deinit();
        try t.expectEqual(@as(f64, 0), (try turnsBeside(&paused, 20, new, 1.0)).worst_wait);
    }
}

test "TF_DSV41_PREFILL_CARRY_S: the cap holds, and a debt ends with the last stream that was owed" {
    const t = std.testing;
    var p = Planner.init(t.allocator, .{ .carry_s = 0.25 });
    defer p.deinit();
    try p.seqs.append(p.gpa, .{ .key = 1, .n = 9, .submitted = 1, .done = 8, .save_at = null, .decoding = true });
    p.beside = true;
    p.after(4.0, 0.04);
    try t.expectEqual(@as(f64, 0.25), p.fair.debt);
    p.ended(1);
    p.after(0, 0.04);
    try t.expectEqual(@as(f64, 0), p.fair.debt);
    try t.expect(!p.fair.carried and p.fair.allow(true));
}

test "TF_DSV41_PREFILL_OWE_ALONE=0: a long prompt read alone keeps going when a short chat joins and writes" {
    const t = std.testing;
    for ([_]bool{ true, false }) |owe| {
        var p = Planner.init(t.allocator, .{ .owe_alone = owe });
        defer p.deinit();
        var out: std.ArrayList(Piece) = .empty;
        defer out.deinit(p.gpa);
        var finals: std.ArrayList(usize) = .empty;
        defer finals.deinit(p.gpa);
        try p.seqs.append(p.gpa, .{ .key = 1, .n = 200001, .submitted = 1, .done = 0, .save_at = null });
        for (0..10) |_| { // 8 s of reading, nobody writes
            try p.plan(null, &out, &finals);
            p.after(0.8, 0);
        }
        const before = p.seq(1).?.done;
        try p.seqs.append(p.gpa, .{ .key = 2, .n = 9, .submitted = 2, .done = 8, .save_at = null, .decoding = true });
        var rounds: usize = 0;
        while (p.seq(1).?.done == before and rounds < 50) : (rounds += 1) {
            try p.plan(null, &out, &finals);
            p.after(if (out.items.len > 0) 0.4 else 0, 0.04);
        }
        try t.expect(if (owe) rounds >= 20 and rounds <= 22 else rounds == 1);
    }
}
