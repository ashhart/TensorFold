//! commitKeep caller boundary: bad kept rows refuse before staging, and valid rows stage exactly as before.
const std = @import("std");
const keep_stage = @import("commit_keep_stage.zig");
const t = std.testing;

const sentinel: u32 = 0xdead_beef;

const FakeCtx = struct {
    can_reset: bool = true,

    pub fn canReset(self: *const FakeCtx) bool {
        return self.can_reset;
    }
};

const Rows = struct {
    data: [256]u32 = @splat(sentinel),

    pub fn slice(self: *Rows, comptime T: type, n: usize) []T {
        comptime std.debug.assert(T == u32);
        return self.data[0..n];
    }
};

const FakeModel = struct {
    verify_rows: u32 = 128,
    pos: u32 = 10,
    max_context: u32 = 4096,
    reset_owed: bool = false,
    ctx: FakeCtx = .{},
    scan_steps_buf: Rows = .{},
    keep_rows_buf: Rows = .{},

    fn expectUntouched(self: *const FakeModel) !void {
        for (self.scan_steps_buf.data, self.keep_rows_buf.data) |s, k| {
            try t.expectEqual(sentinel, s);
            try t.expectEqual(sentinel, k);
        }
    }
};

/// Model.commitKeep's staging and history sources as they were inline before the preflight, for parity.
fn legacyPlan(m: *FakeModel, accepted_rows: []const u32) keep_stage.Plan {
    const keep_len: u32 = @intCast(accepted_rows.len);
    var contiguous = true;
    const step_dst = m.scan_steps_buf.slice(u32, keep_len);
    const keep_dst = m.keep_rows_buf.slice(u32, keep_len);
    for (accepted_rows, 0..) |r, i| {
        step_dst[i] = r;
        keep_dst[i] = r;
        if (r != i) contiguous = false;
    }
    const hist_src0: u32 = if (keep_len >= 3) 3 + accepted_rows[keep_len - 3] else if (keep_len == 2) 2 else 1;
    const hist_src1: u32 = if (keep_len >= 2) 3 + accepted_rows[keep_len - 2] else 2;
    const hist_src2: u32 = 3 + accepted_rows[keep_len - 1];
    return .{ .keep_len = keep_len, .contiguous = contiguous, .hist_src = .{ hist_src0, hist_src1, hist_src2 } };
}

test "commitKeep stage: rows outside the last verify, out of order or past the context refuse before staging" {
    var full: [129]u32 = undefined;
    for (&full, 0..) |*r, i| r.* = @intCast(i);
    const Case = struct { rows: []const u32, err: anyerror, pos: u32 = 10 };
    const cases = [_]Case{
        .{ .rows = &.{}, .err = error.EmptyPrompt },
        .{ .rows = &full, .err = error.BatchTooLarge },
        .{ .rows = &.{ 0, 128 }, .err = error.BadKeepRows },
        .{ .rows = &.{ 0, 5000 }, .err = error.BadKeepRows },
        .{ .rows = &.{ 0, 2, 2 }, .err = error.BadKeepRows },
        .{ .rows = &.{ 0, 3, 1 }, .err = error.BadKeepRows },
        .{ .rows = &.{ 1, 0 }, .err = error.BadKeepRows },
        .{ .rows = &.{ 0, 1, 4 }, .err = error.ContextLengthExceeded, .pos = 4092 },
        .{ .rows = &.{0}, .err = error.ContextLengthExceeded, .pos = 4096 },
    };
    for (cases) |c| {
        var m: FakeModel = .{ .pos = c.pos };
        try t.expectError(c.err, keep_stage.stage(&m, c.rows));
        try m.expectUntouched();
    }
    var at_edge: FakeModel = .{ .pos = 4091 };
    _ = try keep_stage.stage(&at_edge, &.{ 0, 1, 4 });
}

test "commitKeep stage: owed resets and unproven GPU completion refuse after the row checks, still before staging" {
    var owed: FakeModel = .{ .reset_owed = true };
    try t.expectError(error.ResetOwed, keep_stage.stage(&owed, &.{ 0, 1 }));
    try owed.expectUntouched();
    var busy: FakeModel = .{ .ctx = .{ .can_reset = false } };
    try t.expectError(error.ModelBusy, keep_stage.stage(&busy, &.{0}));
    try busy.expectUntouched();
    try t.expectError(error.BadKeepRows, keep_stage.stage(&busy, &.{ 0, 200 }));
}

test "commitKeep stage: every caller shape stages the same rows and history sources as the inline code" {
    const shapes = [_][]const u32{ &.{0}, &.{ 0, 1 }, &.{ 0, 1, 2 }, &.{ 0, 2, 5, 9 }, &.{ 0, 127 }, &.{ 3, 4 }, &.{ 5, 9, 100, 127 } };
    for (shapes) |rows| try expectParity(rows);
    var prng = std.Random.DefaultPrng.init(0xc0_33_17);
    const r = prng.random();
    var rows: [128]u32 = undefined;
    for (0..3000) |_| {
        var n: usize = 0;
        var next: u32 = if (r.boolean()) 0 else r.uintLessThan(u32, 8);
        const len = r.intRangeAtMost(usize, 1, 128);
        while (n < len and next < 128) : (n += 1) {
            rows[n] = next;
            next += if (r.uintLessThan(u8, 4) == 0) r.intRangeAtMost(u32, 2, 9) else 1;
        }
        try expectParity(rows[0..n]);
    }
}

fn expectParity(rows: []const u32) !void {
    var want_m: FakeModel = .{};
    const want = legacyPlan(&want_m, rows);
    var got_m: FakeModel = .{};
    const got = try keep_stage.stage(&got_m, rows);
    try t.expectEqual(want, got);
    try t.expectEqualSlices(u32, &want_m.scan_steps_buf.data, &got_m.scan_steps_buf.data);
    try t.expectEqualSlices(u32, &want_m.keep_rows_buf.data, &got_m.keep_rows_buf.data);
}
