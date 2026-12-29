//! Planning a disk restore must honor memory, compatibility and measured savings without mutating the cache.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const fake = @import("rows_fake.zig");
const select = @import("rows_select.zig");
const t = std.testing;
const a = t.allocator;
const Rig = struct {
    family: fake.Fake = .{ .gpa = a },
    disk: rows.Rows = undefined,
    store: pc.Store = undefined,
    prompt: [64]u32 = undefined,
    fn init(x: *Rig) void {
        for (&x.prompt, 0..) |*token, i| token.* = @intCast(101 + i * 7);
        x.family.prompt = &x.prompt;
        const f = x.family.snapshots();
        x.disk = .{ .gpa = a, .family = f, .img = f.vtable.rows.?, .sync_writes = true, .root = undefined, .dir = undefined, .keying = .{ .identity = 17, .block = rows.block_tokens, .lookahead = 1 }, .cap = 1 << 30, .daily = 1 << 30, .read_rate = 1000, .prefill_rate = 100 };
        x.store = pc.Store.init(a, f, .{ .min_prompt = 0, .min_gap = 1, .lookahead = 1 }, 1 << 20);
        x.store.disk = &x.disk;
    }
    fn deinit(x: *Rig) void {
        x.store.disk = null;
        for (x.store.entries.items) |e| e.borrowers = 0;
        x.store.deinit();
        for (x.disk.states.items) |state| a.free(state.tokens);
        x.disk.states.deinit(a);
    }
    fn add(x: *Rig, at: u32, cost: u64) !void {
        const tokens = try a.dupe(u32, x.prompt[0 .. @as(usize, at) + 1]);
        errdefer a.free(tokens);
        try x.disk.states.append(a, .{ .name = @splat(0), .at = at, .tokens = tokens, .spans = &.{}, .starts = &.{}, .own = cost, .rows = 0, .used = 0, .shared = false });
    }
    fn status(x: *Rig) rows.read.Resume {
        return rows.read.resumable(&x.store, &x.prompt, &.{}, &.{});
    }
    fn bytes(x: *Rig, at: u32) u64 {
        return x.store.family.vtable.bytes(x.store.family.ptr, at);
    }
    fn hold(x: *Rig, at: u32) !*pc.Entry {
        x.store.disk = null;
        defer x.store.disk = &x.disk;
        x.family.at = at;
        try t.expect(x.store.keep(&x.prompt, at, null, &.{}, &.{}));
        return x.store.entries.items[x.store.entries.items.len - 1];
    }
};
test "restore selection: loose tight and reduced budgets choose feasible prefixes only" {
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    try x.add(10, 20);
    try x.add(30, 1000);
    x.disk.prefill_rate = 0;
    try t.expectEqual(@as(u32, 30), x.status().disk);
    x.store.budget = x.bytes(10);
    try t.expectEqual(@as(u32, 10), x.status().disk);
    try t.expect(x.status().from == .disk);
    x.store.budget = x.bytes(10) - 1;
    try t.expect(x.status().from == .none and x.status().disk == 0);
    try t.expectEqual(@as(u64, 0), x.store.counts.evicted);
    try t.expectEqual(@as(u64, 0), x.disk.counts.reads);
    x.store.disk = null;
    try t.expect(x.status().from == .none);
}

test "restore admission uses persistent blank size before allocating a disk snapshot" {
    const FullBlank = struct {
        fn bytes(ptr: *anyopaque, at: u32) u64 {
            const family: *fake.Fake = @ptrCast(@alignCast(ptr));
            return family.snapshots().vtable.bytes(ptr, at) + 1;
        }
    };
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    try x.add(30, 20);
    var disk_image = x.disk.img.*;
    disk_image.blank_bytes = FullBlank.bytes;
    x.disk.img = &disk_image;

    const ram_bytes = x.bytes(30);
    try t.expectEqual(ram_bytes + 1, x.disk.blankBytes(30));
    x.store.budget = ram_bytes; // fits the RAM save estimate, not the full persistent restore image
    try t.expect(rows.read.recall(&x.store, &x.prompt, @intCast(x.prompt.len), &.{}, &.{}, null) == null);
    try t.expectEqual(@as(usize, 0), x.family.blanks);
    try t.expectEqual(@as(u64, 0), x.disk.counts.reads);
    try t.expectEqual(@as(u64, 0), x.disk.counts.failed);
}
test "restore selection: the greatest saved time beats the longest or cheapest file" {
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    try x.add(8, 70);
    try x.add(10, 20);
    try x.add(20, 150);
    try x.add(30, 400);
    const status = x.status();
    try t.expect(status.from == .disk and status.disk == 10 and status.disk_bytes == 20);
    try t.expectApproxEqAbs(@as(f64, 0.56), status.seconds, 1e-12);
    _ = try x.hold(15);
    const cached = x.status();
    try t.expect(cached.from == .ram and cached.ram == 15);
    try t.expectApproxEqAbs(@as(f64, 0.49), cached.seconds, 1e-12);
}
test "restore selection: equal savings and unknown rates preserve deterministic longest feasible ties" {
    for ([_]bool{ false, true }) |reverse| {
        var x: Rig = .{};
        x.init();
        defer x.deinit();
        x.disk.prefill_rate = 64;
        x.disk.read_rate = 128;
        try x.add(if (reverse) 16 else 8, if (reverse) 31 else 15);
        try x.add(if (reverse) 8 else 16, if (reverse) 15 else 31);
        try t.expectEqual(@as(u32, 16), x.status().disk);
        for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64) }) |rate| {
            x.disk.prefill_rate = rate;
            try t.expect(x.status().from == .disk and x.status().disk == 16);
            try t.expect(std.math.isFinite(x.status().seconds));
            x.disk.prefill_rate = 64;
            x.disk.read_rate = rate;
            try t.expect(x.status().from == .disk and x.status().disk == 16);
            try t.expect(std.math.isFinite(x.status().seconds));
            x.disk.read_rate = 128;
        }
    }
}

test "restore selection skips disk snapshots without drafter state and keeps the nearest eligible one" {
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    const Eligible = struct {
        fn draftable(_: *anyopaque, at: u32) bool {
            return at != 24;
        }
        fn representationAware(_: *anyopaque) bool {
            return true;
        }
    };
    var vtable = x.store.family.vtable.*;
    vtable.disk_draftable = Eligible.draftable;
    vtable.representation_aware = Eligible.representationAware;
    x.store.family.vtable = &vtable;
    x.store.draft_query = true;
    x.disk.prefill_rate = 0;
    try x.add(16, 10);
    try x.add(24, 10); // target-only, although it is the longest prefix
    try t.expectEqual(@as(u32, 16), x.status().disk);
    x.store.draft_query = false;
    try t.expectEqual(@as(u32, 24), x.status().disk);
    const explicit_draft = select.chooseFor(&x.store, &x.prompt, &.{}, &.{}, null, true);
    try t.expectEqual(@as(u32, 16), x.disk.states.items[explicit_draft.disk.?].at);
    const explicit_plain = select.chooseFor(&x.store, &x.prompt, &.{}, &.{}, null, false);
    try t.expectEqual(@as(u32, 24), x.disk.states.items[explicit_plain.disk.?].at);
}

test "restore selection: protected bytes and slots leave borrowers and fallback untouched" {
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    try x.add(10, 20);
    const one = try x.hold(5);
    const two = try x.hold(6);
    one.borrowers = 1;
    two.borrowers = 1;
    const held = x.store.held;
    x.store.budget = held + x.bytes(10) - 1;
    try t.expect(x.status().from == .ram and x.status().ram == 6);
    for ([_]usize{ 0, 2, 10 }) |slots| {
        x.store.most = slots;
        try t.expect(x.status().from == .ram);
        try t.expectEqual(held, x.store.held);
        try t.expectEqual(@as(u32, 1), one.borrowers);
        try t.expectEqual(@as(u32, 1), two.borrowers);
        try t.expectEqual(@as(u64, 0), x.store.counts.evicted);
    }
    x.store.budget += 1;
    x.store.most = 3;
    try t.expect(x.status().from == .disk and x.status().disk == 10);
    x.store.most = 2;
    try t.expect(x.status().from == .ram);
}
test "restore selection: lookahead roles and planned chunk boundaries remain compatible" {
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    try x.add(10, 1);
    x.prompt[10] += 1;
    try t.expect(x.status().from == .none);
    x.prompt[10] -= 1;
    try t.expect(x.status().from == .disk);
    var spans = [_][2]u32{.{ 2, 10 }};
    x.disk.states.items[0].spans = &spans;
    try t.expect(x.status().from == .none);
    const requested = [_][2]u32{.{ 2, 15 }};
    try t.expect(rows.read.resumable(&x.store, &x.prompt, &.{}, &requested).from == .disk);
    x.disk.keying.planned = true;
    var starts = [_]u32{ 3, 8 };
    x.disk.states.items[0].starts = &starts;
    try t.expect(rows.read.resumable(&x.store, &x.prompt, &.{ 3, 8, 10, 20 }, &requested).from == .disk);
    try t.expect(rows.read.resumable(&x.store, &x.prompt, &.{ 3, 7, 10, 20 }, &requested).from == .none);
    try t.expect(rows.read.resumable(&x.store, &x.prompt, &.{ 3, 8, 11, 20 }, &requested).from == .none);
}
test "restore selection: a spare-only pool (a spare-only family's shared pages) counts other unborrowed entries as reclaimable" {
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    var table = x.store.family.vtable.*;
    table.spare = struct {
        fn none(_: *anyopaque) u64 {
            return 0;
        }
    }.none;
    table.trim = null;
    table.reuses = null;
    x.store.family.vtable = &table;
    try x.add(30, 20);
    // another conversation's state (its tokens no prefix of this prompt): its pages are its own
    var other: [64]u32 = undefined;
    for (&other, 0..) |*token, i| token.* = @intCast(9001 + i * 3);
    x.family.prompt = &other;
    x.store.disk = null;
    x.family.at = 5;
    try t.expect(x.store.keep(&other, 5, null, &.{}, &.{}));
    x.store.disk = &x.disk;
    x.family.prompt = &x.prompt;
    const unrelated = x.store.entries.items[x.store.entries.items.len - 1];
    _ = try x.hold(6); // the RAM prefix the request resumes (protected)
    // room for the disk state only once the unrelated entry goes
    x.store.budget = x.store.held - unrelated.bytes + x.bytes(30);
    try t.expect(x.status().from == .disk and x.status().disk == 30);
    try t.expectEqual(@as(u64, 0), x.store.counts.evicted); // planning evicts nothing
    // borrowed, it cannot go: the RAM prefix stays the choice
    unrelated.borrowers = 1;
    try t.expect(x.status().from == .ram);
}

test "restore selection: a spare-only pool does not count an ancestor of a protected entry (its pages would only turn spare)" {
    var x: Rig = .{};
    x.init();
    defer x.deinit();
    var table = x.store.family.vtable.*;
    table.spare = struct {
        fn none(_: *anyopaque) u64 {
            return 0;
        }
    }.none;
    table.trim = null;
    table.reuses = null;
    x.store.family.vtable = &table;
    try x.add(30, 20);
    const ancestor = try x.hold(5); // the same conversation's older state: the protected one maps its pages
    _ = try x.hold(6); // the RAM prefix the request resumes (protected)
    x.store.budget = x.store.held - ancestor.bytes + x.bytes(30);
    try t.expect(x.status().from == .ram);
    // with trim (a pool that frees what eviction releases), the same entry counts
    table.trim = struct {
        fn keep(_: *anyopaque, _: u64) void {}
    }.keep;
    try t.expect(x.status().from == .disk and x.status().disk == 30);
}
