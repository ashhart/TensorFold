//! Copy-row pricing, copy trust and shared-round tree truncation tests for windows.zig.
const std = @import("std");
const windows = @import("windows.zig");
const Plan = windows.Plan;
const plan = windows.plan;
const planChances = windows.planChances;
const nodeChances = windows.nodeChances;
const copyRate = windows.copyRate;
const observeCopy = windows.observeCopy;
const short_rate = windows.short_rate;
const trustedCopy = windows.trustedCopy;
const long_match = windows.long_match;
const early_reply = windows.early_reply;
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;

test "copy rows: each priced at its parent's chance times the stream's copy rate, which follows its copies" {
    const a = std.testing.allocator;
    var cfg = try @import("config.zig").Config.init(a, .{ .exact_width = 64, .drafts = 15, .batch_rows = 128 }, 64, 15);
    defer cfg.deinit(a);
    var target: @import("fake.zig").Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var s = try Stream.init(a, .{ .id = "copy", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer s.deinit(a);
    // two drafts, then a copy of two rows from the second draft (row parents -1, 0, 1, 2)
    const parents = [_]i32{ -1, 0, 1, 2 };
    const ids = [_]u32{ 5, 6, 7, 8 };
    const p: Plan = .{ .stream = &s, .position = 2, .kind = .head, .tokens = &ids, .parents = &parents, .branch_from = 3, .context_copy = true };
    const drafts = try nodeChances(&e, &s, 2);
    const out = try planChances(&e, p, 4);
    const rate = copyRate(&e, &s, true);
    try std.testing.expectApproxEqAbs(cfg.copy_rate, rate, 1e-12);
    try std.testing.expectApproxEqAbs(drafts[1], out[1], 1e-12);
    try std.testing.expectApproxEqAbs(rate * drafts[1], out[2], 1e-12);
    try std.testing.expectApproxEqAbs(rate * rate * drafts[1], out[3], 1e-12);
    // copies that land whole raise the rate toward 1; copies that break lower it below the prior
    for (0..30) |_| observeCopy(&e, &s, true, 12, 12);
    try std.testing.expect(copyRate(&e, &s, true) > 0.99);
    for (0..80) |_| observeCopy(&e, &s, true, 1, 12); // one row landed, then a miss: toward 1 / (1 + 1)
    try std.testing.expect(copyRate(&e, &s, true) < 0.55);
    // an untrusted copy starts from short_rate; trusted copies teach both histories, untrusted ones only their own
    var fresh = try Stream.init(a, .{ .id = "short", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer fresh.deinit(a);
    const short: Plan = .{ .stream = &fresh, .position = 2, .kind = .head, .tokens = &ids, .parents = &parents, .branch_from = 3, .context_copy = true, .copy_trusted = false };
    try std.testing.expectApproxEqAbs(short_rate * drafts[1], (try planChances(&e, short, 4))[2], 1e-12);
    for (0..3) |_| observeCopy(&e, &fresh, true, 12, 12);
    try std.testing.expect(copyRate(&e, &fresh, false) > 0.6);
    for (0..60) |_| observeCopy(&e, &fresh, false, 0, 12);
    try std.testing.expect(copyRate(&e, &fresh, false) < 0.1 and copyRate(&e, &fresh, true) > 0.95);
    // a window without a copy keeps the head's own chances
    const plain: Plan = .{ .stream = &s, .position = 2, .kind = .head, .tokens = ids[0..2] };
    try std.testing.expectEqualSlices(f64, try nodeChances(&e, &s, 2), try planChances(&e, plain, 2));
}

test "a copy is trusted after a long match, or out of the prompt early in the reply" {
    const a = std.testing.allocator;
    var look = try @import("proposer.zig").SuffixLookup.init(a, .{});
    defer look.deinit();
    var s = try Stream.init(a, .{ .id = "trust", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 128 });
    defer s.deinit(a);
    s.proposer = look.proposer();
    look.last_match = long_match;
    look.last_end = 9;
    try std.testing.expect(trustedCopy(&s));
    look.last_match = long_match - 1;
    try std.testing.expect(!trustedCopy(&s)); // a short match out of the reply
    look.last_end = 2;
    try std.testing.expect(trustedCopy(&s)); // out of the prompt, the reply not begun
    for (0..early_reply) |_| try s.context.append(a, 7);
    try std.testing.expect(!trustedCopy(&s)); // out of the prompt, past the reply's first tokens
}

test "a queued tree keeps its leading chain in a shared round, and stays whole for a lone stream" {
    const a = std.testing.allocator;
    var cfg = try @import("config.zig").Config.init(a, .{ .exact_width = 64, .drafts = 15, .batch_rows = 128 }, 64, 15);
    defer cfg.deinit(a);
    var target: @import("fake.zig").Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: @import("fake.zig").FixedClock = .{};
    var e = Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var s = try Stream.init(a, .{ .id = "tree", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer s.deinit(a);
    // a tree: rows 0-1 a chain, row 2 a branch off the root, row 3 a branch off row 1
    const toks = [_]u32{ 5, 6, 7, 8 };
    const tree = [_]i32{ -1, 0, -1, 1 };
    e.alone = false;
    s.next = .{ .count = 4, .tokens = try e.gpa.dupe(u32, &toks), .parents = try e.gpa.dupe(i32, &tree) };
    const shared = try plan(&e, &s, null);
    try std.testing.expect(shared.kind == .head);
    try std.testing.expect(shared.parents == null);
    try std.testing.expectEqualSlices(u32, toks[0..2], shared.tokens);
    // the same tree held by a lone stream keeps its branches
    e.alone = true;
    s.next = .{ .count = 4, .tokens = try e.gpa.dupe(u32, &toks), .parents = try e.gpa.dupe(i32, &tree) };
    const lone = try plan(&e, &s, null);
    try std.testing.expectEqualSlices(i32, &tree, lone.parents.?);
    try std.testing.expectEqualSlices(u32, &toks, lone.tokens);
}
