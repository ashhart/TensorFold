//! Host tests for the serving host's in-flight prefix ledger over prefix_tree_cow.
const std = @import("std");
const ledger_mod = @import("prefix_tree_ledger.zig");

const t = std.testing;

const digest: [32]u8 = blk: {
    var d: [32]u8 = undefined;
    for (&d, 0..) |*b, i| b.* = @intCast(i);
    break :blk d;
};

fn ledger(pages: u32, block_tokens: u32) ledger_mod.Ledger {
    return .{ .config = .{ .total_pages = pages, .block_tokens = block_tokens }, .model_digest = digest };
}

fn tokens(gpa: std.mem.Allocator, seed: u32, len: usize) ![]u32 {
    const out = try gpa.alloc(u32, len);
    for (out, 0..) |*tok, i| tok.* = seed +% @as(u32, @intCast(i)) *% 2654435761;
    return out;
}

test "ledger: a waiter's attach pins the leader's shared prefix blocks" {
    const gpa = t.allocator;
    var l = ledger(64, 4);
    defer l.deinit();

    const prompt = try tokens(gpa, 7, 16);
    defer gpa.free(prompt);
    const salt = ledger_mod.tenantId(42);

    l.openFill(gpa, 1, &salt, prompt);
    const s0 = l.stats().?;
    try t.expectEqual(@as(usize, 1), s0.sequences);
    try t.expectEqual(@as(u32, 4), s0.pinned_pages);

    const match = (l.attachWaiter(gpa, 2, &salt, prompt)).?;
    try t.expectEqual(@as(usize, 16), match.matched_tokens);
    try t.expectEqual(@as(usize, 4), l.sharedBlocks(1, 2));

    const s1 = l.stats().?;
    try t.expectEqual(@as(u32, 4), s1.pinned_pages); // same pages, not copies
    try t.expectEqual(@as(usize, 2), s1.sequences);
}

test "ledger: diverging prompts share only their prefix blocks" {
    const gpa = t.allocator;
    var l = ledger(64, 4);
    defer l.deinit();

    var a = try tokens(gpa, 11, 16);
    defer gpa.free(a);
    const salt = ledger_mod.tenantId(null);

    l.openFill(gpa, 10, &salt, a);
    a[8] = 999_999; // waiter diverges at block 2
    const match = (l.attachWaiter(gpa, 11, &salt, a)).?;
    try t.expectEqual(@as(usize, 8), match.matched_tokens);
    try t.expectEqual(@as(usize, 2), l.sharedBlocks(10, 11));
}

test "ledger: a promoted waiter commits the fill's blocks past its pinned prefix" {
    const gpa = t.allocator;
    var l = ledger(64, 4);
    defer l.deinit();

    const leader = try tokens(gpa, 7, 16);
    defer gpa.free(leader);
    const fill = try gpa.dupe(u32, leader);
    defer gpa.free(fill);
    fill[8] ^= 0xffff; // the waiter's prompt shares the first eight tokens, diverges inside block 2
    const salt = ledger_mod.tenantId(42);

    l.openFill(gpa, 1, &salt, leader);
    const match = (l.attachWaiter(gpa, 2, &salt, fill)).?;
    try t.expectEqual(@as(usize, 8), match.matched_tokens);

    l.openFill(gpa, 2, &salt, fill); // promoted: keeps the pinned prefix, commits the blocks past it
    const next = (l.attachWaiter(gpa, 3, &salt, fill)).?;
    try t.expectEqual(@as(usize, 16), next.matched_tokens);
    try t.expectEqual(@as(usize, 4), l.sharedBlocks(2, 3));
    try t.expectEqual(@as(usize, 2), l.sharedBlocks(1, 2));
}

test "ledger: a promoted waiter's empty sequence commits the fill's whole prompt" {
    const gpa = t.allocator;
    var l = ledger(64, 4);
    defer l.deinit();

    const leader = try tokens(gpa, 7, 16);
    defer gpa.free(leader);
    const other = try tokens(gpa, 29, 16); // shares no block with the leader
    defer gpa.free(other);
    const salt = ledger_mod.tenantId(42);

    l.openFill(gpa, 1, &salt, leader);
    const match = (l.attachWaiter(gpa, 2, &salt, other)).?;
    try t.expectEqual(@as(usize, 0), match.matched_tokens);

    l.openFill(gpa, 2, &salt, other);
    const next = (l.attachWaiter(gpa, 3, &salt, other)).?;
    try t.expectEqual(@as(usize, 16), next.matched_tokens);
    try t.expectEqual(@as(usize, 4), l.sharedBlocks(2, 3));
}

test "ledger: salt scopes isolate tenants" {
    const gpa = t.allocator;
    var l = ledger(64, 4);
    defer l.deinit();

    const prompt = try tokens(gpa, 3, 8);
    defer gpa.free(prompt);
    const a = ledger_mod.tenantId(100);
    const b = ledger_mod.tenantId(200);

    l.openFill(gpa, 20, &a, prompt);
    const match = (l.attachWaiter(gpa, 21, &b, prompt)).?;
    try t.expectEqual(@as(usize, 0), match.matched_tokens);
    try t.expectEqual(@as(usize, 0), l.sharedBlocks(20, 21));
}

test "ledger: an unsalted fill and a zero-salt waiter stay in separate tenants" {
    const gpa = t.allocator;
    var l = ledger(64, 4);
    defer l.deinit();

    const prompt = try tokens(gpa, 3, 8);
    defer gpa.free(prompt);
    const unsalted = ledger_mod.tenantId(null);
    const zero = ledger_mod.tenantId(0);

    l.openFill(gpa, 20, &unsalted, prompt);
    const match = (l.attachWaiter(gpa, 21, &zero, prompt)).?;
    try t.expectEqual(@as(usize, 0), match.matched_tokens);
    try t.expectEqual(@as(usize, 0), l.sharedBlocks(20, 21));
}

test "ledger: closing a sequence releases its pages to the evictable pool" {
    const gpa = t.allocator;
    var l = ledger(64, 4);
    defer l.deinit();

    const prompt = try tokens(gpa, 5, 8);
    defer gpa.free(prompt);
    const salt = ledger_mod.tenantId(7);

    l.openFill(gpa, 30, &salt, prompt);
    _ = (l.attachWaiter(gpa, 31, &salt, prompt)).?;
    l.close(31);
    l.close(30);

    try t.expectEqual(@as(?ledger_mod.Stats, null), l.stats());
    try t.expect(!l.live());
}

test "ledger: pool exhaustion leaves the fill untracked rather than failing" {
    const gpa = t.allocator;
    var l = ledger(4, 4); // four pages, no room for anything else
    defer l.deinit();

    const prompt = try tokens(gpa, 9, 16);
    defer gpa.free(prompt);
    const salt = ledger_mod.tenantId(1);

    l.openFill(gpa, 40, &salt, prompt); // consumes all four pages
    const other = try tokens(gpa, 13, 16);
    defer gpa.free(other);
    l.openFill(gpa, 41, &salt, other); // evicts 40's leaves or gives up: never fails
    try t.expect(l.stats() != null);
}

test "ledger: tenantId maps the unsalted scope and each salt" {
    const zero = ledger_mod.tenantId(null);
    try t.expect(std.mem.allEqual(u8, &zero, 0));
    const a = ledger_mod.tenantId(77);
    const b = ledger_mod.tenantId(78);
    try t.expect(!std.mem.eql(u8, &a, &b));
    try t.expect(!std.mem.eql(u8, &a, &zero));
    const salted_zero = ledger_mod.tenantId(0); // an explicit salt is a tenant of its own
    try t.expect(!std.mem.eql(u8, &salted_zero, &zero));
}
