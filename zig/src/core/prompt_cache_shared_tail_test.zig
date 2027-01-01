//! Multi-session shared system-prompt protection and trailing-edit prefix reuse regressions.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const decay = @import("prompt_cache_decay.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const fresh = @import("prompt_cache_test.zig").fresh;
const radix_tree = @import("prompt_radix_tree.zig");
const radix_evict = @import("prompt_radix_evict.zig");
const t = std.testing;
const gpa = t.allocator;

fn makeSeq(comptime n: usize, start: u32) [n]u32 {
    var out: [n]u32 = undefined;
    for (&out, 0..) |*v, i| v.* = start + @as(u32, @intCast(i));
    return out;
}

test "shared prefix: concurrent conversations never overwrite or evict shared system prompt ahead of unshared leaves" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 6 }, 1 << 20);
    s.most = 4; // fits shared system prompt + active conversation endpoints
    defer s.deinit();

    const sys = makeSeq(16, 100);
    const conv_a1 = sys ++ makeSeq(12, 1000);
    const conv_b1 = sys ++ makeSeq(12, 2000);
    const conv_a2 = conv_a1 ++ makeSeq(8, 1100);
    const conv_b2 = conv_b1 ++ makeSeq(8, 2100);
    const conv_c1 = sys ++ makeSeq(12, 3000);
    const other1 = makeSeq(24, 9000);
    const other2 = makeSeq(24, 9500);
    const shared = [_]u32{15};

    // Conv A cold-prefills and keeps shared system cut (at=15) and Conv A turn 1 (at=24).
    const pa1 = try s.begin(a, &conv_a1, 24, &shared, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 0), pa1.from);
    try t.expectEqual(fresh(&conv_a1), f.pass(&s, &conv_a1, pa1));

    // Concurrent borrow: Conv B and Conv C both borrow the shared system prompt at the same time.
    const lb1 = try s.lookup(a, &conv_b1, 24, &shared, &.{}, &.{});
    const lc1 = try s.lookup(a, &conv_c1, 24, &shared, &.{}, &.{});
    const sys_entry = lb1.entry.?;
    try t.expect(sys_entry == lc1.entry.?);
    try t.expectEqual(@as(u32, 15), sys_entry.at);
    try t.expect(sys_entry.shared);
    try t.expectEqual(@as(u32, 2), sys_entry.borrowers);

    // While borrowed, unrelated pressure cannot evict the shared system prompt.
    try t.expect(s.victimBut(null, &other1, @intCast(other1.len)) != std.mem.indexOfScalar(*pc.Entry, s.entries.items, sys_entry));
    s.release(lc1.entry.?);
    try s.family.vtable.restore(s.family.ptr, null, sys_entry.saved);
    s.resumed(lb1.entry.?, &conv_b1, true);
    try t.expectEqual(fresh(&conv_b1), f.pass(&s, &conv_b1, .{ .from = 15, .marks = lb1.marks }));
    try t.expectEqual(@as(u32, 0), sys_entry.borrowers);

    // Both A and B advance to Turn 2, bumping their own endpoints' timestamps strictly past sys_entry.used.
    const pa2 = try s.begin(a, &conv_a2, 32, &shared, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 24), pa2.from);
    try t.expectEqual(fresh(&conv_a2), f.pass(&s, &conv_a2, pa2));
    const pb2 = try s.begin(a, &conv_b2, 32, &shared, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 24), pb2.from);
    try t.expectEqual(fresh(&conv_b2), f.pass(&s, &conv_b2, pb2));

    // Fill the store with unrelated prompts: sys_entry has the oldest `used`, yet must outlive unshared leaves.
    const po1 = try s.begin(a, &other1, 20, &.{}, &.{}, null, &.{});
    try t.expectEqual(fresh(&other1), f.pass(&s, &other1, po1));
    const po2 = try s.begin(a, &other2, 20, &.{}, &.{}, null, &.{});
    try t.expectEqual(fresh(&other2), f.pass(&s, &other2, po2));
    try t.expectEqual(@as(usize, 4), s.entries.items.len);
    const sys_after = s.find(&conv_c1, &.{}, &.{}).?;
    try t.expectEqual(@as(u32, 15), sys_after.at);
    try t.expect(sys_after.shared);

    // Conv C still resumes cleanly from the protected shared system prompt with bit-exact output.
    const pc1 = try s.begin(a, &conv_c1, 24, &shared, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 15), pc1.from);
    try t.expectEqual(fresh(&conv_c1), f.pass(&s, &conv_c1, pc1));
    try t.expectEqual(s.entries.items.len, f.live);
}

test "shared prefix: resuming an existing entry that matches a declared shared cut promotes shared protection" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 4 }, 1 << 20);
    s.most = 2;
    defer s.deinit();

    const sys = makeSeq(16, 200);
    const conv_a = sys ++ makeSeq(4, 1200);
    const conv_b = sys ++ makeSeq(12, 2200);
    const other = makeSeq(20, 8200);

    // Conv A saves at=15 without declaring `shared`.
    const pa = try s.begin(a, &conv_a, 15, &.{}, &.{}, null, &.{});
    try t.expectEqual(fresh(&conv_a), f.pass(&s, &conv_a, pa));
    try t.expect(!s.entries.items[0].shared);

    // Conv B resumes at=15 while declaring `shared = &.{15}` -> promoted to shared.
    const pb = try s.begin(a, &conv_b, 24, &.{15}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 15), pb.from);
    try t.expectEqual(fresh(&conv_b), f.pass(&s, &conv_b, pb));
    const sys_e = s.find(&conv_a, &.{}, &.{}).?;
    try t.expect(sys_e.shared);

    // An unrelated prompt must evict Conv B's unshared endpoint (at=24), not the promoted shared prefix (at=15).
    const po = try s.begin(a, &other, 18, &.{}, &.{}, null, &.{});
    try t.expectEqual(fresh(&other), f.pass(&s, &other, po));
    try t.expectEqual(@as(u32, 15), s.find(&conv_a, &.{}, &.{}).?.at);
}

test "tail edit: editing only the conversation tail hits exact longest checkpoint strictly before edit" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 4, .fork = true }, 1 << 20);
    s.most = 3; // fits system (15) + turn1 branch (28) + active tail
    defer s.deinit();

    const sys = makeSeq(16, 10);
    const turn1 = sys ++ makeSeq(13, 500); // len=29: at=28 with lookahead=1 keys exact 0..28
    const turn2_orig = turn1 ++ makeSeq(16, 1500);
    const turn2_edit1 = turn1 ++ makeSeq(16, 2500);
    const turn2_edit2 = turn1 ++ makeSeq(16, 3500);
    const early_edit = sys ++ makeSeq(24, 4500);

    // Turn 1 keeps shared system (at=15) and turn-1 end (at=28).
    const p1 = try s.begin(a, &turn1, 28, &.{15}, &.{}, null, &.{});
    try t.expectEqual(fresh(&turn1), f.pass(&s, &turn1, p1));

    // Turn 2 extends turn-1 end to at=42.
    const p2 = try s.begin(a, &turn2_orig, 42, &.{15}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 28), p2.from);
    try t.expectEqual(fresh(&turn2_orig), f.pass(&s, &turn2_orig, p2));
    try t.expectEqual(@as(usize, 3), s.entries.items.len);

    // Tail edit #1 diverges at 29 -> hits exact longest checkpoint strictly before edit (at=28).
    const pe1 = try s.begin(a, &turn2_edit1, 42, &.{15}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 28), pe1.from);
    try t.expectEqual(fresh(&turn2_edit1), f.pass(&s, &turn2_edit1, pe1));

    // Both system (at=15) and turn-1 prefix (at=28) survive; stale pre-edit tail (turn2_orig) was evicted instead.
    try t.expectEqual(@as(u32, 28), s.find(&turn2_edit2, &.{}, &.{}).?.at);
    try t.expectEqual(@as(u32, 28), s.find(&turn2_orig, &.{}, &.{}).?.at);

    // Tail edit #2: still hits exact at=28 with bit-exact output.
    const pe2 = try s.begin(a, &turn2_edit2, 42, &.{15}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 28), pe2.from);
    try t.expectEqual(fresh(&turn2_edit2), f.pass(&s, &turn2_edit2, pe2));

    // Earlier edit right after system prompt (index 16) falls back cleanly to exact system checkpoint (at=15).
    const pearly = try s.begin(a, &early_edit, 36, &.{15}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 15), pearly.from);
    try t.expectEqual(fresh(&early_edit), f.pass(&s, &early_edit, pearly));
}

test "shared prefix: default main and radix eviction protect shared cuts while decayed_resume stays frozen" {
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 20);
    defer s.deinit();

    const sys = makeSeq(16, 300);
    const leaf = makeSeq(16, 700);
    _ = f.pass(&s, &sys, .{});
    f.at = 12;
    try t.expect(s.keep(&sys, 12, null, &.{}, &.{}));
    s.entries.items[0].shared = true;
    _ = f.pass(&s, &leaf, .{});
    f.at = 12;
    try t.expect(s.keep(&leaf, 12, null, &.{}, &.{}));
    // Even with a newer unshared leaf, default main eviction spares the shared cut ahead of the unshared leaf.
    s.entries.items[1].resume_credit = 2;
    s.entries.items[1].used = s.clock + 10;
    const main_victim = s.victimBut(null, &.{}, 0).?;
    try t.expectEqual(@as(usize, 1), main_victim);
    try t.expect(!s.entries.items[main_victim].shared);

    // Opt-in decayed_resume keeps its frozen cohort-aging order so stale cohorts can still rotate out.
    s.eviction = .decayed_resume;
    try t.expectEqual(@as(usize, 0), decay.victim(&s, null, &.{}, 0, false, main_victim));
    s.eviction = .main;

    // When all entries are shared, fallback still evicts the oldest shared entry cleanly (no deadlock).
    s.entries.items[1].shared = true;
    try t.expectEqual(@as(usize, 0), s.victimBut(null, &.{}, 0).?);

    // Paged radix eviction (`prompt_radix_evict.victim`) also protects shared cuts over unshared hit leaves.
    var shared_toks = [_]u32{ 1, 2, 3, 4 };
    var leaf_toks = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12 };
    var root_node: radix_tree.Node = .{ .parent = null, .end = 0, .tokens = &.{}, .pages = &.{} };
    var shared_node: radix_tree.Node = .{ .parent = &root_node, .end = 4, .tokens = &shared_toks, .pages = &.{}, .entry = .{ .saved = null, .bytes = 1, .born = 4, .used = 1, .hit = true, .shared = true, .last = &.{} } };
    var leaf_node: radix_tree.Node = .{ .parent = &root_node, .end = 8, .tokens = &leaf_toks, .pages = &.{}, .entry = .{ .saved = null, .bytes = 1, .born = 8, .used = 50, .hit = true, .shared = false, .last = &.{} } };
    try root_node.kids.append(gpa, &shared_node);
    defer root_node.kids.deinit(gpa);
    try root_node.kids.append(gpa, &leaf_node);
    const tree: radix_tree.Tree = .{ .gpa = gpa, .pages = undefined, .family = undefined, .root = &root_node, .page = 4, .ahead = 0, .per = 1 };
    const picked = radix_evict.victim(&tree, .{ .tokens = &.{}, .images = &.{} }, null).?;
    try t.expect(picked.node == &leaf_node);
}
