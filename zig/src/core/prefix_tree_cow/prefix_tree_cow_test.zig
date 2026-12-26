const std = @import("std");
const root = @import("root.zig");
const block_hash = root.block_hash;
const page_tree = root.page_tree;

const MODEL_DIGEST = "tfq-model-rev-2026-12-19";

fn makeBlockTokens(block_idx: u32, salt: u32) [4]u32 {
    return .{
        1000 + block_idx * 16 + salt,
        1001 + block_idx * 16 + salt,
        1002 + block_idx * 16 + salt,
        1003 + block_idx * 16 + salt,
    };
}

test "block_hash enforces domain separation, tenant binding, and parent chaining without aliasing" {
    const toks = [_]u32{ 10, 20, 30, 40 };

    const d_a = try block_hash.computeBlockDigest(null, "tenant-alpha", "model-x", 4, &toks);
    const d_b = try block_hash.computeBlockDigest(null, "tenant-beta", "model-x", 4, &toks);
    try std.testing.expect(!std.mem.eql(u8, &d_a, &d_b));

    const alias_1 = try block_hash.computeBlockDigest(null, "ab", "cd", 4, &toks);
    const alias_2 = try block_hash.computeBlockDigest(null, "a", "bcd", 4, &toks);
    try std.testing.expect(!std.mem.eql(u8, &alias_1, &alias_2));

    const zero_parent: block_hash.BlockDigest = @splat(0);
    const root_key = try block_hash.computeBlockDigest(null, "t1", "m1", 4, &toks);
    const child_of_zero = try block_hash.computeBlockDigest(zero_parent, "t1", "m1", 4, &toks);
    try std.testing.expect(!std.mem.eql(u8, &root_key, &child_of_zero));

    const child_1 = try block_hash.computeBlockDigest(d_a, "tenant-alpha", "model-x", 4, &toks);
    const child_2 = try block_hash.computeBlockDigest(d_b, "tenant-alpha", "model-x", 4, &toks);
    try std.testing.expect(!std.mem.eql(u8, &child_1, &child_2));

    try std.testing.expectError(
        error.EmptyTenantId,
        block_hash.computeBlockDigest(null, "", "m", 4, &toks),
    );
    try std.testing.expectError(
        error.EmptyModelDigest,
        block_hash.computeBlockDigest(null, "t", "", 4, &toks),
    );
    try std.testing.expectError(
        error.InvalidBlockSize,
        block_hash.computeBlockDigest(null, "t", "m", 0, &toks),
    );
    try std.testing.expectError(
        error.InvalidBlockLength,
        block_hash.computeBlockDigest(null, "t", "m", 4, &.{ 10, 20, 30 }),
    );
}

test "8 concurrent agents sharing a 16-block prefix achieve 87.5% physical page savings and exact CoW isolation" {
    const alloc = std.testing.allocator;
    var tree = try page_tree.PrefixTreeCow.init(alloc, .{
        .total_pages = 64,
        .block_size = 4,
        .model_digest = MODEL_DIGEST,
    });
    defer tree.deinit();
    try std.testing.expect(tree.verifyInvariants());

    var prompt_tokens: [16 * 4]u32 = undefined;
    for (0..16) |blk| {
        const b = makeBlockTokens(@intCast(blk), 0);
        @memcpy(prompt_tokens[blk * 4 .. (blk + 1) * 4], &b);
    }

    try tree.createSequence(1, "org-coding");
    for (0..16) |blk| {
        const res = try tree.commitBlock(1, prompt_tokens[blk * 4 .. (blk + 1) * 4]);
        try std.testing.expect(!res.deduplicated);
    }
    try std.testing.expect(tree.verifyInvariants());

    var matched_pages: [16]page_tree.PageId = undefined;
    const probe = try tree.matchPrefix("org-coding", &prompt_tokens, &matched_pages);
    try std.testing.expectEqual(@as(usize, 16), probe.matched_blocks);
    try std.testing.expectEqual(@as(usize, 64), probe.matched_tokens);
    try std.testing.expectEqualSlices(page_tree.PageId, tree.sequencePages(1).?, &matched_pages);

    for (2..9) |agent_u| {
        const agent_id: u64 = @intCast(agent_u);
        if (agent_u <= 5) {
            try tree.forkSequence(1, agent_id);
        } else {
            try tree.createSequence(agent_id, "org-coding");
            const attached = try tree.attachPrefix(agent_id, &prompt_tokens);
            try std.testing.expectEqual(@as(usize, 16), attached.matched_blocks);
            try std.testing.expectEqual(@as(usize, 64), attached.matched_tokens);
        }
    }
    try std.testing.expect(tree.verifyInvariants());

    const shared_stats = tree.stats();
    try std.testing.expectEqual(@as(u32, 16), shared_stats.pinned_pages);
    try std.testing.expectEqual(@as(u32, 48), shared_stats.free_pages);
    try std.testing.expectEqual(@as(u32, 0), shared_stats.evictable_pages);
    for (tree.sequencePages(1).?) |pid| {
        try std.testing.expectEqual(@as(?u32, 8), tree.pageRefcount(pid));
    }

    const orig_last_page = tree.sequencePages(1).?[15];
    const orig_last_tokens = makeBlockTokens(15, 0);

    for (1..9) |agent_u| {
        const agent_id: u64 = @intCast(agent_u);
        const split = try tree.cowSplitLastBlock(agent_id);
        try std.testing.expect(split.copied);
        try std.testing.expectEqual(@as(?page_tree.PageId, orig_last_page), split.copy_from_page_id);
        try std.testing.expect(split.page_id != orig_last_page);

        const second_split = try tree.cowSplitLastBlock(agent_id);
        try std.testing.expect(!second_split.copied);
        try std.testing.expectEqual(split.page_id, second_split.page_id);

        try std.testing.expectError(
            error.UncommittedSplitBlock,
            tree.commitBlock(agent_id, &makeBlockTokens(16, @intCast(agent_u))),
        );

        const mutated = makeBlockTokens(15, @intCast(agent_u * 100));
        const sealed = try tree.commitSplitBlock(agent_id, &mutated);
        try std.testing.expect(!sealed.deduplicated);
        try std.testing.expectEqual(split.page_id, sealed.page_id);

        const tail = makeBlockTokens(16, @intCast(agent_u * 100));
        const tail_res = try tree.commitBlock(agent_id, &tail);
        try std.testing.expect(!tail_res.deduplicated);
        try std.testing.expect(tree.verifyInvariants());
    }

    try std.testing.expectEqualSlices(u32, &orig_last_tokens, tree.pageTokens(orig_last_page));
    try std.testing.expectEqual(@as(?u32, 0), tree.pageRefcount(orig_last_page));
    try std.testing.expectEqual(@as(?page_tree.PageState, .evictable), tree.pageState(orig_last_page));

    for (1..9) |agent_u| {
        const agent_id: u64 = @intCast(agent_u);
        const pages = tree.sequencePages(agent_id).?;
        try std.testing.expectEqual(@as(usize, 17), pages.len);
        const want_mut = makeBlockTokens(15, @intCast(agent_u * 100));
        const want_tail = makeBlockTokens(16, @intCast(agent_u * 100));
        try std.testing.expectEqualSlices(u32, &want_mut, tree.pageTokens(pages[15]));
        try std.testing.expectEqualSlices(u32, &want_tail, tree.pageTokens(pages[16]));
    }

    for (1..9) |agent_u| {
        try tree.releaseSequence(@intCast(agent_u));
    }
    try std.testing.expect(tree.verifyInvariants());
    try std.testing.expectEqual(@as(usize, 0), tree.stats().active_sequences);
}

test "identical prompts under distinct tenants never share or leak physical pages" {
    const alloc = std.testing.allocator;
    var tree = try page_tree.PrefixTreeCow.init(alloc, .{
        .total_pages = 16,
        .block_size = 4,
        .model_digest = MODEL_DIGEST,
    });
    defer tree.deinit();

    const b0 = makeBlockTokens(0, 1);
    const b1 = makeBlockTokens(1, 2);
    const full_prompt = b0 ++ b1;

    try tree.createSequence(10, "tenant-A");
    const a0 = try tree.commitBlock(10, &b0);
    const a1 = try tree.commitBlock(10, &b1);
    try std.testing.expect(!a0.deduplicated and !a1.deduplicated);

    var probe_buf: [2]page_tree.PageId = undefined;
    const b_probe = try tree.matchPrefix("tenant-B", &full_prompt, &probe_buf);
    try std.testing.expectEqual(@as(usize, 0), b_probe.matched_blocks);
    try std.testing.expectEqual(@as(usize, 0), b_probe.matched_tokens);

    try tree.createSequence(20, "tenant-B");
    const b_attach = try tree.attachPrefix(20, &full_prompt);
    try std.testing.expectEqual(@as(usize, 0), b_attach.matched_blocks);

    const b0_res = try tree.commitBlock(20, &b0);
    const b1_res = try tree.commitBlock(20, &b1);
    try std.testing.expect(!b0_res.deduplicated and !b1_res.deduplicated);
    try std.testing.expect(a0.page_id != b0_res.page_id);
    try std.testing.expect(a1.page_id != b1_res.page_id);
    try std.testing.expectEqual(@as(u32, 4), tree.stats().pinned_pages);
    try std.testing.expect(tree.verifyInvariants());

    try tree.createSequence(30, "tenant-A");
    const a_dup = try tree.commitBlock(30, &b0);
    try std.testing.expect(a_dup.deduplicated);
    try std.testing.expectEqual(a0.page_id, a_dup.page_id);
    try std.testing.expect(tree.verifyInvariants());
}

test "evictLru strictly evicts leaf-before-parent and never evicts pinned pages" {
    const alloc = std.testing.allocator;
    var tree = try page_tree.PrefixTreeCow.init(alloc, .{
        .total_pages = 8,
        .block_size = 4,
        .model_digest = MODEL_DIGEST,
    });
    defer tree.deinit();

    try tree.createSequence(1, "tenant-evict");
    const p0 = (try tree.commitBlock(1, &makeBlockTokens(0, 0))).page_id;
    const p1 = (try tree.commitBlock(1, &makeBlockTokens(1, 0))).page_id;
    const p2 = (try tree.commitBlock(1, &makeBlockTokens(2, 0))).page_id;

    try tree.createSequence(2, "tenant-evict");
    _ = try tree.commitBlock(2, &makeBlockTokens(0, 0));
    const p1_b = (try tree.commitBlock(2, &makeBlockTokens(1, 99))).page_id;

    try std.testing.expectEqual(@as(u32, 0), tree.evictLru(10));

    try tree.releaseSequence(1);
    try std.testing.expect(tree.verifyInvariants());
    try std.testing.expectEqual(@as(?page_tree.PageState, .evictable), tree.pageState(p2));
    try std.testing.expectEqual(@as(?page_tree.PageState, .pinned), tree.pageState(p1));
    try std.testing.expectEqual(@as(?page_tree.PageState, .pinned), tree.pageState(p0));

    try std.testing.expectEqual(@as(u32, 1), tree.evictLru(1));
    try std.testing.expectEqual(@as(?page_tree.PageState, .free), tree.pageState(p2));
    try std.testing.expectEqual(@as(?page_tree.PageState, .evictable), tree.pageState(p1));
    try std.testing.expectEqual(@as(?page_tree.PageState, .pinned), tree.pageState(p0));
    try std.testing.expect(tree.verifyInvariants());

    try std.testing.expectEqual(@as(u32, 1), tree.evictLru(1));
    try std.testing.expectEqual(@as(?page_tree.PageState, .free), tree.pageState(p1));
    try std.testing.expectEqual(@as(?page_tree.PageState, .pinned), tree.pageState(p0));
    try std.testing.expectEqual(@as(u32, 0), tree.evictLru(5));
    try std.testing.expect(tree.verifyInvariants());

    try tree.releaseSequence(2);
    try std.testing.expectEqual(@as(?page_tree.PageState, .evictable), tree.pageState(p1_b));
    try std.testing.expectEqual(@as(?page_tree.PageState, .pinned), tree.pageState(p0));

    try std.testing.expectEqual(@as(u32, 2), tree.evictLru(10));
    try std.testing.expectEqual(@as(u32, 8), tree.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), tree.stats().pinned_pages);
    try std.testing.expectEqual(@as(u32, 0), tree.stats().evictable_pages);
    try std.testing.expect(tree.verifyInvariants());
}

test "pool exhaustion OutOfPages preserves strong exception safety and rejects invalid operations" {
    const alloc = std.testing.allocator;

    try std.testing.expectError(
        error.InvalidPoolSize,
        page_tree.PrefixTreeCow.init(alloc, .{ .total_pages = 0, .block_size = 4, .model_digest = MODEL_DIGEST }),
    );
    try std.testing.expectError(
        error.InvalidBlockSize,
        page_tree.PrefixTreeCow.init(alloc, .{ .total_pages = 4, .block_size = 0, .model_digest = MODEL_DIGEST }),
    );
    try std.testing.expectError(
        error.EmptyModelDigest,
        page_tree.PrefixTreeCow.init(alloc, .{ .total_pages = 4, .block_size = 4, .model_digest = "" }),
    );

    var tree = try page_tree.PrefixTreeCow.init(alloc, .{
        .total_pages = 2,
        .block_size = 4,
        .model_digest = MODEL_DIGEST,
    });
    defer tree.deinit();

    try tree.createSequence(1, "tenant-full");
    _ = try tree.commitBlock(1, &makeBlockTokens(0, 0));
    _ = try tree.commitBlock(1, &makeBlockTokens(1, 0));
    try std.testing.expectEqual(@as(u32, 0), tree.stats().free_pages);

    try std.testing.expectError(error.OutOfPages, tree.commitBlock(1, &makeBlockTokens(2, 0)));
    try std.testing.expectError(error.OutOfPages, tree.cowSplitLastBlock(1));
    try std.testing.expectEqual(@as(usize, 2), tree.sequencePages(1).?.len);
    try std.testing.expect(tree.verifyInvariants());

    try tree.releaseSequence(1);
    try tree.createSequence(2, "tenant-reuse");
    const reused = try tree.commitBlock(2, &makeBlockTokens(9, 9));
    try std.testing.expect(!reused.deduplicated);
    try std.testing.expectEqual(@as(u64, 1), tree.stats().total_evictions);
    try std.testing.expect(tree.verifyInvariants());

    try std.testing.expectError(error.DuplicateSequenceId, tree.createSequence(2, "tenant-reuse"));
    try std.testing.expectError(error.UnknownSequence, tree.releaseSequence(999));
    try std.testing.expectError(error.UnknownSequence, tree.forkSequence(999, 3));
    try std.testing.expectError(error.SequenceNotEmpty, tree.attachPrefix(2, &makeBlockTokens(0, 0)));
    try std.testing.expectError(error.NotASplitBlock, tree.commitSplitBlock(2, &makeBlockTokens(9, 9)));

    var tiny_buf: [0]page_tree.PageId = .{};
    try std.testing.expectError(
        error.OutputBufferTooSmall,
        tree.matchPrefix("tenant-reuse", &makeBlockTokens(9, 9), &tiny_buf),
    );
}

test "PrefixTreeCow allocation paths are OOM-safe with zero leaks and preserved invariants" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            var tree = try page_tree.PrefixTreeCow.init(alloc, .{
                .total_pages = 12,
                .block_size = 4,
                .model_digest = MODEL_DIGEST,
            });
            defer tree.deinit();
            defer std.debug.assert(tree.verifyInvariants());

            const b0 = makeBlockTokens(0, 1);
            const b1 = makeBlockTokens(1, 2);
            const b2 = makeBlockTokens(2, 3);
            const full = b0 ++ b1;

            try tree.createSequence(1, "tenant-oom");
            _ = try tree.commitBlock(1, &b0);
            _ = try tree.commitBlock(1, &b1);
            try tree.forkSequence(1, 2);

            const split = try tree.cowSplitLastBlock(2);
            try std.testing.expect(split.copied);
            _ = try tree.commitSplitBlock(2, &b2);

            try tree.createSequence(3, "tenant-oom");
            const attached = try tree.attachPrefix(3, &full);
            try std.testing.expectEqual(@as(usize, 2), attached.matched_blocks);

            try tree.releaseSequence(1);
            try tree.releaseSequence(2);
            try tree.releaseSequence(3);
            _ = tree.evictLru(12);
            try std.testing.expect(tree.verifyInvariants());
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Runner.run, .{});
}
