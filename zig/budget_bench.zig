//! Bench for draft_tree_budget pruneToTree: `zig run budget_bench.zig -O ReleaseFast -- <n> <iters>`, diff `seq`.
const std = @import("std");
const budget = @import("src/core/draft_tree_budget/budget.zig");
const spec = @import("src/core/draft_tree_budget/tree_spec.zig");

fn buildCandidates(a: std.mem.Allocator, n: usize) ![]budget.Candidate {
    const out = try a.alloc(budget.Candidate, n);
    // ids 0..15 form a 15-deep spine at the slice's END; others hang off it so a linear find rescans per hop.
    const spine: u16 = 15;
    var i: usize = 0;
    while (i < n - spine - 1) : (i += 1) {
        const id = spine + 1 + i;
        out[i] = .{
            .id = @intCast(id),
            .parent_idx = @intCast(id % (spine + 1)),
            .token_id = @intCast((id *% 2654435761) % 50257),
            .drafter_kind = if (id % 7 == 0) .solospec else .mtp,
            .score_bps = @intCast(1000 + (id * 37) % 9000),
        };
    }
    var s: u16 = spine;
    while (true) : (s -= 1) {
        out[i] = .{
            .id = s,
            .parent_idx = s - 1,
            .token_id = @intCast(@as(u32, s) + 1),
            .drafter_kind = .mtp,
            .score_bps = @intCast(3000 + (@as(usize, s) * 400) % 7000),
        };
        i += 1;
        if (s == 1) break;
    }
    out[i] = .{ .id = 0, .parent_idx = 0, .token_id = 1, .drafter_kind = .root, .score_bps = 10000 };
    return out;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    const n: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 512;
    const iters: usize = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 32;

    const candidates = try buildCandidates(arena, n);
    var out: [spec.MAX_TREE_NODES]spec.TreeNode = undefined;

    const start = std.Io.Clock.awake.now(init.io);
    var h = std.hash.Wyhash.init(0);
    var total: u64 = 0;
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const count = try budget.pruneToTree(.{}, candidates, spec.MAX_TREE_NODES, &out);
        h.update(std.mem.sliceAsBytes(out[0..count]));
        total += count;
    }
    const ns = @as(u64, @intCast(start.durationTo(std.Io.Clock.awake.now(init.io)).toNanoseconds())) / iters;
    std.debug.print("ns/prune={d} seq={x:0>16} nodes={d}\n", .{ ns, h.final(), total / iters });
}
