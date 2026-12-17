const std = @import("std");
const tbl = @import("root.zig");

const rev: [32]u8 = @splat(1);
const digest: [32]u8 = @splat(2);

fn anchor(offset: u32, shared: u32, tag: u8) tbl.CheckpointAnchor {
    return .{
        .token_offset = offset,
        .shared_pages = shared,
        .prefix_sha256 = @splat(tag),
        .utf8_safe_boundary = true,
    };
}

test "tied kinds choose the same logical winner in both creation orders" {
    const kinds = [_]tbl.BranchKind{ .keep_reasoning, .stripped_reasoning };
    for (0..2) |order| {
        var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 4, .max_physical_pages = 16 });
        defer ledger.deinit();
        const root_id = try ledger.createRoot(.{
            .anchor = anchor(0, 0, 3),
            .total_tokens = 512,
            .delta_pages = 4,
            .weight_revision_sha = rev,
        });
        for (0..2) |i| {
            _ = try ledger.forkBranch(.{
                .parent_branch_id = root_id,
                .kind = kinds[(i + order) % 2],
                .anchor = anchor(256, 2, 2),
                .total_tokens = 512,
                .delta_pages = 2,
                .weight_revision_sha = rev,
            });
        }
        const best = ledger.matchBestBranch(rev, digest, 256).?;
        try std.testing.expectEqual(tbl.BranchKind.keep_reasoning, best.kind);
    }
}

test "root rollback retains the pages backing its nonempty checkpoint" {
    var ledger = try tbl.BranchLedger.init(std.testing.allocator, .{ .max_branches = 4, .max_physical_pages = 16 });
    defer ledger.deinit();
    const root_id = try ledger.createRoot(.{
        .anchor = anchor(128, 0, 2),
        .root_checkpoint_pages = 2,
        .total_tokens = 256,
        .delta_pages = 4,
        .weight_revision_sha = rev,
    });
    const receipt = try ledger.rollbackToAnchor(root_id, 128);
    try std.testing.expectEqual(@as(u32, 2), receipt.kept_delta_pages);
    try std.testing.expectEqual(@as(u32, 2), receipt.reclaimed_delta_pages);
    try std.testing.expectEqual(@as(u32, 2), ledger.snapshotStats().used_physical_pages);
}
