//! Verify a comb against serial target decisions at every chain depth, rejection and runner-up acceptance.
const std = @import("std");
const comb = @import("comb.zig");
const accept = @import("accept.zig");

test "comb: serial target tokens survive every rejection and runner-up leaf" {
    const a = std.testing.allocator;
    const chain = [_]u32{ 10, 20, 30, 40 };
    const seconds = [_]u32{ 11, 21, 31, 41 };
    const tree = try comb.plan(a, &chain, &seconds, 8);
    defer a.free(tree.tokens);
    defer a.free(tree.parents);
    const parents = try accept.rowParents(a, tree.tokens.len + 1, tree.parents);
    defer a.free(parents);
    var tokens: [9]u32 = undefined;
    tokens[0] = 1;
    @memcpy(tokens[1..], tree.tokens);
    for (0..chain.len + 1) |stop| {
        for ([_]bool{ false, true }) |runner_up| {
            var picks: [9]u32 = @splat(99);
            for (0..stop) |depth| picks[depth] = chain[depth];
            if (stop < chain.len) picks[stop] = if (runner_up) seconds[stop] else 98;
            const path = try accept.acceptPath(a, &tokens, parents, &picks);
            defer a.free(path);
            const took_leaf = runner_up and stop < chain.len;
            try std.testing.expectEqual(1 + stop + @as(usize, @intFromBool(took_leaf)), path.len);
            for (path[1..], 0..) |row, depth| {
                const serial = if (depth < stop) chain[depth] else seconds[depth];
                try std.testing.expectEqual(serial, accept.targetPick(&picks, parents, row));
                try std.testing.expectEqual(serial, tokens[row]);
            }
            try std.testing.expectEqual(if (took_leaf or stop == chain.len) @as(u32, 99) else @as(u32, 98), picks[path[path.len - 1]]);
        }
    }
}
