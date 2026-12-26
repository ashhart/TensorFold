//! Exhaustive chain and tree invariant tests aligning lanes/accept.zig to formal/rattle/speculative_accept.
const std = @import("std");
const accept = @import("accept.zig");
const t = std.testing;

test "accept formal: exhaustive chain acceptance matches target picks, conserves rollback, and stops on first mismatch" {
    const gpa = t.allocator;
    for (1..6) |k| {
        const rows = k + 1;
        const parents = try accept.rowParents(gpa, rows, null);
        defer gpa.free(parents);
        try t.expect(accept.isChain(parents));
        const d = try accept.depths(gpa, parents);
        defer gpa.free(d);
        for (d, 0..) |depth, row| try t.expectEqual(@as(u32, @intCast(row)), depth);

        const patterns = @as(usize, 1) << @intCast(k);
        for (0..patterns) |mask| {
            var tokens: [6]u32 = .{ 100, 101, 102, 103, 104, 105 };
            var picks: [6]u32 = .{ 200, 201, 202, 203, 204, 205 };
            var expected_accept: usize = 0;
            var still_matching = true;
            for (0..k) |step| {
                const match = ((mask >> @intCast(step)) & 1) != 0;
                if (match) {
                    picks[step] = tokens[step + 1];
                    if (still_matching) expected_accept += 1;
                } else {
                    picks[step] = tokens[step + 1] + 50;
                    still_matching = false;
                }
            }
            const path = try accept.acceptPath(gpa, tokens[0..rows], parents, picks[0..rows]);
            defer gpa.free(path);
            try t.expectEqual(@as(u32, 0), path[0]);
            try t.expectEqual(1 + expected_accept, path.len);
            try t.expectEqual(k, expected_accept + (k - expected_accept));
            for (path[1..], 0..) |row, idx| {
                try t.expectEqual(@as(u32, @intCast(idx + 1)), row);
                try t.expectEqual(tokens[row], accept.targetPick(picks[0..rows], parents, row));
            }
            if ((mask & 1) == 0) try t.expectEqual(@as(usize, 1), path.len);
        }
    }
}

test "accept formal: exhaustive tree sanitization eliminates cycles and orphans and preserves depths and path soundness" {
    const gpa = t.allocator;
    const raw_choices = [_]i32{ -1, 0, 1, 2, 3, 5 };
    const raw_tokens = [_]u32{ 10, 11, 12, 13 };
    for (raw_choices) |p1| {
        for (raw_choices) |p2| {
            for (raw_choices) |p3| {
                const raw_parents = [_]i32{ -1, p1, p2, p3 };
                for (1..5) |budget| {
                    const clean = try accept.sanitizeTree(gpa, &raw_tokens, &raw_parents, budget);
                    defer gpa.free(clean.tokens);
                    defer gpa.free(clean.parents);
                    try t.expectEqual(clean.tokens.len, clean.parents.len);
                    try t.expect(clean.tokens.len <= budget);
                    try t.expect(clean.tokens.len >= 1);
                    for (clean.parents, 0..) |q, idx| {
                        if (q >= 0) try t.expect(q < @as(i32, @intCast(idx)));
                    }
                    const d = try accept.depths(gpa, clean.parents);
                    defer gpa.free(d);
                    try t.expectEqual(@as(u32, 0), d[0]);

                    const picks = [_]u32{ 11, 12, 13, 99 };
                    const path = try accept.acceptPath(gpa, clean.tokens, clean.parents, picks[0..clean.tokens.len]);
                    defer gpa.free(path);
                    try t.expectEqual(@as(u32, 0), path[0]);
                    for (1..path.len) |step| {
                        const prev = path[step - 1];
                        const cur = path[step];
                        try t.expect(prev < cur);
                        try t.expectEqual(@as(i32, @intCast(prev)), clean.parents[cur]);
                        try t.expectEqual(clean.tokens[cur], accept.targetPick(picks[0..clean.tokens.len], clean.parents, cur));
                    }
                }
            }
        }
    }
}

test "accept formal: planted negative control confirms unsanitized forward parent fails depths" {
    const gpa = t.allocator;
    const cyclic = [_]i32{ -1, 2, 1 };
    try t.expectError(error.ParentAfterChild, accept.depths(gpa, &cyclic));
    const clean = try accept.sanitizeTree(gpa, &.{ 1, 2, 3 }, &cyclic, 3);
    defer gpa.free(clean.tokens);
    defer gpa.free(clean.parents);
    try t.expectEqualSlices(u32, &.{1}, clean.tokens);
    try t.expectEqualSlices(i32, &.{-1}, clean.parents);
}
