//! Run both production greedy selections on identical uploads and inspect the staging words after select returns.
const std = @import("std");
const vk = @import("vulkan");
const words = @import("greedy_scan_words.zig");

fn capture(greedy: *vk.Greedy, cmds: *vk.Commands, staging: vk.Buffer, view: vk.tensor.View, timeout: u64) !words.Snapshot {
    const token: ?u32 = vk.orExit(greedy.select(cmds, staging, view, timeout)) catch |err| switch (err) {
        error.NonFinite => null,
        else => return err,
    };
    // select has fenced and invalidated staging even when decode returns NonFinite.
    const bytes = try staging.bytes();
    var result: vk.greedy.Result = undefined;
    @memcpy(std.mem.asBytes(&result), bytes[0..@sizeOf(vk.greedy.Result)]);
    return .{ .words = .{ result.finite_flag, result.first_bad, result.index }, .token = token };
}

fn controls(row: []const u16, got: words.Snapshot) !void {
    if (got.words[0] == 0) return;
    var wrong = got;
    wrong.words[0] = 2;
    try std.testing.expectError(error.NonFinite, vk.greedy.decode(@intCast(row.len), .{
        .finite_flag = wrong.words[0],
        .first_bad = wrong.words[1],
        .index = wrong.words[2],
    }));
    try std.testing.expectError(error.WrongFiniteFlag, words.check(row, wrong));
    wrong = got;
    wrong.words[1] = if (got.words[1] == 0) 1 else 0;
    try std.testing.expectError(error.NonFinite, vk.greedy.decode(@intCast(row.len), .{
        .finite_flag = wrong.words[0],
        .first_bad = wrong.words[1],
        .index = wrong.words[2],
    }));
    try std.testing.expectError(error.WrongFirstBad, words.check(row, wrong));
}

pub fn run(a: std.mem.Allocator, dev: *const vk.Device, cmds: *vk.Commands, staging: vk.Buffer, shaders: vk.greedy.Shaders, timeout: u64) !void {
    if (!vk.greedy.scanFolds(dev.v11) or shaders.finite_logits_sg == null) return error.MissingFeature;
    var tree_shaders = shaders;
    tree_shaders.finite_logits_sg = null;
    var pairs: usize = 0;
    var planted: usize = 0;
    for (words.counts) |n| {
        const row = try a.alloc(u16, n);
        defer a.free(row);
        const bytes = try a.alloc(u8, n * 2);
        defer a.free(bytes);
        var input = try vk.Buffer.init(dev, .device, bytes.len);
        defer input.deinit();
        var tree = try vk.Greedy.init(dev, tree_shaders, n);
        defer tree.deinit();
        var subgroup = try vk.Greedy.init(dev, shaders, n);
        defer subgroup.deinit();
        // Discard descriptor records before either pipeline or its borrowed input is freed.
        defer cmds.discard();
        const view = try vk.tensor.View.init(&input, .bf16, 0, n);
        inline for (std.meta.tags(words.Kind)) |kind| {
            // The same two Greedy instances survive each dirty call and its immediate clean reset.
            for ([_]words.Kind{ kind, .clean }) |call| {
                words.fill(row, call);
                for (row, 0..) |bits, i| std.mem.writeInt(u16, bytes[2 * i ..][0..2], bits, .little);
                try vk.orExit(vk.upload(cmds, input, 0, staging, bytes, timeout));
                var results: [2]words.Snapshot = undefined;
                // Alternate pipeline order while capturing staging before the next selection overwrites it.
                if (pairs % 2 == 0) {
                    results[0] = try capture(&tree, cmds, staging, view, timeout);
                    results[1] = try capture(&subgroup, cmds, staging, view, timeout);
                } else {
                    results[1] = try capture(&subgroup, cmds, staging, view, timeout);
                    results[0] = try capture(&tree, cmds, staging, view, timeout);
                }
                words.pair(row, results[0], results[1]) catch |err| {
                    std.debug.print("FAIL greedy-scan-pair n={d} case={s} tree={any} subgroup={any}: {s}\n", .{
                        n, @tagName(call), results[0], results[1], @errorName(err),
                    });
                    return err;
                };
                for (results) |got| {
                    try controls(row, got);
                    if (got.words[0] != 0) planted += 2;
                }
                pairs += 1;
            }
        }
    }
    std.debug.print("SUMMARY vulkan greedy scan pair: {d} pairs, all 12 readback bytes and decoded outcomes equal; {d} word controls red as planted\n", .{ pairs, planted });
}

test "paired device runner compiles without executing a device call" {
    std.mem.doNotOptimizeAway(&run);
}

test {
    _ = words;
}
