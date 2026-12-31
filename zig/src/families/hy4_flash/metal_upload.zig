//! Upload checkpoint weights in stages, retaining the Engram pages used after loading.
const std = @import("std");
const root = "model.layers.{d}.engram_layer.";

/// Collect every mapped dependency before the first eviction, including tables in later blocks.
pub fn retained(a: std.mem.Allocator, checkpoint: anytype, layers: []const u32, mapped_tables: bool, bf16_tables: bool) ![][]const u8 {
    const suffixes = [_][]const u8{
        "lookup_table",
        "multi_head_embedding.embedding.weight",
        "multi_head_embedding.embedding.scales",
        "multi_head_embedding.embedding.biases",
    };
    const count: usize = if (!mapped_tables) 1 else if (bf16_tables) 2 else suffixes.len;
    const needed = suffixes[0..count];
    const keep = try a.alloc([]const u8, layers.len * needed.len);
    errdefer a.free(keep);
    for (layers, 0..) |layer, i| {
        for (needed, 0..) |suffix, j| {
            var name: [160]u8 = undefined;
            const tensor = try checkpoint.get(try std.fmt.bufPrint(&name, root ++ "{s}", .{ layer - 1, suffix }));
            keep[i * needed.len + j] = tensor.bytes;
        }
    }
    return keep;
}

/// Uploads are synchronous copies; release only after each successful stage, before its successor.
pub fn run(checkpoint: anytype, keep: []const []const u8, ops: anytype, head: anytype, blocks: anytype) !void {
    head.* = try ops.uploadHead();
    errdefer head.deinit();
    checkpoint.releaseExcept(keep);
    var built: usize = 0;
    errdefer for (blocks[0..built]) |*block| block.deinit();
    for (blocks, 0..) |*block, i| {
        block.* = try ops.uploadBlock(@intCast(i));
        built += 1;
        checkpoint.releaseExcept(keep);
    }
}
