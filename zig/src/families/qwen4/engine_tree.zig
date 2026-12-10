//! Tree-verify commit helper (`keepPath`) for Qwen4 Engine, keeping engine.zig under the line limit.
const tree_meta = @import("tree_meta.zig");

fn keepPlain(e: anytype, slot: anytype, count: usize) !void {
    const all = count == slot.state.rows;
    slot.state.keep(count) catch |err| {
        e.fail();
        return err;
    };
    if (!all) slot.has_logits = false;
    slot.phase.commit(count);
}

pub fn keepPath(e: anytype, slot: anytype, path: []const u32) !void {
    if (!e.healthy()) return error.Qwen4EngineFailed;
    _ = try e.own(&slot.state);
    var is_prefix = true;
    for (path, 0..) |row, i| {
        if (row != i) {
            is_prefix = false;
            break;
        }
    }
    if (slot.state.tree == null and is_prefix) return keepPlain(e, slot, path.len);
    const G = @TypeOf(e.gpu);
    if (comptime @hasDecl(G, "compactTreeKeep")) {
        e.gpu.compactTreeKeep(&e.model, &slot.state, path) catch |err| {
            e.fail();
            return err;
        };
    }
    const all = is_prefix and path.len == slot.state.rows;
    slot.state.keepPath(path) catch |err| {
        e.fail();
        return err;
    };
    if (!all) slot.has_logits = false;
    slot.phase.commit(path.len);
}

pub fn keep(e: anytype, slot: anytype, count: usize) !void {
    if (!e.healthy()) return error.Qwen4EngineFailed;
    _ = try e.own(&slot.state);
    if (slot.state.tree != null) {
        var prefix: [tree_meta.max_nodes]u32 = undefined;
        if (count > prefix.len) return error.Qwen4KeepPath;
        for (0..count) |i| prefix[i] = @intCast(i);
        return keepPath(e, slot, prefix[0..count]);
    }
    return keepPlain(e, slot, count);
}
