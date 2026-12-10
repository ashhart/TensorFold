//! Tree-verify commit (`keepPath`) for the Qwen4 Engine: a prefix is plain keep, a branch compacts its rows first.
pub fn keepPath(e: anytype, slot: anytype, path: []const u32) !void {
    var prefix = true;
    for (path, 0..) |row, i| prefix = prefix and row == i;
    if (prefix) return e.keep(slot, path.len);
    if (!e.healthy()) return error.Qwen4EngineFailed;
    _ = try e.slotOf(&slot.state);
    if (comptime !@hasField(@TypeOf(e.gpu), "tree_window")) return error.Qwen4KeepPath;
    try slot.state.checkKeepPath(path);
    @import("metal_gpu_tree.zig").compactTreeKeep(&e.gpu, &slot.state, path) catch |err| {
        e.fail();
        return err;
    };
    slot.state.keepPath(path) catch |err| {
        e.fail();
        return err;
    };
    slot.has_logits = false;
    slot.phase.commit(path.len);
}
