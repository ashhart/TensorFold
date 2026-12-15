//! model: compileTreeSteps and tree topology validation with checked bounds and fail-closed TG slots.
pub const max_tree_nodes: usize = 128;
pub const max_tg_slots: usize = 8;

pub const TreeCompileError = error{
    EmptyTree,
    TreeTooWide,
    OutputTooSmall,
    InvalidTreeParent,
    TgSlotsExhausted,
};

/// Validates 1..max_tree_nodes, root==-1, and strictly earlier non-negative parents before any array indexing.
pub fn validateTreeParents(parents: []const i32) TreeCompileError!void {
    const n = parents.len;
    if (n == 0) return error.EmptyTree;
    if (n > max_tree_nodes) return error.TreeTooWide;
    if (parents[0] != -1) return error.InvalidTreeParent;
    for (1..n) |i| {
        const raw_p = parents[i];
        if (raw_p < 0 or raw_p >= @as(i32, @intCast(i))) return error.InvalidTreeParent;
    }
}

pub fn compileTreeSteps(parents: []const i32, steps_out: []u32) TreeCompileError!u32 {
    try validateTreeParents(parents);
    const n = parents.len;
    if (steps_out.len < n) return error.OutputTooSmall;

    var first_child: [max_tree_nodes]i32 = @splat(-1);
    var next_sibling: [max_tree_nodes]i32 = @splat(-1);
    var child_count: [max_tree_nodes]u32 = @splat(0);

    // Build adjacency lists (reverse iteration preserves ascending child order)
    var i: usize = n;
    while (i > 1) {
        i -= 1;
        const p: usize = @intCast(parents[i]);
        next_sibling[i] = first_child[p];
        first_child[p] = @intCast(i);
        child_count[p] += 1;
    }

    const Frame = struct { node: u32, restore_slot: u32, free_after_restore: bool };
    var stack: [max_tree_nodes]Frame = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node = 0, .restore_slot = 0, .free_after_restore = false };
    sp += 1;

    var slot_used: [max_tg_slots]bool = @splat(false);
    var max_slots: u32 = 0;
    var out_i: usize = 0;

    while (sp > 0) {
        sp -= 1;
        const f = stack[sp];
        if (f.free_after_restore and f.restore_slot > 0) {
            slot_used[f.restore_slot - 1] = false;
        }

        var save_slot: u32 = 0;
        if (child_count[f.node] > 1) {
            for (0..max_tg_slots) |s| {
                if (!slot_used[s]) {
                    slot_used[s] = true;
                    save_slot = @intCast(s + 1);
                    if (save_slot > max_slots) max_slots = save_slot;
                    break;
                }
            }
            if (save_slot == 0) return error.TgSlotsExhausted;
        }

        if (out_i >= n) return error.InvalidTreeParent;
        steps_out[out_i] = f.node | (f.restore_slot << 16) | (save_slot << 24);
        out_i += 1;

        var kids: [max_tree_nodes]u32 = undefined;
        var k_cnt: usize = 0;
        var ch = first_child[f.node];
        while (ch >= 0) {
            if (k_cnt >= max_tree_nodes) return error.TreeTooWide;
            kids[k_cnt] = @intCast(ch);
            k_cnt += 1;
            ch = next_sibling[@intCast(ch)];
        }
        var ki: usize = k_cnt;
        while (ki > 0) {
            ki -= 1;
            if (sp >= max_tree_nodes) return error.TreeTooWide;
            const is_first = (ki == 0);
            const is_last = (ki + 1 == k_cnt);
            stack[sp] = .{
                .node = kids[ki],
                .restore_slot = if (is_first) 0 else save_slot,
                .free_after_restore = (!is_first and is_last),
            };
            sp += 1;
        }
    }

    if (out_i != n) return error.InvalidTreeParent;
    return max_slots;
}
