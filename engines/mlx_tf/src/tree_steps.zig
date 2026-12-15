//! model: compileTreeSteps in their own module.
const owner_mod = @import("model.zig");

/// Rows one verify pass and the 128-bit ancestor masks can hold.
pub const max_rows = 128;
/// Threadgroup state slots in the widest scan kernel, gdn_scan<8>.
pub const slot_limit = 8;
pub const Error = error{ EmptyTree, TreeTooLarge, StepsTooSmall, BadParent, TooManyBranchSlots };

/// Refuses a parent array outside the contract: 1..128 rows, a root at row 0, and each later parent before its child.
pub fn checkParents(parents: []const i32) Error!void {
    if (parents.len == 0) return error.EmptyTree;
    if (parents.len > max_rows) return error.TreeTooLarge;
    if (parents[0] >= 0) return error.BadParent;
    for (parents[1..], 1..) |p, i| {
        if (p < 0 or p >= i) return error.BadParent;
    }
}

/// Leaves steps_out unchanged on refusal; commits exactly one word per row on success.
pub fn compileTreeSteps(parents: []const i32, steps_out: []u32) Error!u32 {
    try checkParents(parents);
    if (steps_out.len < parents.len) return error.StepsTooSmall;
    const n = parents.len;
    var pending_steps: [max_rows]u32 = undefined;
    var first_child: [128]i32 = @splat(-1);
    var next_sibling: [128]i32 = @splat(-1);
    var child_count: [128]u32 = @splat(0);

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
    var stack: [128]Frame = undefined;
    var sp: usize = 0;
    stack[sp] = .{ .node = 0, .restore_slot = 0, .free_after_restore = false };
    sp += 1;

    var slot_used: [8]bool = @splat(false);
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
            // Allocate a free TG slot to save state for non-first children
            for (0..8) |s| {
                if (!slot_used[s]) {
                    slot_used[s] = true;
                    save_slot = @intCast(s + 1);
                    if (save_slot > max_slots) max_slots = save_slot;
                    break;
                }
            }
            if (save_slot == 0) return error.TooManyBranchSlots;
        }

        pending_steps[out_i] = f.node | (f.restore_slot << 16) | (save_slot << 24);
        out_i += 1;

        // Gather children in order, then push onto DFS stack in reverse so child 0 runs immediately
        var kids: [128]u32 = undefined;
        var k_cnt: usize = 0;
        var ch = first_child[f.node];
        while (ch >= 0) {
            kids[k_cnt] = @intCast(ch);
            k_cnt += 1;
            ch = next_sibling[@intCast(ch)];
        }
        var ki: usize = k_cnt;
        while (ki > 0) {
            ki -= 1;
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

    @memcpy(steps_out[0..n], pending_steps[0..n]);
    return max_slots;
}

test {
    _ = @import("tree_schedule_atomic_test.zig");
}
