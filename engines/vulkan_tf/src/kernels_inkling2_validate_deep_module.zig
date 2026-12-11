//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const ModuleStats = module_owner.ModuleStats;
pub fn validateDeepModule(a: std.mem.Allocator, words: []const u32, expect_coop_mat: bool) !ModuleStats {
    try spv.validateModule(words);
    const bound = words[3];
    const type_size = try a.alloc(u64, bound);
    defer a.free(type_size);
    @memset(type_size, 0);
    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);
    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);
    const ptr_sc = try a.alloc(u32, bound);
    defer a.free(ptr_sc);
    @memset(ptr_sc, 0);
    const arr_elem = try a.alloc(u32, bound);
    defer a.free(arr_elem);
    @memset(arr_elem, 0);
    const res_type = try a.alloc(u32, bound);
    defer a.free(res_type);
    @memset(res_type, 0);
    const is_u32 = try a.alloc(bool, bound);
    defer a.free(is_u32);
    @memset(is_u32, false);
    const is_f32 = try a.alloc(bool, bound);
    defer a.free(is_f32);
    @memset(is_f32, false);
    const is_scalar = try a.alloc(bool, bound);
    defer a.free(is_scalar);
    @memset(is_scalar, false);
    const is_vector = try a.alloc(bool, bound);
    defer a.free(is_vector);
    @memset(is_vector, false);
    const is_v4u32 = try a.alloc(bool, bound);
    defer a.free(is_v4u32);
    @memset(is_v4u32, false);
    const is_v2u32 = try a.alloc(bool, bound);
    defer a.free(is_v2u32);
    @memset(is_v2u32, false);
    const is_v4f32 = try a.alloc(bool, bound);
    defer a.free(is_v4f32);
    @memset(is_v4f32, false);
    const global_def = try a.alloc(bool, bound);
    defer a.free(global_def);
    @memset(global_def, false);
    const label_to_blk = try a.alloc(i32, bound);
    defer a.free(label_to_blk);
    @memset(label_to_blk, -1);
    var stats = ModuleStats{};
    var seen_coop_cap = false;
    var in_fn = false;
    var fn_start_pos: usize = 0;
    var fn_end_pos: usize = 0;
    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];
        if (!in_fn) {
            switch (op) {
                spv.Op.capability => {
                    if (inst[1] == spv.Cap.cooperative_matrix_khr) seen_coop_cap = true;
                },
                spv.Op.ext_inst_import => {
                    if (inst[1] >= bound) return error.IdOutOfBound;
                    global_def[inst[1]] = true;
                },
                spv.Op.execution_mode => {
                    if (wc >= 6 and inst[2] == spv.ExecutionMode.local_size) {
                        stats.local_x = inst[3];
                        stats.local_y = inst[4];
                        stats.local_z = inst[5];
                    }
                },
                spv.Op.type_void, spv.Op.type_bool, spv.Op.type_struct, spv.Op.type_runtime_array, spv.Op.type_function => {
                    global_def[inst[1]] = true;
                },
                spv.Op.type_int => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = inst[2] / 8;
                    is_scalar[inst[1]] = true;
                    is_u32[inst[1]] = (wc >= 4 and inst[2] == 32 and inst[3] == 0);
                },
                spv.Op.type_float => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = inst[2] / 8;
                    is_scalar[inst[1]] = true;
                    is_f32[inst[1]] = (wc >= 3 and inst[2] == 32);
                },
                spv.Op.type_vector => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = type_size[inst[2]] * inst[3];
                    is_vector[inst[1]] = true;
                    is_v4u32[inst[1]] = is_u32[inst[2]] and inst[3] == 4;
                    is_v2u32[inst[1]] = is_u32[inst[2]] and inst[3] == 2;
                    is_v4f32[inst[1]] = is_f32[inst[2]] and inst[3] == 4;
                },
                spv.Op.type_array => {
                    global_def[inst[1]] = true;
                    type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
                    arr_elem[inst[1]] = inst[2];
                },
                spv.Op.type_pointer => {
                    global_def[inst[1]] = true;
                    ptr_sc[inst[1]] = inst[2];
                    ptr_pointee[inst[1]] = inst[3];
                },
                spv.Op.type_coop_mat_khr => {
                    if (wc != 7) return error.InvalidCoopMatType;
                    global_def[inst[1]] = true;
                },
                spv.Op.constant => {
                    global_def[inst[2]] = true;
                    res_type[inst[2]] = inst[1];
                    if (wc == 4) const_u32[inst[2]] = inst[3];
                },
                spv.Op.constant_true, spv.Op.constant_false, spv.Op.constant_composite, spv.Op.constant_null => {
                    global_def[inst[2]] = true;
                    res_type[inst[2]] = inst[1];
                },
                spv.Op.variable => {
                    global_def[inst[2]] = true;
                    res_type[inst[2]] = inst[1];
                    if (inst[3] == spv.StorageClass.workgroup) {
                        const pt = ptr_pointee[inst[1]];
                        stats.lds_bytes += type_size[pt];
                        if (is_v4u32[arr_elem[pt]]) stats.wg_v4u32_arrays += 1;
                    }
                },
                spv.Op.function => {
                    global_def[inst[2]] = true;
                    in_fn = true;
                    fn_start_pos = pos + wc;
                },
                else => {},
            }
        } else {
            if (op == spv.Op.function_end) {
                fn_end_pos = pos;
                in_fn = false;
            }
        }
        pos += wc;
    }
    if (fn_start_pos == 0 or fn_end_pos <= fn_start_pos) return error.MissingFunctionBody;
    if (stats.lds_bytes > 32768) return error.LdsExceeds32KiB;
    if (stats.local_x == 0 or stats.local_y == 0 or stats.local_z == 0) return error.MissingLocalSize;
    // Build CFG basic blocks and verify reachability + iterative SSA dominance.
    var blk_starts: std.ArrayList(usize) = .empty;
    defer blk_starts.deinit(a);
    var blk_ends: std.ArrayList(usize) = .empty;
    defer blk_ends.deinit(a);
    var blk_succ0: std.ArrayList(i32) = .empty;
    defer blk_succ0.deinit(a);
    var blk_succ1: std.ArrayList(i32) = .empty;
    defer blk_succ1.deinit(a);
    var cur_blk: i32 = -1;
    var blk_terminated = true;
    pos = fn_start_pos;
    while (pos < fn_end_pos) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];
        if (op == spv.Op.label) {
            if (!blk_terminated) return error.MissingBlockTerminator;
            if (cur_blk >= 0) blk_ends.items[@intCast(cur_blk)] = pos;
            cur_blk = @intCast(blk_starts.items.len);
            if (inst[1] >= bound) return error.IdOutOfBound;
            if (label_to_blk[inst[1]] != -1) return error.DuplicateLabel;
            label_to_blk[inst[1]] = cur_blk;
            try blk_starts.append(a, pos);
            try blk_ends.append(a, fn_end_pos);
            try blk_succ0.append(a, -1);
            try blk_succ1.append(a, -1);
            blk_terminated = false;
        } else {
            if (cur_blk < 0 or blk_terminated) return error.InstructionOutsideBlock;
            switch (op) {
                spv.Op.branch => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[1]);
                    blk_terminated = true;
                },
                spv.Op.branch_conditional => {
                    blk_succ0.items[@intCast(cur_blk)] = @intCast(inst[2]);
                    blk_succ1.items[@intCast(cur_blk)] = @intCast(inst[3]);
                    blk_terminated = true;
                },
                spv.Op.ret => {
                    blk_terminated = true;
                },
                else => {},
            }
        }
        pos += wc;
    }
    if (!blk_terminated or blk_starts.items.len == 0) return error.UnterminatedFunction;
    blk_ends.items[@intCast(cur_blk)] = fn_end_pos;
    const num_blks = blk_starts.items.len;
    for (0..num_blks) |bi| {
        if (blk_succ0.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ0.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ0.items[bi] = label_to_blk[lid];
        }
        if (blk_succ1.items[bi] >= 0) {
            const lid: usize = @intCast(blk_succ1.items[bi]);
            if (lid >= bound or label_to_blk[lid] < 0) return error.UnknownBranchTarget;
            blk_succ1.items[bi] = label_to_blk[lid];
        }
    }
    const visited = try a.alloc(bool, num_blks);
    defer a.free(visited);
    @memset(visited, false);
    const preds_lists = try a.alloc(std.ArrayList(usize), num_blks);
    defer {
        for (preds_lists) |*l| l.deinit(a);
        a.free(preds_lists);
    }
    for (preds_lists) |*l| l.* = .empty;
    var dfs_stack: std.ArrayList(usize) = .empty;
    defer dfs_stack.deinit(a);
    try dfs_stack.append(a, 0);
    visited[0] = true;
    while (dfs_stack.items.len > 0) {
        const u = dfs_stack.pop().?;
        inline for (.{ blk_succ0.items[u], blk_succ1.items[u] }) |s| {
            if (s >= 0) {
                const v: usize = @intCast(s);
                try preds_lists[v].append(a, u);
                if (!visited[v]) {
                    visited[v] = true;
                    try dfs_stack.append(a, v);
                }
            }
        }
    }
    const dom_words = (num_blks + 63) / 64;
    const dom = try a.alloc(u64, num_blks * dom_words);
    defer a.free(dom);
    @memset(dom, ~@as(u64, 0));
    @memset(dom[0..dom_words], 0);
    dom[0] = 1;
    var changed = true;
    while (changed) {
        changed = false;
        for (1..num_blks) |bi| {
            if (!visited[bi] or preds_lists[bi].items.len == 0) continue;
            for (0..dom_words) |wi| {
                var inter: u64 = ~@as(u64, 0);
                for (preds_lists[bi].items) |p| {
                    inter &= dom[p * dom_words + wi];
                }
                if (wi == bi / 64) {
                    inter |= (@as(u64, 1) << @intCast(bi & 63));
                }
                if (dom[bi * dom_words + wi] != inter) {
                    dom[bi * dom_words + wi] = inter;
                    changed = true;
                }
            }
        }
    }
    // Mark every CFG block that lies inside any natural loop (back-edge u -> h where h dominates u).
    const in_loop = try a.alloc(bool, num_blks);
    defer a.free(in_loop);
    @memset(in_loop, false);
    const loop_seen = try a.alloc(bool, num_blks);
    defer a.free(loop_seen);
    var loop_stack: std.ArrayList(usize) = .empty;
    defer loop_stack.deinit(a);
    for (0..num_blks) |u| {
        if (!visited[u]) continue;
        inline for (.{ blk_succ0.items[u], blk_succ1.items[u] }) |s| {
            if (s >= 0) {
                const h: usize = @intCast(s);
                const h_dom_u = (dom[u * dom_words + h / 64] & (@as(u64, 1) << @intCast(h & 63))) != 0;
                if (h_dom_u) {
                    @memset(loop_seen, false);
                    loop_seen[h] = true;
                    in_loop[h] = true;
                    if (!loop_seen[u]) {
                        loop_seen[u] = true;
                        in_loop[u] = true;
                        try loop_stack.append(a, u);
                    }
                    while (loop_stack.items.len > 0) {
                        const cur = loop_stack.pop().?;
                        for (preds_lists[cur].items) |p| {
                            if (!loop_seen[p]) {
                                loop_seen[p] = true;
                                in_loop[p] = true;
                                try loop_stack.append(a, p);
                            }
                        }
                    }
                }
            }
        }
    }
    const def_blk = try a.alloc(i32, bound);
    defer a.free(def_blk);
    @memset(def_blk, -1);
    const def_pos = try a.alloc(usize, bound);
    defer a.free(def_pos);
    @memset(def_pos, 0);
    for (0..num_blks) |bi| {
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[pos .. pos + wc];
            switch (op) {
                spv.Op.label, spv.Op.store, spv.Op.branch, spv.Op.branch_conditional, spv.Op.ret, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.control_barrier, spv.Op.memory_barrier, spv.Op.coop_mat_store_khr => {},
                else => {
                    if (wc >= 3) {
                        const res_id = inst[2];
                        if (res_id >= bound) return error.IdOutOfBound;
                        if (def_blk[res_id] != -1 or global_def[res_id]) return error.DuplicateSsaDef;
                        def_blk[res_id] = @intCast(bi);
                        def_pos[res_id] = pos;
                        res_type[res_id] = inst[1];
                    }
                },
            }
            if (op == spv.Op.loop_merge) {
                stats.total_loops += 1;
                if (wc >= 4 and (inst[3] & 0x2) != 0) stats.dont_unroll_loops += 1;
            } else if (op == spv.Op.control_barrier and wc >= 2) {
                const exec_scope = const_u32[inst[1]];
                if (exec_scope == spv.Scope.workgroup) {
                    stats.wg_barrier_count += 1;
                } else if (exec_scope == spv.Scope.subgroup) {
                    stats.sg_barrier_count += 1;
                }
            } else if (op == spv.Op.coop_mat_load_khr) {
                if (wc < 6) return error.InvalidCoopMatLoad;
                stats.coop_load_count += 1;
            } else if (op == spv.Op.coop_mat_store_khr) {
                if (wc < 5) return error.InvalidCoopMatStore;
                stats.coop_store_count += 1;
            } else if (op == spv.Op.coop_mat_mul_add_khr) {
                if (wc < 6) return error.InvalidCoopMatMulAdd;
                stats.coop_mul_count += 1;
            } else if (op == spv.Op.group_non_uniform_any) {
                stats.sg_any_count += 1;
            } else if (op == spv.Op.group_non_uniform_shuffle_xor) {
                stats.sg_shuffle_xor_count += 1;
            } else if (op == 77) {
                stats.vec_extract_dyn_count += 1;
            } else if (op == spv.Op.vec_times_scalar) {
                stats.vec_times_scalar_count += 1;
            } else if (op == spv.Op.dot) {
                stats.dot_count += 1;
            } else if (op == spv.Op.u_mod) {
                stats.umod_count += 1;
                if (in_loop[bi]) stats.umod_in_loops += 1;
            }
            pos += wc;
        }
    }
    // Verify every operand in reachable blocks is strictly dominated by its definition.
    for (0..num_blks) |bi| {
        if (!visited[bi]) continue;
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[pos .. pos + wc];
            if (op == spv.Op.store and wc >= 3) {
                const pty = res_type[inst[1]];
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[ptr_pointee[pty]]) {
                    stats.wg_v4u32_stores += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                    if (is_v4u32[ptr_pointee[pty]]) {
                        stats.psb_v4u32_stores += 1;
                    } else if (is_v4f32[ptr_pointee[pty]]) {
                        stats.psb_v4f32_stores += 1;
                    } else if (is_v2u32[ptr_pointee[pty]]) {
                        stats.psb_v2u32_stores += 1;
                    }
                }
            } else if (op == spv.Op.load and wc >= 4) {
                const pty = res_type[inst[3]];
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[ptr_pointee[pty]]) {
                    stats.wg_v4u32_loads += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                    if (is_v4u32[ptr_pointee[pty]]) {
                        stats.psb_v4u32_loads += 1;
                    } else if (is_v4f32[ptr_pointee[pty]]) {
                        stats.psb_v4f32_loads += 1;
                    }
                }
            } else if (op == spv.Op.coop_mat_load_khr and wc >= 6) {
                const pty = res_type[inst[3]];
                const pt = ptr_pointee[pty];
                if (!(is_scalar[pt] or is_vector[pt])) return error.InvalidCoopMatPointerType;
                if (ptr_sc[pty] != spv.StorageClass.workgroup and ptr_sc[pty] != spv.StorageClass.storage_buffer and ptr_sc[pty] != spv.StorageClass.physical_storage_buffer) {
                    return error.InvalidCoopMatStorageClass;
                }
                const pt_bytes = type_size[pt];
                if (pt_bytes < 2 or pt_bytes > 16 or (pt_bytes & (pt_bytes - 1)) != 0) return error.InvalidCoopMatPointerAlignment;
                const stride_val = const_u32[inst[5]];
                if (stride_val != 0 and ((stride_val * pt_bytes) % 16) != 0) return error.InvalidCoopMatStrideAlignment;
                if (wc >= 7 and (inst[6] & spv.MemoryOperands.aligned) != 0) {
                    if (wc < 8 or inst[7] < pt_bytes or (inst[7] & (inst[7] - 1)) != 0) return error.InvalidCoopMatAlignment;
                }
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[pt]) {
                    stats.coop_load_v4u32_count += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.workgroup and is_u32[pt]) {
                    stats.coop_load_u32_count += 1;
                }
            } else if (op == spv.Op.coop_mat_store_khr and wc >= 5) {
                const pty = res_type[inst[1]];
                const pt = ptr_pointee[pty];
                if (!(is_scalar[pt] or is_vector[pt])) return error.InvalidCoopMatPointerType;
                if (ptr_sc[pty] != spv.StorageClass.workgroup and ptr_sc[pty] != spv.StorageClass.storage_buffer and ptr_sc[pty] != spv.StorageClass.physical_storage_buffer) {
                    return error.InvalidCoopMatStorageClass;
                }
                const pt_bytes = type_size[pt];
                if (pt_bytes < 2 or pt_bytes > 16 or (pt_bytes & (pt_bytes - 1)) != 0) return error.InvalidCoopMatPointerAlignment;
                const stride_val = const_u32[inst[4]];
                if (stride_val != 0 and ((stride_val * pt_bytes) % 16) != 0) return error.InvalidCoopMatStrideAlignment;
                if (wc >= 6 and (inst[5] & spv.MemoryOperands.aligned) != 0) {
                    if (wc < 7 or inst[6] < pt_bytes or (inst[6] & (inst[6] - 1)) != 0) return error.InvalidCoopMatAlignment;
                }
                if (ptr_sc[pty] == spv.StorageClass.workgroup and is_v4u32[pt]) {
                    stats.coop_store_v4u32_count += 1;
                } else if (ptr_sc[pty] == spv.StorageClass.workgroup and is_u32[pt]) {
                    stats.coop_store_u32_count += 1;
                }
            }
            var first_op: usize = 0;
            var last_op: usize = 0;
            switch (op) {
                spv.Op.label, spv.Op.variable, spv.Op.branch, spv.Op.ret, spv.Op.selection_merge, spv.Op.loop_merge => {},
                spv.Op.branch_conditional => {
                    first_op = 1;
                    last_op = 2;
                },
                spv.Op.store => {
                    first_op = 1;
                    last_op = 3;
                },
                spv.Op.load => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.ext_inst => {
                    first_op = 5;
                    last_op = wc;
                },
                spv.Op.composite_extract => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.composite_insert => {
                    first_op = 3;
                    last_op = 5;
                },
                spv.Op.control_barrier => {
                    first_op = 1;
                    last_op = 4;
                },
                spv.Op.group_non_uniform_f_add,
                spv.Op.group_non_uniform_i_add,
                spv.Op.group_non_uniform_f_max,
                spv.Op.group_non_uniform_f_min,
                spv.Op.group_non_uniform_u_max,
                spv.Op.group_non_uniform_u_min,
                => {
                    first_op = 5;
                    last_op = 6;
                },
                spv.Op.group_non_uniform_shuffle,
                spv.Op.group_non_uniform_shuffle_xor,
                spv.Op.group_non_uniform_shuffle_up,
                spv.Op.group_non_uniform_shuffle_down,
                spv.Op.group_non_uniform_broadcast,
                => {
                    first_op = 4;
                    last_op = 6;
                },
                spv.Op.group_non_uniform_any,
                spv.Op.group_non_uniform_all,
                spv.Op.group_non_uniform_ballot,
                spv.Op.group_non_uniform_broadcast_first,
                => {
                    first_op = 4;
                    last_op = 5;
                },
                spv.Op.coop_mat_load_khr => {
                    first_op = 3;
                    last_op = @min(wc, 6);
                },
                spv.Op.coop_mat_store_khr => {
                    first_op = 1;
                    last_op = @min(wc, 5);
                },
                spv.Op.coop_mat_mul_add_khr => {
                    first_op = 3;
                    last_op = 6;
                },
                else => {
                    if (wc > 3) {
                        first_op = 3;
                        last_op = wc;
                    }
                },
            }
            var oi = first_op;
            while (oi < last_op) : (oi += 1) {
                const oid = inst[oi];
                if (oid >= bound) return error.IdOutOfBound;
                if (global_def[oid]) continue;
                const dblk = def_blk[oid];
                if (dblk < 0) return error.UndefinedOperand;
                const db: usize = @intCast(dblk);
                if (db == bi) {
                    if (def_pos[oid] >= pos) return error.UseBeforeDefInBlock;
                } else {
                    const is_dom = (dom[bi * dom_words + db / 64] & (@as(u64, 1) << @intCast(db & 63))) != 0;
                    if (!is_dom) return error.NonDominatingUse;
                }
            }
            pos += wc;
        }
    }
    if (expect_coop_mat) {
        if (!seen_coop_cap or stats.coop_load_count == 0 or stats.coop_store_count == 0 or stats.coop_mul_count == 0) {
            return error.MissingCoopMatOps;
        }
    }
    return stats;
}

pub const spirv_val_c_io = struct {
    const FILE = anyopaque;
    pub extern "c" fn fopen(path: [*:0]const u8, mode: [*:0]const u8) ?*FILE;
    pub extern "c" fn fwrite(ptr: *const anyopaque, size: usize, nmemb: usize, stream: *FILE) usize;
    pub extern "c" fn fclose(stream: *FILE) c_int;
    pub extern "c" fn remove(path: [*:0]const u8) c_int;
    pub extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
    pub extern "c" fn system(command: [*:0]const u8) c_int;
};

pub fn findSpirvValPath(a: std.mem.Allocator) !?[]u8 {
    if (@import("builtin").os.tag == .windows) return null;
    if (std.c.getenv("SPIRV_VAL")) |sv| {
        const s = std.mem.span(sv);
        if (s.len > 0 and spirv_val_c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
    };
    for (candidates) |path| {
        if (spirv_val_c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (spirv_val_c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (spirv_val_c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}
