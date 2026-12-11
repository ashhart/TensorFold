//! Part 14 of 34 of kernels_inkling2_prefill.zig: validateDeepModule.
const spv = @import("spv.zig");
const LOOP_CTRL_OUT_F16_BIT = @import("kernels_inkling2_prefill_01.zig").LOOP_CTRL_OUT_F16_BIT;
const ModuleStats = @import("kernels_inkling2_prefill_13.zig").ModuleStats;
const TypeKind = @import("kernels_inkling2_prefill_13.zig").TypeKind;
const checkSsaDominance = @import("kernels_inkling2_prefill_15.zig").checkSsaDominance;
const std = @import("kernels_inkling2_prefill_01.zig").std;

pub fn validateDeepModule(a: std.mem.Allocator, words: []const u32, expect_coop_mat: bool, expect_atomic_fadd: bool) !ModuleStats {
    try spv.validateModule(words);
    if (words.len < 5) return error.TooShort;
    if (words[0] != spv.MAGIC) return error.BadMagic;
    if (words[1] < spv.VERSION_1_5) return error.BadVersion;
    const bound = words[3];
    if (bound == 0 or bound > 262144) return error.BadBound;

    const type_kind = try a.alloc(TypeKind, bound);
    defer a.free(type_kind);
    @memset(type_kind, .unknown);

    const type_size = try a.alloc(u64, bound);
    defer a.free(type_size);
    @memset(type_size, 0);

    const type_bits = try a.alloc(u32, bound);
    defer a.free(type_bits);
    @memset(type_bits, 0);

    const type_elem = try a.alloc(u32, bound);
    defer a.free(type_elem);
    @memset(type_elem, 0);

    const type_vec_len = try a.alloc(u32, bound);
    defer a.free(type_vec_len);
    @memset(type_vec_len, 0);

    const ptr_pointee = try a.alloc(u32, bound);
    defer a.free(ptr_pointee);
    @memset(ptr_pointee, 0);

    const ptr_sc = try a.alloc(u32, bound);
    defer a.free(ptr_sc);
    @memset(ptr_sc, 0);

    const const_u32 = try a.alloc(u32, bound);
    defer a.free(const_u32);
    @memset(const_u32, 0);

    const global_def = try a.alloc(bool, bound);
    defer a.free(global_def);
    @memset(global_def, false);

    const id_type = try a.alloc(u32, bound);
    defer a.free(id_type);
    @memset(id_type, 0);

    const label_to_blk = try a.alloc(i32, bound);
    defer a.free(label_to_blk);
    @memset(label_to_blk, -1);

    var stats = ModuleStats{};
    var seen_coop_cap = false;
    var seen_coop_ext = false;
    var seen_atomic_cap = false;
    var seen_device_scope_cap = false;
    var seen_atomic_ext = false;
    var push_var_id: u32 = 0;
    var in_fn = false;
    var fn_start_pos: usize = 0;
    var fn_end_pos: usize = 0;

    var pos: usize = 5;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u32 = hdr & 0xFFFF;
        if (wc == 0 or pos + wc > words.len) return error.TruncatedInstruction;
        const inst = words[pos .. pos + wc];

        if (!in_fn) {
            switch (op) {
                spv.Op.capability => {
                    if (wc >= 2) {
                        if (inst[1] == spv.Cap.cooperative_matrix_khr) seen_coop_cap = true;
                        if (inst[1] == spv.Cap.atomic_float32_add_ext) seen_atomic_cap = true;
                        if (inst[1] == spv.Cap.vulkan_memory_model_device_scope) seen_device_scope_cap = true;
                    }
                },
                spv.Op.extension => {
                    const bytes = std.mem.sliceAsBytes(inst[1..]);
                    if (std.mem.indexOf(u8, bytes, "SPV_KHR_cooperative_matrix") != null) seen_coop_ext = true;
                    if (std.mem.indexOf(u8, bytes, "SPV_EXT_shader_atomic_float_add") != null) seen_atomic_ext = true;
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
                spv.Op.type_void => {
                    type_kind[inst[1]] = .void_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_bool => {
                    type_kind[inst[1]] = .bool_ty;
                    type_size[inst[1]] = 4;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_int => {
                    type_kind[inst[1]] = .int_ty;
                    type_bits[inst[1]] = inst[2];
                    type_size[inst[1]] = inst[2] / 8;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_float => {
                    type_kind[inst[1]] = .float_ty;
                    type_bits[inst[1]] = inst[2];
                    type_size[inst[1]] = inst[2] / 8;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_vector => {
                    type_kind[inst[1]] = .vec_ty;
                    type_elem[inst[1]] = inst[2];
                    type_vec_len[inst[1]] = inst[3];
                    type_size[inst[1]] = type_size[inst[2]] * inst[3];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_array => {
                    type_kind[inst[1]] = .arr_ty;
                    type_elem[inst[1]] = inst[2];
                    type_size[inst[1]] = type_size[inst[2]] * const_u32[inst[3]];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_struct => {
                    type_kind[inst[1]] = .struct_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_pointer => {
                    type_kind[inst[1]] = .ptr_ty;
                    ptr_sc[inst[1]] = inst[2];
                    ptr_pointee[inst[1]] = inst[3];
                    global_def[inst[1]] = true;
                },
                spv.Op.type_function => {
                    type_kind[inst[1]] = .fn_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.type_coop_mat_khr => {
                    if (wc != 7) return error.InvalidCoopMatType;
                    const elem_ty = inst[2];
                    const scope_val = const_u32[inst[3]];
                    const rows_val = const_u32[inst[4]];
                    const cols_val = const_u32[inst[5]];
                    const use_val = const_u32[inst[6]];
                    if (scope_val != spv.Scope.subgroup) return error.InvalidCoopMatScope;
                    if (rows_val != 16 or cols_val != 16) return error.InvalidCoopMatShape;
                    if (use_val == spv.CoopMatUse.matrix_a or use_val == spv.CoopMatUse.matrix_b) {
                        if (type_kind[elem_ty] != .float_ty or type_bits[elem_ty] != 16) return error.InvalidCoopMatElem;
                    } else if (use_val == spv.CoopMatUse.accumulator) {
                        if (type_kind[elem_ty] != .float_ty or type_bits[elem_ty] != 32) return error.InvalidCoopMatElem;
                    } else {
                        return error.InvalidCoopMatUse;
                    }
                    type_kind[inst[1]] = .coop_mat_ty;
                    type_elem[inst[1]] = elem_ty;
                    global_def[inst[1]] = true;
                },
                spv.Op.constant => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (wc == 4) {
                        const_u32[inst[2]] = inst[3];
                        if (type_kind[inst[1]] == .int_ty and type_bits[inst[1]] == 32) {
                            if (inst[3] == 0x6400_6400) stats.has_const_6400 = true;
                            if (inst[3] == 0xE400_E400) stats.has_const_e400 = true;
                            if (inst[3] == LOOP_CTRL_OUT_F16_BIT) stats.has_const_loop_f16_bit = true;
                        }
                    }
                },
                spv.Op.constant_true, spv.Op.constant_false, spv.Op.constant_composite, spv.Op.constant_null => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                },
                spv.Op.variable => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (inst[3] == spv.StorageClass.workgroup) {
                        const pt = ptr_pointee[inst[1]];
                        stats.lds_bytes += type_size[pt];
                        if (type_kind[pt] == .arr_ty) {
                            const et = type_elem[pt];
                            if (type_kind[et] == .vec_ty and type_vec_len[et] == 4 and type_kind[type_elem[et]] == .int_ty and type_bits[type_elem[et]] == 32) {
                                stats.wg_v4u32_arr_count += 1;
                            } else if (type_kind[et] == .float_ty and type_bits[et] == 16) {
                                stats.wg_f16_arr_count += 1;
                            }
                        }
                    } else if (inst[3] == spv.StorageClass.push_constant) {
                        push_var_id = inst[2];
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
    if (stats.lds_bytes > 32768) return error.LdsExceedsBudget;
    if (stats.local_x == 0 or stats.local_y == 0 or stats.local_z == 0) return error.MissingLocalSize;

    // Pass 2: Build basic blocks, CFG edges, iterative dominators, and check SSA dominance + CoopMat/alignment invariants.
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
        const op: u32 = hdr & 0xFFFF;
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

    // Reachability DFS + reverse postorder for dominator computation.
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
        const s0 = blk_succ0.items[u];
        const s1 = blk_succ1.items[u];
        if (s0 >= 0) {
            const v: usize = @intCast(s0);
            try preds_lists[v].append(a, u);
            if (!visited[v]) {
                visited[v] = true;
                try dfs_stack.append(a, v);
            }
        }
        if (s1 >= 0) {
            const v: usize = @intCast(s1);
            try preds_lists[v].append(a, u);
            if (!visited[v]) {
                visited[v] = true;
                try dfs_stack.append(a, v);
            }
        }
    }

    // Iterative bitset dominators (exact for arbitrary structured CFGs).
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

    // Record block + instruction index where each SSA id is defined.
    const def_blk = try a.alloc(i32, bound);
    defer a.free(def_blk);
    @memset(def_blk, -1);
    const def_pos = try a.alloc(usize, bound);
    defer a.free(def_pos);
    @memset(def_pos, 0);

    var seen_coop_store = false;
    for (0..num_blks) |bi| {
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];

            if (op == spv.Op.loop_merge) {
                if (wc >= 4 and (inst[3] & 0x2) != 0) stats.dont_unroll_loops += 1;
            } else if (op == spv.Op.ret) {
                stats.ret_count += 1;
            } else if (op == spv.Op.control_barrier) {
                stats.barrier_count += 1;
                if (wc >= 2 and const_u32[inst[1]] == spv.Scope.subgroup) stats.subgroup_barrier_count += 1;
                if (seen_coop_store and wc >= 2 and const_u32[inst[1]] == spv.Scope.workgroup) stats.epilogue_wg_barriers += 1;
            } else if (op == spv.Op.coop_mat_load_khr) {
                if (wc < 6) return error.InvalidCoopMatLoad;
                if (type_kind[inst[1]] != .coop_mat_ty) return error.InvalidCoopMatLoadType;
                const layout = const_u32[inst[4]];
                if (layout != spv.CoopMatLayout.row_major and layout != spv.CoopMatLayout.col_major) return error.InvalidCoopMatLayout;
                stats.coop_load_count += 1;
            } else if (op == spv.Op.coop_mat_store_khr) {
                if (wc < 5) return error.InvalidCoopMatStore;
                const layout = const_u32[inst[3]];
                if (layout != spv.CoopMatLayout.row_major and layout != spv.CoopMatLayout.col_major) return error.InvalidCoopMatLayout;
                stats.coop_store_count += 1;
                seen_coop_store = true;
            } else if (op == spv.Op.coop_mat_mul_add_khr) {
                if (wc < 6) return error.InvalidCoopMatMulAdd;
                if (type_kind[inst[1]] != .coop_mat_ty) return error.InvalidCoopMatMulType;
                stats.coop_mul_count += 1;
            } else if (op == spv.Op.ext_inst) {
                if (wc >= 5 and inst[4] == spv.Glsl.fma) {
                    const rt = inst[1];
                    if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 2 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 16) {
                        stats.v2f16_fma_count += 1;
                    }
                } else if (wc >= 5 and inst[4] == spv.Glsl.pack_half_2x16) {
                    stats.pack_half_2x16_count += 1;
                }
            } else if (op == spv.Op.access_chain) {
                if (push_var_id != 0 and wc >= 6 and inst[3] == push_var_id) {
                    const slot_val = const_u32[inst[5]];
                    if (slot_val > stats.max_push_slot) stats.max_push_slot = slot_val;
                }
            } else if (op == spv.Op.atomic_f_add_ext) {
                if (wc != 7) return error.InvalidAtomicFAdd;
                if (type_kind[inst[1]] != .float_ty or type_bits[inst[1]] != 32) return error.InvalidAtomicFAddType;
                if (const_u32[inst[4]] != spv.Scope.device) return error.InvalidAtomicFAddScope;
                stats.atomic_fadd_count += 1;
            } else if (op == spv.Op.convert_u_to_f) {
                stats.u_to_f_count += 1;
            } else if (op == spv.Op.load) {
                const rt = inst[1];
                if (wc >= 6 and (inst[4] & 0x2) != 0) {
                    const al = inst[5];
                    if (type_kind[rt] == .vec_ty and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                        if (type_vec_len[rt] == 4 and al == 16) stats.v4u32_align16_loads += 1;
                        if (type_vec_len[rt] == 4 and al == 8) stats.v4u32_align8_loads += 1;
                        if (type_vec_len[rt] == 2 and al == 8) stats.v2u32_align8_loads += 1;
                    }
                }
            }

            const has_res = switch (op) {
                spv.Op.label,
                spv.Op.store,
                spv.Op.branch,
                spv.Op.branch_conditional,
                spv.Op.selection_merge,
                spv.Op.loop_merge,
                spv.Op.control_barrier,
                spv.Op.ret,
                spv.Op.coop_mat_store_khr,
                => false,
                else => true,
            };
            if (has_res) {
                if (wc < 3) return error.MalformedResultInstruction;
                const rid = inst[2];
                if (rid >= bound) return error.IdOutOfBound;
                if (global_def[rid] or def_blk[rid] != -1) return error.DuplicateResultId;
                def_blk[rid] = @intCast(bi);
                def_pos[rid] = pos;
                id_type[rid] = inst[1];
            }
            pos += wc;
        }
    }

    // Verify every SSA operand in reachable blocks is dominated by its definition.
    try checkSsaDominance(.{ .words = words, .bound = bound, .type_kind = type_kind, .type_size = type_size, .type_bits = type_bits, .type_elem = type_elem, .type_vec_len = type_vec_len, .ptr_pointee = ptr_pointee, .ptr_sc = ptr_sc, .const_u32 = const_u32, .global_def = global_def, .id_type = id_type, .stats = &stats, .pos = &pos, .blk_starts = &blk_starts, .blk_ends = &blk_ends, .num_blks = num_blks, .visited = visited, .dom_words = dom_words, .dom = dom, .def_blk = def_blk, .def_pos = def_pos });

    if (expect_coop_mat) {
        if (!seen_coop_cap or !seen_coop_ext or stats.coop_load_count == 0 or stats.coop_store_count == 0 or stats.coop_mul_count == 0) {
            return error.MissingCoopMatOps;
        }
    }
    if (expect_atomic_fadd) {
        if (!seen_atomic_cap or !seen_device_scope_cap or !seen_atomic_ext or stats.atomic_fadd_count == 0) {
            return error.MissingAtomicFAddOps;
        }
    } else {
        if (seen_atomic_cap or seen_atomic_ext or stats.atomic_fadd_count != 0) {
            return error.UnexpectedAtomicFAddOps;
        }
    }
    return stats;
}
