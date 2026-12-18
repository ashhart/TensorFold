// Structural and spirv-val validation tests for kernels_inkling2_m4.
const std = @import("std");
const spv = @import("spv.zig");
const owner = @import("kernels_inkling2_m4.zig");
const TILE_M4 = owner.TILE_M4;
const GU_ROWS_PER_WG = owner.GU_ROWS_PER_WG;
const DOWN_ROWS_PER_WG = owner.DOWN_ROWS_PER_WG;
const buildInk2MoeBucketGemvGuSituF16M4 = owner.buildInk2MoeBucketGemvGuSituF16M4;
const buildInk2MoeBucketGemvDownF16InM4 = owner.buildInk2MoeBucketGemvDownF16InM4;
const validateWithKhronosSpirvVal = owner.validateWithKhronosSpirvVal;

pub const ModuleStats = struct {
    lds_bytes: u64 = 0,
    local_x: u32 = 0,
    local_y: u32 = 0,
    local_z: u32 = 0,
    barrier_count: u32 = 0,
    v4u32_align16_loads: u32 = 0,
    v4u32_align8_loads: u32 = 0,
    v2u32_align8_loads: u32 = 0,
    v4f32_loads: u32 = 0,
    unpack_half_2x16_count: u32 = 0,
    pack_half_2x16_count: u32 = 0,
    psb_u32_store_count: u32 = 0,
    psb_f16_store_count: u32 = 0,
    max_push_slot: u32 = 0,
    ret_count: u32 = 0,
};

const TypeKind = enum {
    unknown,
    void_ty,
    bool_ty,
    int_ty,
    float_ty,
    vec_ty,
    arr_ty,
    ptr_ty,
    fn_ty,
    struct_ty,
};

pub fn validateDeepModule(a: std.mem.Allocator, words: []const u32) !ModuleStats {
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
                spv.Op.constant => {
                    global_def[inst[2]] = true;
                    id_type[inst[2]] = inst[1];
                    if (wc == 4) const_u32[inst[2]] = inst[3];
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
        } else if (op == spv.Op.function_end) {
            fn_end_pos = pos;
            in_fn = false;
        }
        pos += wc;
    }

    if (fn_start_pos == 0 or fn_end_pos <= fn_start_pos) return error.MissingFunctionBody;
    if (stats.local_x == 0 or stats.local_y == 0 or stats.local_z == 0) return error.MissingLocalSize;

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
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];

            if (op == spv.Op.ret) {
                stats.ret_count += 1;
            } else if (op == spv.Op.control_barrier) {
                stats.barrier_count += 1;
            } else if (op == spv.Op.ext_inst) {
                if (wc >= 5 and inst[4] == spv.Glsl.unpack_half_2x16) {
                    stats.unpack_half_2x16_count += 1;
                } else if (wc >= 5 and inst[4] == spv.Glsl.pack_half_2x16) {
                    stats.pack_half_2x16_count += 1;
                }
            } else if (op == spv.Op.access_chain) {
                if (push_var_id != 0 and wc >= 6 and inst[3] == push_var_id) {
                    const slot_val = const_u32[inst[5]];
                    if (slot_val > stats.max_push_slot) stats.max_push_slot = slot_val;
                }
            } else if (op == spv.Op.load) {
                const rt = inst[1];
                if (wc >= 6 and (inst[4] & 0x2) != 0) {
                    const al = inst[5];
                    if (type_kind[rt] == .vec_ty and type_kind[type_elem[rt]] == .int_ty and type_bits[type_elem[rt]] == 32) {
                        if (type_vec_len[rt] == 4 and al == 16) stats.v4u32_align16_loads += 1;
                        if (type_vec_len[rt] == 4 and al == 8) stats.v4u32_align8_loads += 1;
                        if (type_vec_len[rt] == 2 and al == 8) stats.v2u32_align8_loads += 1;
                    } else if (type_kind[rt] == .vec_ty and type_vec_len[rt] == 4 and type_kind[type_elem[rt]] == .float_ty and type_bits[type_elem[rt]] == 32) {
                        stats.v4f32_loads += 1;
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

    for (0..num_blks) |bi| {
        if (!visited[bi]) continue;
        pos = blk_starts.items[bi];
        const end_p = blk_ends.items[bi];
        while (pos < end_p) {
            const hdr = words[pos];
            const wc: usize = hdr >> 16;
            const op: u32 = hdr & 0xFFFF;
            const inst = words[pos .. pos + wc];

            var first_op: usize = 0;
            var last_op: usize = 0;
            switch (op) {
                spv.Op.label, spv.Op.branch, spv.Op.selection_merge, spv.Op.loop_merge, spv.Op.ret, spv.Op.variable => {},
                spv.Op.branch_conditional => {
                    first_op = 1;
                    last_op = 2;
                },
                spv.Op.store => {
                    first_op = 1;
                    last_op = 3;
                    const pty = id_type[inst[1]];
                    if (type_kind[pty] == .ptr_ty and ptr_sc[pty] == spv.StorageClass.physical_storage_buffer) {
                        const pe = ptr_pointee[pty];
                        if (type_kind[pe] == .int_ty and type_bits[pe] == 32) {
                            stats.psb_u32_store_count += 1;
                        } else if (type_kind[pe] == .float_ty and type_bits[pe] == 16) {
                            stats.psb_f16_store_count += 1;
                        }
                    }
                },
                spv.Op.load => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.composite_extract => {
                    first_op = 3;
                    last_op = 4;
                },
                spv.Op.ext_inst => {
                    first_op = 5;
                    last_op = wc;
                },
                spv.Op.control_barrier => {
                    first_op = 1;
                    last_op = wc;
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

    return stats;
}

const c_io = struct {
    extern "c" fn access(path: [*:0]const u8, mode: c_int) c_int;
};

fn findSpirvValPath(a: std.mem.Allocator) !?[]u8 {
    if (@import("builtin").os.tag == .windows) return null;
    if (std.c.getenv("SPIRV_VAL")) |sv| {
        const s = std.mem.span(sv);
        if (s.len > 0 and c_io.access(sv, 1) == 0) return try a.dupe(u8, s);
    }
    const candidates = [_][:0]const u8{
        "/opt/homebrew/bin/spirv-val",
        "/usr/local/bin/spirv-val",
        "/usr/bin/spirv-val",
        "/opt/homebrew/share/android-commandlinetools/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val",
    };
    for (candidates) |path| {
        if (c_io.access(path.ptr, 1) == 0) return try a.dupe(u8, path);
    }
    if (std.c.getenv("HOME")) |home_env| {
        const full = try std.fmt.allocPrintSentinel(a, "{s}/Library/Android/sdk/ndk/27.1.12297006/shader-tools/darwin-x86_64/spirv-val", .{std.mem.span(home_env)}, 0);
        defer a.free(full);
        if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
    }
    if (std.c.getenv("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, std.mem.span(path_env), ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const full = try std.fmt.allocPrintSentinel(a, "{s}/spirv-val", .{dir}, 0);
            defer a.free(full);
            if (c_io.access(full.ptr, 1) == 0) return try a.dupe(u8, full);
        }
    }
    return null;
}

test "validate both wave 21 direct FP16 TILE_M=4 MoE GEMV SPIR-V modules" {
    const a = std.testing.allocator;
    const spirv_tool = try findSpirvValPath(a);
    defer if (spirv_tool) |p| a.free(p);

    try std.testing.expectEqual(@as(u32, 4), TILE_M4);
    try std.testing.expectEqual(@as(u32, 4), GU_ROWS_PER_WG);
    try std.testing.expectEqual(@as(u32, 8), DOWN_ROWS_PER_WG);

    const gu_words = try buildInk2MoeBucketGemvGuSituF16M4(a);
    defer a.free(gu_words);
    const gu_st = try validateDeepModule(a, gu_words);
    try std.testing.expectEqual(@as(u64, 0), gu_st.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), gu_st.barrier_count);
    try std.testing.expectEqual(@as(u32, 32), gu_st.local_x);
    try std.testing.expectEqual(@as(u32, 4), gu_st.local_y);
    try std.testing.expectEqual(@as(u32, 1), gu_st.local_z);
    try std.testing.expectEqual(@as(u32, 2), gu_st.ret_count);
    try std.testing.expectEqual(@as(u32, 6), gu_st.max_push_slot);
    try std.testing.expectEqual(@as(u32, 0), gu_st.v4f32_loads);
    try std.testing.expectEqual(@as(u32, 22), gu_st.v4u32_align16_loads);
    try std.testing.expectEqual(@as(u32, 0), gu_st.v4u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 0), gu_st.v2u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 84), gu_st.unpack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, 0), gu_st.pack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, TILE_M4), gu_st.psb_f16_store_count);
    try std.testing.expectEqual(@as(u32, 0), gu_st.psb_u32_store_count);
    try std.testing.expect(gu_words.len <= 14000);

    const dn_words = try buildInk2MoeBucketGemvDownF16InM4(a);
    defer a.free(dn_words);
    const dn_st = try validateDeepModule(a, dn_words);
    try std.testing.expectEqual(@as(u64, 0), dn_st.lds_bytes);
    try std.testing.expectEqual(@as(u32, 0), dn_st.barrier_count);
    try std.testing.expectEqual(@as(u32, 32), dn_st.local_x);
    try std.testing.expectEqual(@as(u32, 4), dn_st.local_y);
    try std.testing.expectEqual(@as(u32, 1), dn_st.local_z);
    try std.testing.expectEqual(@as(u32, 2), dn_st.ret_count);
    try std.testing.expectEqual(@as(u32, 5), dn_st.max_push_slot);
    try std.testing.expectEqual(@as(u32, 0), dn_st.v4f32_loads);
    try std.testing.expectEqual(@as(u32, 44), dn_st.v4u32_align16_loads);
    try std.testing.expectEqual(@as(u32, 3), dn_st.v4u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 1), dn_st.v2u32_align8_loads);
    try std.testing.expectEqual(@as(u32, 181), dn_st.unpack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, TILE_M4), dn_st.pack_half_2x16_count);
    try std.testing.expectEqual(@as(u32, TILE_M4), dn_st.psb_u32_store_count);
    try std.testing.expectEqual(@as(u32, TILE_M4 * 2), dn_st.psb_f16_store_count);
    try std.testing.expect(dn_words.len <= 18000);

    if (spirv_tool) |tool| {
        try validateWithKhronosSpirvVal(a, tool, "gu_situ_f16_m4", gu_words);
        try validateWithKhronosSpirvVal(a, tool, "down_f16_in_m4", dn_words);
    }
}
