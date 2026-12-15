//! A test-side structural check of a SPIR-V module: header, ids, types and every instruction kernels_ops emits.
const kernels_ops = @import("kernels_ops.zig");
const spv = @import("spv.zig");
const std = @import("std");

pub fn verifyKernelModule(words: []const u32) !void {
    try spv.validateModule(words);
    const a = std.testing.allocator;
    const bound = words[3];

    var id_type = std.AutoHashMap(u32, u32).init(a);
    defer id_type.deinit();
    var ptr_pointee = std.AutoHashMap(u32, u32).init(a);
    defer ptr_pointee.deinit();
    var ptr_sc = std.AutoHashMap(u32, u32).init(a);
    defer ptr_sc.deinit();
    var global_defs = std.AutoHashMap(u32, void).init(a);
    defer global_defs.deinit();
    var iface_vars = std.AutoHashMap(u32, void).init(a);
    defer iface_vars.deinit();
    var global_vars = std.AutoHashMap(u32, u32).init(a);
    defer global_vars.deinit();
    var bool_ty_id: u32 = 0;

    const Block = struct {
        label: u32,
        start_word: usize,
        end_word: usize,
        succs: [2]u32 = .{ 0, 0 },
        succ_count: u8 = 0,
    };
    var blocks: std.ArrayList(Block) = .empty;
    defer blocks.deinit(a);
    var lbl_to_blk = std.AutoHashMap(u32, usize).init(a);
    defer lbl_to_blk.deinit();

    var pos: usize = 5;
    var in_func = false;
    var cur_blk: ?usize = null;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        const inst = words[pos .. pos + wc];

        if (!in_func) {
            switch (op) {
                spv.Op.entry_point => {
                    var idx: usize = 3;
                    while (idx < wc) : (idx += 1) {
                        const w = inst[idx];
                        if ((w & 0xFF) == 0 or ((w >> 8) & 0xFF) == 0 or ((w >> 16) & 0xFF) == 0 or ((w >> 24) & 0xFF) == 0) {
                            idx += 1;
                            break;
                        }
                    }
                    while (idx < wc) : (idx += 1) {
                        try iface_vars.put(inst[idx], {});
                    }
                },
                spv.Op.type_bool => {
                    const id = inst[1];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    bool_ty_id = id;
                },
                spv.Op.ext_inst_import,
                spv.Op.type_void,
                spv.Op.type_int,
                spv.Op.type_float,
                spv.Op.type_vector,
                spv.Op.type_array,
                spv.Op.type_runtime_array,
                spv.Op.type_struct,
                spv.Op.type_function,
                => {
                    const id = inst[1];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                },
                spv.Op.type_pointer => {
                    const id = inst[1];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    try ptr_sc.put(id, inst[2]);
                    try ptr_pointee.put(id, inst[3]);
                },
                spv.Op.constant_true,
                spv.Op.constant_false,
                spv.Op.constant,
                spv.Op.constant_composite,
                spv.Op.constant_null,
                => {
                    const id = inst[2];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    try id_type.put(id, inst[1]);
                },
                spv.Op.variable => {
                    const id = inst[2];
                    try std.testing.expect(id > 0 and id < bound);
                    try std.testing.expect(!global_defs.contains(id));
                    try global_defs.put(id, {});
                    try id_type.put(id, inst[1]);
                    try global_vars.put(id, inst[3]);
                },
                spv.Op.function => {
                    const id = inst[2];
                    try std.testing.expect(id > 0 and id < bound);
                    try global_defs.put(id, {});
                    in_func = true;
                },
                else => {},
            }
        } else {
            if (op == spv.Op.function_end) {
                if (cur_blk) |bi| blocks.items[bi].end_word = pos;
                cur_blk = null;
                in_func = false;
            } else if (op == spv.Op.label) {
                if (cur_blk) |bi| blocks.items[bi].end_word = pos;
                const bi = blocks.items.len;
                try blocks.append(a, .{ .label = inst[1], .start_word = pos + wc, .end_word = pos + wc });
                try std.testing.expect(!lbl_to_blk.contains(inst[1]));
                try lbl_to_blk.put(inst[1], bi);
                cur_blk = bi;
            } else if (cur_blk) |bi| {
                if (op == spv.Op.branch) {
                    blocks.items[bi].succs[0] = inst[1];
                    blocks.items[bi].succ_count = 1;
                } else if (op == spv.Op.branch_conditional) {
                    blocks.items[bi].succs[0] = inst[2];
                    blocks.items[bi].succs[1] = inst[3];
                    blocks.items[bi].succ_count = 2;
                }
            }
        }
        pos += wc;
    }

    const nblk = blocks.items.len;
    try std.testing.expect(nblk > 0);
    for (blocks.items) |blk| {
        for (0..blk.succ_count) |si| {
            try std.testing.expect(lbl_to_blk.contains(blk.succs[si]));
        }
    }

    // Compute reachable blocks and dominator bitsets via Cooper-Harvey-Kennedy fixed point
    const words_per_set = (nblk + 63) / 64;
    const dom = try a.alloc(u64, nblk * words_per_set);
    defer a.free(dom);
    const reach = try a.alloc(bool, nblk);
    defer a.free(reach);
    @memset(reach, false);

    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(a);
    reach[0] = true;
    try queue.append(a, 0);
    var qh: usize = 0;
    while (qh < queue.items.len) : (qh += 1) {
        const bi = queue.items[qh];
        for (0..blocks.items[bi].succ_count) |si| {
            const nxt = lbl_to_blk.get(blocks.items[bi].succs[si]).?;
            if (!reach[nxt]) {
                reach[nxt] = true;
                try queue.append(a, nxt);
            }
        }
    }

    for (0..nblk) |bi| {
        const row = dom[bi * words_per_set ..][0..words_per_set];
        if (bi == 0) {
            @memset(row, 0);
            row[0] = 1;
        } else {
            @memset(row, ~@as(u64, 0));
        }
    }

    const tmp_set = try a.alloc(u64, words_per_set);
    defer a.free(tmp_set);
    var changed = true;
    while (changed) {
        changed = false;
        for (1..nblk) |bi| {
            if (!reach[bi]) continue;
            @memset(tmp_set, ~@as(u64, 0));
            var has_pred = false;
            for (0..nblk) |pi| {
                if (!reach[pi]) continue;
                var is_pred = false;
                for (0..blocks.items[pi].succ_count) |si| {
                    if (lbl_to_blk.get(blocks.items[pi].succs[si]).? == bi) is_pred = true;
                }
                if (is_pred) {
                    has_pred = true;
                    const prow = dom[pi * words_per_set ..][0..words_per_set];
                    for (0..words_per_set) |wi| tmp_set[wi] &= prow[wi];
                }
            }
            if (!has_pred) continue;
            tmp_set[bi / 64] |= (@as(u64, 1) << @intCast(bi % 64));
            const row = dom[bi * words_per_set ..][0..words_per_set];
            for (0..words_per_set) |wi| {
                if (row[wi] != tmp_set[wi]) {
                    row[wi] = tmp_set[wi];
                    changed = true;
                }
            }
        }
    }

    // Pass 1 over function blocks: record every SSA def block, instruction index, and result type
    const DefSite = struct { blk: usize, ord: usize };
    var def_site = std.AutoHashMap(u32, DefSite).init(a);
    defer def_site.deinit();

    for (blocks.items, 0..) |blk, bi| {
        var wp = blk.start_word;
        var ord: usize = 0;
        while (wp < blk.end_word) : (ord += 1) {
            const hdr = words[wp];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[wp .. wp + wc];
            const has_res = switch (op) {
                spv.Op.store,
                spv.Op.control_barrier,
                spv.Op.memory_barrier,
                spv.Op.loop_merge,
                spv.Op.selection_merge,
                spv.Op.branch,
                spv.Op.branch_conditional,
                spv.Op.ret,
                spv.Op.unreachable_op,
                => false,
                else => true,
            };
            if (has_res) {
                const ty_id = inst[1];
                const res_id = inst[2];
                try std.testing.expect(global_defs.contains(ty_id));
                try std.testing.expect(res_id > 0 and res_id < bound);
                try std.testing.expect(!global_defs.contains(res_id));
                try std.testing.expect(!def_site.contains(res_id));
                try def_site.put(res_id, .{ .blk = bi, .ord = ord });
                try id_type.put(res_id, ty_id);
            }
            wp += wc;
        }
    }

    // Pass 2 over reachable blocks: verify every SSA operand is dominated and type-consistent
    for (blocks.items, 0..) |blk, bi| {
        if (!reach[bi]) continue;
        const dom_row = dom[bi * words_per_set ..][0..words_per_set];
        var wp = blk.start_word;
        var ord: usize = 0;
        while (wp < blk.end_word) : (ord += 1) {
            const hdr = words[wp];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            const inst = words[wp .. wp + wc];

            var ops_buf: [16]u32 = undefined;
            var ops_len: usize = 0;
            switch (op) {
                spv.Op.variable, spv.Op.ret, spv.Op.unreachable_op, spv.Op.branch => {},
                spv.Op.selection_merge => try std.testing.expect(lbl_to_blk.contains(inst[1])),
                spv.Op.loop_merge => {
                    try std.testing.expect(lbl_to_blk.contains(inst[1]));
                    try std.testing.expect(lbl_to_blk.contains(inst[2]));
                },
                spv.Op.branch_conditional => {
                    ops_buf[0] = inst[1];
                    ops_len = 1;
                    try std.testing.expectEqual(id_type.get(inst[1]).?, bool_ty_id);
                },
                spv.Op.load => {
                    ops_buf[0] = inst[3];
                    ops_len = 1;
                    const pty = id_type.get(inst[3]).?;
                    try std.testing.expectEqual(ptr_pointee.get(pty).?, inst[1]);
                    if (ptr_sc.get(pty).? == spv.StorageClass.physical_storage_buffer) {
                        try std.testing.expect(wc >= 6);
                        try std.testing.expect((inst[4] & spv.MemoryOperands.aligned) != 0);
                        try std.testing.expect(inst[5] >= 2);
                    }
                },
                spv.Op.store => {
                    ops_buf[0] = inst[1];
                    ops_buf[1] = inst[2];
                    ops_len = 2;
                    const pty = id_type.get(inst[1]).?;
                    try std.testing.expectEqual(ptr_pointee.get(pty).?, id_type.get(inst[2]).?);
                    if (ptr_sc.get(pty).? == spv.StorageClass.physical_storage_buffer) {
                        try std.testing.expect(wc >= 5);
                        try std.testing.expect((inst[3] & spv.MemoryOperands.aligned) != 0);
                        try std.testing.expect(inst[4] >= 2);
                    }
                },
                spv.Op.control_barrier => {
                    ops_buf[0] = inst[1];
                    ops_buf[1] = inst[2];
                    ops_buf[2] = inst[3];
                    ops_len = 3;
                },
                spv.Op.ext_inst => {
                    try std.testing.expect(global_defs.contains(inst[3]));
                    for (inst[5..]) |arg| {
                        ops_buf[ops_len] = arg;
                        ops_len += 1;
                    }
                },
                spv.Op.composite_extract => {
                    ops_buf[0] = inst[3];
                    ops_len = 1;
                },
                spv.Op.group_non_uniform_f_add,
                spv.Op.group_non_uniform_i_add,
                spv.Op.group_non_uniform_f_max,
                spv.Op.group_non_uniform_f_min,
                spv.Op.group_non_uniform_u_max,
                spv.Op.group_non_uniform_u_min,
                => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[5];
                    ops_len = 2;
                    try std.testing.expectEqual(id_type.get(inst[5]).?, inst[1]);
                },
                spv.Op.group_non_uniform_shuffle_xor => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_buf[2] = inst[5];
                    ops_len = 3;
                    try std.testing.expectEqual(id_type.get(inst[4]).?, inst[1]);
                },
                spv.Op.select => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_buf[2] = inst[5];
                    ops_len = 3;
                    try std.testing.expectEqual(id_type.get(inst[3]).?, bool_ty_id);
                    try std.testing.expectEqual(id_type.get(inst[4]).?, inst[1]);
                    try std.testing.expectEqual(id_type.get(inst[5]).?, inst[1]);
                },
                spv.Op.i_add,
                spv.Op.i_sub,
                spv.Op.i_mul,
                spv.Op.u_div,
                spv.Op.u_mod,
                spv.Op.f_add,
                spv.Op.f_sub,
                spv.Op.f_mul,
                spv.Op.f_div,
                spv.Op.shift_left_logical,
                spv.Op.shift_right_logical,
                spv.Op.bitwise_and,
                spv.Op.bitwise_or,
                spv.Op.bitwise_xor,
                => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_len = 2;
                    try std.testing.expectEqual(id_type.get(inst[3]).?, inst[1]);
                    try std.testing.expectEqual(id_type.get(inst[4]).?, inst[1]);
                },
                spv.Op.i_equal,
                spv.Op.i_not_equal,
                spv.Op.u_less_than,
                spv.Op.u_less_than_equal,
                spv.Op.u_greater_than,
                spv.Op.u_greater_than_equal,
                spv.Op.f_ord_equal,
                spv.Op.f_ord_not_equal,
                spv.Op.f_ord_less_than,
                spv.Op.f_ord_less_than_equal,
                spv.Op.f_ord_greater_than,
                spv.Op.f_ord_greater_than_equal,
                spv.Op.logical_and,
                spv.Op.logical_or,
                => {
                    ops_buf[0] = inst[3];
                    ops_buf[1] = inst[4];
                    ops_len = 2;
                    try std.testing.expectEqual(id_type.get(inst[3]).?, id_type.get(inst[4]).?);
                },
                else => {
                    for (inst[3..]) |arg| {
                        ops_buf[ops_len] = arg;
                        ops_len += 1;
                    }
                },
            }

            for (ops_buf[0..ops_len]) |op_id| {
                if (global_vars.get(op_id)) |_| {
                    try std.testing.expect(iface_vars.contains(op_id));
                }
                if (global_defs.contains(op_id)) continue;
                const ds = def_site.get(op_id) orelse return error.UndefinedOperand;
                if (ds.blk == bi) {
                    try std.testing.expect(ds.ord < ord);
                } else {
                    const is_dom = ((dom_row[ds.blk / 64] >> @intCast(ds.blk % 64)) & 1) != 0;
                    try std.testing.expect(is_dom);
                }
            }
            wp += wc;
        }
    }
}
