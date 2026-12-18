//! Flash Next's tree branch pipeline through the production BF16 score wrappers, with TF_HIP_IDX_WMMA off and on.
const std = @import("std");
const rig = @import("rig.zig");
const fnx = @import("flashnext.zig");
const tree = @import("flashnext_tree.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const ptr = fnx.ptr;
const hip = @import("../root.zig");
const wmma = @import("../launches/flashnext_wmma.zig");

test "tree branch pooling, scores, selection, attention and kept state through the bf16 score wrappers match serial runs" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    const kernels = @import("../kernels.zig");
    const chip = @import("../caps.zig").Caps.of(kernels.arch).?;
    var def = try hip.Launcher.load(&t.r, .{}, kernels.images);
    defer def.unload();
    try std.testing.expect(!def.fnx_tree.has_wmma);
    // The rig's `on` launcher carries the opt-in; it takes WMMA wherever the chip has matrix units.
    try std.testing.expectEqual(chip.matrix != .none, t.on.fnx_tree.has_wmma);
    const launchers = [_]*const hip.Launcher{ &def, &t.on };
    const rows = tree.test_parents.len;
    const heads = 16;
    const kv_heads = 2;
    const hd = 256;
    const idx_heads = 4;
    const di = 128;
    const ratio = 4;
    const top = 4;
    const pos0 = 22; // committed blocks end at 5 and the branches cross blocks 5 and 6
    const cap = 64;
    const nb = cap / ratio;
    const extra_blocks = (rows + ratio - 1) / ratio;
    const key_stride = top * ratio + ratio;
    const parts = 16;
    const kind = t.kind();
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, hd)));
    comptime std.debug.assert(rows <= 16); // every tree call is eligible for the small-row kernel
    comptime std.debug.assert((pos0 + 2) / ratio > pos0 / ratio); // a branch's second row scores a tree-pooled block

    var tab: [rows][tree.stride]i32 = undefined;
    tree.makeTreeTable(&tree.test_parents, &tab);
    var pos: [rows]i32 = undefined;
    var ends: [rows]i32 = undefined;
    var complete: [rows]i32 = undefined;
    for (0..rows) |r| {
        const depth: usize = @intCast(tab[r][1]);
        pos[r] = @intCast(pos0 + depth);
        ends[r] = @intCast(pos0 + depth + 1);
        complete[r] = @intCast((pos0 + depth + 1) / ratio);
    }

    var rng: rig.Rng = .{ .state = 0x7181 };
    const q_h = try gpa.alloc(f32, rows * heads * hd);
    defer gpa.free(q_h);
    for (q_h) |*x| x.* = rng.unit() * 0.5;
    // Index queries hold activation words, as the production qkRope output does, so the BF16 wrappers round nothing.
    const iq_words = try fnx.acts(t, &rng, rows * idx_heads * di, 0.5);
    defer gpa.free(iq_words);
    const iq_h = try gpa.alloc(f32, rows * idx_heads * di);
    defer gpa.free(iq_h);
    for (iq_h, iq_words) |*x, w| x.* = fnx.value(t, w);
    const ik_norm_h = try gpa.alloc(f32, di);
    defer gpa.free(ik_norm_h);
    for (ik_norm_h) |*x| x.* = 0.5 + rng.unit() * 0.5;

    const kv_bytes = kv_heads * cap * hd * 2;
    const raw_bytes = cap * di * 2;
    const pooled_bytes = (cap / ratio + 1) * di * 2;
    const sparse_bytes = 2 * kv_bytes + raw_bytes + pooled_bytes;
    const k_init = try fnx.acts(t, &rng, kv_heads * cap * hd, 0.5);
    defer gpa.free(k_init);
    const v_init = try fnx.acts(t, &rng, kv_heads * cap * hd, 0.5);
    defer gpa.free(v_init);
    const raw_init = try fnx.acts(t, &rng, cap * di, 0.5);
    defer gpa.free(raw_init);

    var d_ik_norm = try t.upload(ik_norm_h);
    defer d_ik_norm.free();
    var d_q = try t.upload(q_h);
    defer d_q.free();
    var d_iq = try t.upload(iq_h);
    defer d_iq.free();
    var d_tab = try t.upload(std.mem.sliceAsBytes(&tab));
    defer d_tab.free();
    var d_pos = try t.upload(&pos);
    defer d_pos.free();
    var d_ends = try t.upload(&ends);
    defer d_ends.free();
    var d_complete = try t.upload(&complete);
    defer d_complete.free();
    var d_row_pooled = try t.alloc(rows * extra_blocks * di * 2);
    defer d_row_pooled.free();
    var d_scores = try t.alloc(rows * nb * 4);
    defer d_scores.free();
    var d_list = try t.alloc(rows * key_stride * 4);
    defer d_list.free();
    var d_counts = try t.alloc(rows * 4);
    defer d_counts.free();
    var d_flags = try t.alloc(rows * 4);
    defer d_flags.free();
    var d_po = try t.alloc(rows * heads * parts * hd * 4);
    defer d_po.free();
    var d_pm = try t.alloc(rows * heads * parts * 2 * 4);
    defer d_pm.free();
    var d_att = try t.alloc(rows * heads * hd * 4);
    defer d_att.free();
    const st = t.stream.handle;
    var tree_blocks: usize = 0;
    var wmma_runs: usize = 0;

    for (launchers) |l| {
        var mem = try t.alloc(sparse_bytes);
        defer mem.free();
        try mem.fill8(0);
        try mem.upload(0, std.mem.sliceAsBytes(k_init));
        try mem.upload(kv_bytes, std.mem.sliceAsBytes(v_init));
        try mem.upload(2 * kv_bytes, std.mem.sliceAsBytes(raw_init));
        const k_ptr = at(mem);
        const v_ptr = k_ptr + kv_bytes;
        const raw_ptr = k_ptr + 2 * kv_bytes;
        const pooled_ptr = raw_ptr + raw_bytes;
        const call: wmma.Call = .{ .fuse = l.fuse, .has_wmma = l.fnx_tree.has_wmma, .kind = kind, .rows = rows, .heads = idx_heads, .dims = di, .q = at(d_iq), .pooled = pooled_ptr, .row_pooled = at(d_row_pooled), .ratio = ratio };
        if (wmma.tree(call) == .small) wmma_runs += 1;
        try l.fn_idx_pool(@ptrFromInt(raw_ptr), @ptrFromInt(pooled_ptr), ptr(?[*]const f32, d_ik_norm), kind, 0, pos0 / ratio, di, ratio, 64, 1e7, 1e-6, st);
        try d_scores.fill8(0);
        try l.fn_idx_pool_tree(@ptrFromInt(raw_ptr), ptr(?*anyopaque, d_row_pooled), ptr(?[*]const f32, d_ik_norm), ptr(?[*]const c_int, d_tab), ptr(?[*]const c_int, d_pos), ptr(?[*]const c_int, d_complete), kind, rows, di, ratio, 64, 1e7, 1e-6, extra_blocks, st);
        try l.fn_idx_scores_tree_bf16(ptr(?[*]const f32, d_iq), @ptrFromInt(pooled_ptr), ptr(?*const anyopaque, d_row_pooled), ptr(?[*]const c_int, d_pos), ptr(?[*]const c_int, d_complete), ptr(?[*]f32, d_scores), kind, rows, idx_heads, di, nb, nb, top, ratio, extra_blocks, st);
        try t.stream.synchronize();
        const got_scores = try rig.download(u32, d_scores);
        defer gpa.free(got_scores);
        try l.fn_idx_select(ptr(?[*]const f32, d_scores), nb, ptr(?[*]const c_int, d_complete), ptr(?[*]const c_int, d_ends), ptr(?[*]c_int, d_list), key_stride, ptr(?[*]c_int, d_counts), ptr(?[*]c_int, d_flags), rows, top, ratio, st);
        try t.stream.synchronize();
        const got_pooled = try rig.download(u16, d_row_pooled);
        defer gpa.free(got_pooled);
        const got_list = try rig.download(i32, d_list);
        defer gpa.free(got_list);
        const got_counts = try rig.download(i32, d_counts);
        defer gpa.free(got_counts);
        const got_flags = try rig.download(i32, d_flags);
        defer gpa.free(got_flags);
        try l.fn_sparse_attention_tree(ptr(?[*]const f32, d_q), @ptrFromInt(k_ptr), @ptrFromInt(v_ptr), kind, ptr(?[*]const c_int, d_list), key_stride, ptr(?[*]const c_int, d_counts), ptr(?[*]const c_int, d_flags), ptr(?[*]f32, d_po), ptr(?[*]f32, d_pm), ptr(?[*]f32, d_att), rows, heads, kv_heads, hd, cap, scale, parts, ptr(?[*]const c_int, d_tab), ptr(?[*]const c_int, d_pos), st);
        try t.stream.synchronize();
        const got_att = try rig.download(u32, d_att);
        defer gpa.free(got_att);

        // Each branch as a serial run on a linear cache, through the same launcher's plain BF16 wrapper.
        for (tree.test_branches) |branch| {
            const bn = branch.len;
            const rk = try gpa.dupe(u16, k_init);
            defer gpa.free(rk);
            const rv = try gpa.dupe(u16, v_init);
            defer gpa.free(rv);
            const rraw = try gpa.dupe(u16, raw_init);
            defer gpa.free(rraw);
            const rq = try gpa.alloc(f32, bn * heads * hd);
            defer gpa.free(rq);
            const riq = try gpa.alloc(f32, bn * idx_heads * di);
            defer gpa.free(riq);
            var rends: [rows]i32 = undefined;
            var rcomp: [rows]i32 = undefined;
            for (branch, 0..) |r, i| {
                for (0..kv_heads) |h| {
                    @memcpy(rk[(h * cap + pos0 + i) * hd ..][0..hd], k_init[(h * cap + pos0 + r) * hd ..][0..hd]);
                    @memcpy(rv[(h * cap + pos0 + i) * hd ..][0..hd], v_init[(h * cap + pos0 + r) * hd ..][0..hd]);
                }
                @memcpy(rraw[(pos0 + i) * di ..][0..di], raw_init[(pos0 + r) * di ..][0..di]);
                @memcpy(rq[i * heads * hd ..][0 .. heads * hd], q_h[r * heads * hd ..][0 .. heads * hd]);
                @memcpy(riq[i * idx_heads * di ..][0 .. idx_heads * di], iq_h[r * idx_heads * di ..][0 .. idx_heads * di]);
                rends[i] = @intCast(pos0 + i + 1);
                rcomp[i] = @intCast((pos0 + i + 1) / ratio);
            }
            var d_rk = try t.upload(rk);
            defer d_rk.free();
            var d_rv = try t.upload(rv);
            defer d_rv.free();
            var d_rraw = try t.upload(rraw);
            defer d_rraw.free();
            var d_rpooled = try t.alloc(pooled_bytes);
            defer d_rpooled.free();
            try d_rpooled.fill8(0);
            try l.fn_idx_pool(ptr(?*const anyopaque, d_rraw), ptr(?*anyopaque, d_rpooled), ptr(?[*]const f32, d_ik_norm), kind, 0, @intCast((pos0 + bn) / ratio), di, ratio, 64, 1e7, 1e-6, st);
            var d_rq = try t.upload(rq);
            defer d_rq.free();
            var d_riq = try t.upload(riq);
            defer d_riq.free();
            var d_re = try t.upload(rends[0..bn]);
            defer d_re.free();
            var d_rc = try t.upload(rcomp[0..bn]);
            defer d_rc.free();
            var d_ratt = try t.alloc(bn * heads * hd * 4);
            defer d_ratt.free();
            try d_scores.fill8(0);
            try l.fn_idx_scores_bf16(ptr(?[*]const f32, d_riq), ptr(?*const anyopaque, d_rpooled), ptr(?[*]const c_int, d_rc), ptr(?[*]f32, d_scores), kind, @intCast(bn), idx_heads, di, nb, nb, top, st);
            try t.stream.synchronize();
            const ref_scores = try rig.download(u32, d_scores);
            defer gpa.free(ref_scores);
            try l.fn_idx_select(ptr(?[*]const f32, d_scores), nb, ptr(?[*]const c_int, d_rc), ptr(?[*]const c_int, d_re), ptr(?[*]c_int, d_list), key_stride, ptr(?[*]c_int, d_counts), ptr(?[*]c_int, d_flags), @intCast(bn), top, ratio, st);
            try t.stream.synchronize();
            const ref_pooled = try rig.download(u16, d_rpooled);
            defer gpa.free(ref_pooled);
            const ref_list = try rig.download(i32, d_list);
            defer gpa.free(ref_list);
            const ref_counts = try rig.download(i32, d_counts);
            defer gpa.free(ref_counts);
            const ref_flags = try rig.download(i32, d_flags);
            defer gpa.free(ref_flags);
            try l.fn_sparse_attention(ptr(?[*]const f32, d_rq), ptr(?*const anyopaque, d_rk), ptr(?*const anyopaque, d_rv), kind, ptr(?[*]const c_int, d_list), key_stride, ptr(?[*]const c_int, d_counts), ptr(?[*]const c_int, d_flags), ptr(?[*]f32, d_po), ptr(?[*]f32, d_pm), ptr(?[*]f32, d_ratt), @intCast(bn), heads, kv_heads, hd, cap, scale, parts, st);
            try t.stream.synchronize();
            const ref_att = try rig.download(u32, d_ratt);
            defer gpa.free(ref_att);
            for (branch, 0..) |r, i| {
                const n: usize = @intCast(rcomp[i]);
                // Blocks past the committed ones are pooled along the row's own path, one slot per extra block.
                for (pos0 / ratio..n) |b| {
                    const slot = r * extra_blocks + (b - pos0 / ratio);
                    try std.testing.expectEqualSlices(u16, ref_pooled[b * di ..][0..di], got_pooled[slot * di ..][0..di]);
                    tree_blocks += 1;
                }
                try std.testing.expectEqualSlices(u32, ref_scores[i * nb ..][0..n], got_scores[r * nb ..][0..n]);
                try std.testing.expectEqual(ref_counts[i], got_counts[r]);
                try std.testing.expectEqual(ref_flags[i], got_flags[r]);
                const kept: usize = @intCast(ref_counts[i]);
                try std.testing.expect(kept > 0 and kept <= key_stride);
                try std.testing.expectEqualSlices(i32, ref_list[i * key_stride ..][0..kept], got_list[r * key_stride ..][0..kept]);
                try std.testing.expectEqualSlices(u32, ref_att[i * heads * hd ..][0 .. heads * hd], got_att[r * heads * hd ..][0 .. heads * hd]);
            }

            // Keeping the branch compacts k, v and raw to the serial layout on a fresh copy of the cache.
            var kmem = try t.alloc(sparse_bytes);
            defer kmem.free();
            try kmem.upload(0, std.mem.sliceAsBytes(k_init));
            try kmem.upload(kv_bytes, std.mem.sliceAsBytes(v_init));
            try kmem.upload(2 * kv_bytes, std.mem.sliceAsBytes(raw_init));
            const tp = try hip.Launcher.FnTreePath.from(branch);
            try l.fn_tree_kv_keep(ptr(?*anyopaque, kmem), 1, @intCast(sparse_bytes), @intCast(kv_bytes), kv_heads, hd, di, cap, pos0, tp, st);
            try t.stream.synchronize();
            const kept_kv = try rig.download(u16, kmem);
            defer gpa.free(kept_kv);
            for (0..bn) |i| {
                for (0..kv_heads) |h| {
                    const off = (h * cap + pos0 + i) * hd;
                    try std.testing.expectEqualSlices(u16, rk[off..][0..hd], kept_kv[off..][0..hd]);
                    try std.testing.expectEqualSlices(u16, rv[off..][0..hd], kept_kv[kv_bytes / 2 + off ..][0..hd]);
                }
                try std.testing.expectEqualSlices(u16, rraw[(pos0 + i) * di ..][0..di], kept_kv[kv_bytes + (pos0 + i) * di ..][0..di]);
            }
        }
    }
    try std.testing.expect(tree_blocks > 0); // the tree-pooled blocks were compared, under both launchers
    // Only the opt-in launcher takes WMMA, and it does on every BF16 rig of a matrix chip.
    try std.testing.expectEqual(@as(usize, @intFromBool(chip.matrix != .none and kind == 2)), wmma_runs);
}
