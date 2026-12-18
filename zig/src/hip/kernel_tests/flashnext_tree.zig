//! Byte-exact GPU tests for Flash Next tree-speculative kernels against serial linear execution along every branch.
const std = @import("std");
const rig = @import("rig.zig");
const fnx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const at = rig.at;
const ptr = fnx.ptr;
const hip = @import("../root.zig");
pub const stride = 19;
// 8-row branched tree: 0->1->2, 0->3->4, 1->5->6, 3->7
pub const test_parents = [_]i32{ -1, 0, 1, 0, 3, 1, 5, 3 };
pub const test_branches = [_][]const u32{ &.{ 0, 1, 2 }, &.{ 0, 3, 4 }, &.{ 0, 1, 5, 6 }, &.{ 0, 3, 7 } };

pub fn makeTreeTable(parents: []const i32, out: [][stride]i32) void {
    for (parents, 0..) |p, r| {
        @memset(&out[r], 0);
        if (r == 0) {
            out[0][0] = -1;
            continue;
        }
        const pu: usize = @intCast(p);
        const depth: usize = @intCast(out[pu][1] + 1);
        out[r][0] = p;
        out[r][1] = @intCast(depth);
        for (0..depth) |d| out[r][3 + d] = out[pu][3 + d];
        out[r][3 + depth] = @intCast(r);
        if (r >= pu + 2) out[pu][2] = 1;
    }
}

test "tf_fn_qk_rope_slot matches tf_qk_rope bit-for-bit on siblings sharing depth at distinct slots" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x7101 };
    const rows = test_parents.len;
    const heads = 2;
    const hd = 256;
    const cap = 64;
    const pos0 = 10;
    const kind = t.kind();

    var tab: [rows][stride]i32 = undefined;
    makeTreeTable(&test_parents, &tab);
    var pos: [rows]i32 = undefined;
    var slots: [rows]i32 = undefined;
    for (0..rows) |r| {
        pos[r] = @intCast(pos0 + @as(usize, @intCast(tab[r][1])));
        slots[r] = @intCast(pos0 + r);
    }

    const src_h = try fnx.acts(t, &rng, rows * heads * hd, 1.0);
    defer gpa.free(src_h);
    const w_h = try gpa.alloc(f32, hd);
    defer gpa.free(w_h);
    for (w_h) |*x| x.* = 0.5 + rng.unit();

    var src = try t.upload(src_h);
    defer src.free();
    var w = try t.upload(w_h);
    defer w.free();
    var d_pos = try t.upload(&pos);
    defer d_pos.free();
    var d_slots = try t.upload(&slots);
    defer d_slots.free();
    var cache_tree = try t.alloc(heads * cap * hd * 2);
    defer cache_tree.free();
    try cache_tree.fill8(0);

    try t.on.fn_qk_rope_slot(ptr(?*const anyopaque, src), kind, heads * hd, hd, ptr(?[*]const f32, w), 1e-6, rows, heads, hd, 64, 1e7, ptr(?[*]const c_int, d_pos), ptr(?[*]const c_int, d_slots), null, ptr(?*anyopaque, cache_tree), cap, t.stream.handle);
    try t.stream.synchronize();

    const got = try gpa.alloc(u16, heads * cap * hd);
    defer gpa.free(got);
    try cache_tree.download(0, std.mem.sliceAsBytes(got));

    // Verify every single row against serial tf_qk_rope at its depth position.
    var cache_ref = try t.alloc(heads * cap * hd * 2);
    defer cache_ref.free();
    const ref_h = try gpa.alloc(u16, heads * cap * hd);
    defer gpa.free(ref_h);
    for (0..rows) |r| {
        try cache_ref.fill8(0);
        const p1 = [_]i32{pos[r]};
        var d_p1 = try t.upload(&p1);
        defer d_p1.free();
        try t.on.tf_qk_rope(@ptrFromInt(at(src) + r * heads * hd * 2), kind, heads * hd, hd, ptr(?[*]const f32, w), 1e-6, 1, heads, hd, 64, 1e7, ptr(?[*]const c_int, d_p1), null, ptr(?*anyopaque, cache_ref), cap, t.stream.handle);
        try t.stream.synchronize();
        try cache_ref.download(0, std.mem.sliceAsBytes(ref_h));
        for (0..heads) |h| {
            const g_off = (h * cap + @as(usize, @intCast(slots[r]))) * hd;
            const r_off = (h * cap + @as(usize, @intCast(pos[r]))) * hd;
            try std.testing.expectEqualSlices(u16, ref_h[r_off..][0..hd], got[g_off..][0..hd]);
        }
    }
}

test "tf_fn_ple_conv_tree and tf_fn_tree_tail_keep match serial PLE conv bit-for-bit on every branch" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x7102 };
    const rows = test_parents.len;
    const width = 512;
    const taps = 4;
    const dilation = 3;
    const tail_rows = dilation * (taps - 1);
    const kind = t.kind();

    var tab: [rows][stride]i32 = undefined;
    makeTreeTable(&test_parents, &tab);
    var d_tab = try t.upload(std.mem.sliceAsBytes(&tab));
    defer d_tab.free();

    const cin_h = try fnx.acts(t, &rng, (tail_rows + rows) * width, 1.0);
    defer gpa.free(cin_h);
    const gated_h = try fnx.acts(t, &rng, rows * width, 1.0);
    defer gpa.free(gated_h);
    const h_h = try fnx.acts(t, &rng, rows * width, 1.0);
    defer gpa.free(h_h);
    const w_h = try gpa.alloc(f32, width * taps);
    defer gpa.free(w_h);
    for (w_h) |*x| x.* = rng.unit() * 0.5;

    var d_cin = try t.upload(cin_h);
    defer d_cin.free();
    var d_w = try t.upload(w_h);
    defer d_w.free();
    var d_g = try t.upload(gated_h);
    defer d_g.free();
    var d_h = try t.upload(h_h);
    defer d_h.free();
    var d_out = try t.alloc(rows * width * 2);
    defer d_out.free();

    try t.on.fn_ple_conv_tree(ptr(?*const anyopaque, d_cin), ptr(?[*]const f32, d_w), ptr(?*const anyopaque, d_g), ptr(?*const anyopaque, d_h), ptr(?*anyopaque, d_out), ptr(?[*]const c_int, d_tab), kind, rows, width, taps, dilation, t.stream.handle);
    try t.stream.synchronize();
    const got = try gpa.alloc(u16, rows * width);
    defer gpa.free(got);
    try d_out.download(0, std.mem.sliceAsBytes(got));

    // Compare each branch against serial tf_fn_ple_conv and verify tf_fn_tree_tail_keep.
    for (test_branches) |branch| {
        const bn = branch.len;
        const b_cin = try gpa.alloc(u16, (tail_rows + bn) * width);
        defer gpa.free(b_cin);
        const b_g = try gpa.alloc(u16, bn * width);
        defer gpa.free(b_g);
        const b_h = try gpa.alloc(u16, bn * width);
        defer gpa.free(b_h);
        @memcpy(b_cin[0 .. tail_rows * width], cin_h[0 .. tail_rows * width]);
        for (branch, 0..) |r, i| {
            @memcpy(b_cin[(tail_rows + i) * width ..][0..width], cin_h[(tail_rows + r) * width ..][0..width]);
            @memcpy(b_g[i * width ..][0..width], gated_h[r * width ..][0..width]);
            @memcpy(b_h[i * width ..][0..width], h_h[r * width ..][0..width]);
        }
        var db_cin = try t.upload(b_cin);
        defer db_cin.free();
        var db_g = try t.upload(b_g);
        defer db_g.free();
        var db_h = try t.upload(b_h);
        defer db_h.free();
        var db_out = try t.alloc(bn * width * 2);
        defer db_out.free();
        try t.on.fn_ple_conv(ptr(?*const anyopaque, db_cin), ptr(?[*]const f32, d_w), ptr(?*const anyopaque, db_g), ptr(?*const anyopaque, db_h), ptr(?*anyopaque, db_out), kind, @intCast(bn), width, taps, dilation, t.stream.handle);
        var d_tail = try t.alloc(tail_rows * width * 2);
        defer d_tail.free();
        const tp = try hip.Launcher.FnTreePath.from(branch);
        try t.on.fn_tree_tail_keep(ptr(?*const anyopaque, d_cin), ptr(?*anyopaque, d_tail), tail_rows, width, tp, t.stream.handle);
        try t.stream.synchronize();

        const ref_out = try gpa.alloc(u16, bn * width);
        defer gpa.free(ref_out);
        try db_out.download(0, std.mem.sliceAsBytes(ref_out));
        for (branch, 0..) |r, i| {
            try std.testing.expectEqualSlices(u16, ref_out[i * width ..][0..width], got[r * width ..][0..width]);
        }
        const got_tail = try gpa.alloc(u16, tail_rows * width);
        defer gpa.free(got_tail);
        try d_tail.download(0, std.mem.sliceAsBytes(got_tail));
        try std.testing.expectEqualSlices(u16, b_cin[bn * width ..][0 .. tail_rows * width], got_tail);
    }
}

test "tree indexer pool, scores, sparse attention, and kv_keep match serial execution bit-for-bit across block boundaries" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x7103 };
    const rows = test_parents.len;
    const idx_heads = 4;
    const di = 128;
    const ratio = 4;
    const top = 4; // pos0 = 22 => base_b = 5 > top = 4, and tree depths cross block 5 & 6 boundaries!
    const pos0 = 22;
    const cap = 64;
    const nb = cap / ratio;
    const extra_blocks = (rows + ratio - 1) / ratio;
    const key_stride = top * ratio + ratio;
    const parts = 16;
    const kind = t.kind();

    // Cover group-8 (16/2/256), group-12 (24/2/256, 128-thread launch), and group-6 (6/1/128) buckets.
    inline for (.{ .{ 16, 2, 256 }, .{ 24, 2, 256 }, .{ 6, 1, 128 } }) |cfg| {
        const heads = cfg[0];
        const kv_heads = cfg[1];
        const hd = cfg[2];
        const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, hd)));

        var tab: [rows][stride]i32 = undefined;
        makeTreeTable(&test_parents, &tab);
        var pos: [rows]i32 = undefined;
        var ends: [rows]i32 = undefined;
        var complete: [rows]i32 = undefined;
        for (0..rows) |r| {
            const depth: usize = @intCast(tab[r][1]);
            pos[r] = @intCast(pos0 + depth);
            ends[r] = @intCast(pos0 + depth + 1);
            complete[r] = @intCast((pos0 + depth + 1) / ratio);
        }

        const q_h = try gpa.alloc(f32, rows * heads * hd);
        defer gpa.free(q_h);
        for (q_h) |*x| x.* = rng.unit() * 0.5;
        const iq_h = try gpa.alloc(f32, rows * idx_heads * di);
        defer gpa.free(iq_h);
        for (iq_h) |*x| x.* = rng.unit() * 0.5;
        const ik_norm_h = try gpa.alloc(f32, di);
        defer gpa.free(ik_norm_h);
        for (ik_norm_h) |*x| x.* = 0.5 + rng.unit() * 0.5;

        // Sparse cache memory layout: [k][v][raw][pooled] (1 sparse layer).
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

        var d_ik_norm = try t.upload(ik_norm_h);
        defer d_ik_norm.free();
        // Pool committed blocks [0, pos0 / ratio).
        const base_b = pos0 / ratio;
        try t.on.fn_idx_pool(@ptrFromInt(raw_ptr), @ptrFromInt(pooled_ptr), ptr(?[*]const f32, d_ik_norm), kind, 0, base_b, di, ratio, 64, 1e7, 1e-6, t.stream.handle);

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

        try t.on.fn_idx_pool_tree(@ptrFromInt(raw_ptr), ptr(?*anyopaque, d_row_pooled), ptr(?[*]const f32, d_ik_norm), ptr(?[*]const c_int, d_tab), ptr(?[*]const c_int, d_pos), ptr(?[*]const c_int, d_complete), kind, rows, di, ratio, 64, 1e7, 1e-6, extra_blocks, t.stream.handle);
        try t.on.fn_idx_scores_tree(ptr(?[*]const f32, d_iq), @ptrFromInt(pooled_ptr), ptr(?*const anyopaque, d_row_pooled), ptr(?[*]const c_int, d_pos), ptr(?[*]const c_int, d_complete), ptr(?[*]f32, d_scores), kind, rows, idx_heads, di, nb, nb, top, ratio, extra_blocks, t.stream.handle);
        try t.on.fn_idx_select(ptr(?[*]const f32, d_scores), nb, ptr(?[*]const c_int, d_complete), ptr(?[*]const c_int, d_ends), ptr(?[*]c_int, d_list), key_stride, ptr(?[*]c_int, d_counts), ptr(?[*]c_int, d_flags), rows, top, ratio, t.stream.handle);
        try t.on.fn_sparse_attention_tree(ptr(?[*]const f32, d_q), @ptrFromInt(k_ptr), @ptrFromInt(v_ptr), kind, ptr(?[*]const c_int, d_list), key_stride, ptr(?[*]const c_int, d_counts), ptr(?[*]const c_int, d_flags), ptr(?[*]f32, d_po), ptr(?[*]f32, d_pm), ptr(?[*]f32, d_att), rows, heads, kv_heads, hd, cap, scale, parts, ptr(?[*]const c_int, d_tab), ptr(?[*]const c_int, d_pos), t.stream.handle);
        try t.stream.synchronize();

        const got_att = try gpa.alloc(u32, rows * heads * hd);
        defer gpa.free(got_att);
        try d_att.download(0, std.mem.sliceAsBytes(got_att));

        // Compare every branch against serial linear KV layout + standard fn_idx_pool/scores/select/sparse_attention.
        for (test_branches) |branch| {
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
            try t.on.fn_idx_pool(ptr(?*const anyopaque, d_rraw), ptr(?*anyopaque, d_rpooled), ptr(?[*]const f32, d_ik_norm), kind, 0, @intCast((pos0 + bn) / ratio), di, ratio, 64, 1e7, 1e-6, t.stream.handle);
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

            try t.on.fn_idx_scores(ptr(?[*]const f32, d_riq), ptr(?*const anyopaque, d_rpooled), ptr(?[*]const c_int, d_rc), ptr(?[*]f32, d_scores), kind, @intCast(bn), idx_heads, di, nb, nb, top, t.stream.handle);
            try t.on.fn_idx_select(ptr(?[*]const f32, d_scores), nb, ptr(?[*]const c_int, d_rc), ptr(?[*]const c_int, d_re), ptr(?[*]c_int, d_list), key_stride, ptr(?[*]c_int, d_counts), ptr(?[*]c_int, d_flags), @intCast(bn), top, ratio, t.stream.handle);
            try t.on.fn_sparse_attention(ptr(?[*]const f32, d_rq), ptr(?*const anyopaque, d_rk), ptr(?*const anyopaque, d_rv), kind, ptr(?[*]const c_int, d_list), key_stride, ptr(?[*]const c_int, d_counts), ptr(?[*]const c_int, d_flags), ptr(?[*]f32, d_po), ptr(?[*]f32, d_pm), ptr(?[*]f32, d_ratt), @intCast(bn), heads, kv_heads, hd, cap, scale, parts, t.stream.handle);
            try t.stream.synchronize();

            const ref_att = try gpa.alloc(u32, bn * heads * hd);
            defer gpa.free(ref_att);
            try d_ratt.download(0, std.mem.sliceAsBytes(ref_att));
            for (branch, 0..) |r, i| {
                try std.testing.expectEqualSlices(u32, ref_att[i * heads * hd ..][0 .. heads * hd], got_att[r * heads * hd ..][0 .. heads * hd]);
            }

            // Also verify tf_fn_tree_kv_keep compacts k/v/raw identically on a fresh copy of `mem`.
            var kmem = try t.alloc(sparse_bytes);
            defer kmem.free();
            try kmem.upload(0, std.mem.sliceAsBytes(k_init));
            try kmem.upload(kv_bytes, std.mem.sliceAsBytes(v_init));
            try kmem.upload(2 * kv_bytes, std.mem.sliceAsBytes(raw_init));
            const tp = try hip.Launcher.FnTreePath.from(branch);
            try t.on.fn_tree_kv_keep(ptr(?*anyopaque, kmem), 1, @intCast(sparse_bytes), @intCast(kv_bytes), kv_heads, hd, di, cap, pos0, tp, t.stream.handle);
            try t.stream.synchronize();
            const ck = try gpa.alloc(u16, kv_heads * cap * hd);
            defer gpa.free(ck);
            const cv = try gpa.alloc(u16, kv_heads * cap * hd);
            defer gpa.free(cv);
            const craw = try gpa.alloc(u16, cap * di);
            defer gpa.free(craw);
            try kmem.download(0, std.mem.sliceAsBytes(ck));
            try kmem.download(kv_bytes, std.mem.sliceAsBytes(cv));
            try kmem.download(2 * kv_bytes, std.mem.sliceAsBytes(craw));
            for (0..bn) |i| {
                for (0..kv_heads) |h| {
                    const off = (h * cap + pos0 + i) * hd;
                    try std.testing.expectEqualSlices(u16, rk[off..][0..hd], ck[off..][0..hd]);
                    try std.testing.expectEqualSlices(u16, rv[off..][0..hd], cv[off..][0..hd]);
                }
                try std.testing.expectEqualSlices(u16, rraw[(pos0 + i) * di ..][0..di], craw[(pos0 + i) * di ..][0..di]);
            }
        }
    }
}

test "tf_fn_conv_split_tree, tf_fn_gdn_tree_128, and tf_fn_tree_linear_keep match serial GDN bit-for-bit on every branch" {
    const t = try Rig.open(1 << 20);
    defer t.close();
    var rng: rig.Rng = .{ .state = 0x7104 };
    const rows = test_parents.len;
    const kh = 2;
    const vh = 4;
    const dk = 128;
    const dv = 128;
    const kw = kh * dk;
    const vw = vh * dv;
    const ch = 2 * kw + vw;
    const kernel = 4;
    const kept = kernel - 1;
    const kind = t.kind();

    var tab: [rows][stride]i32 = undefined;
    makeTreeTable(&test_parents, &tab);
    var d_tab = try t.upload(std.mem.sliceAsBytes(&tab));
    defer d_tab.free();

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const aa = arena.allocator();

    const x_h = try fnx.acts(t, &rng, rows * ch, 0.5);
    defer gpa.free(x_h);
    const a_h = try fnx.acts(t, &rng, rows * vh, 0.5);
    defer gpa.free(a_h);
    const b_h = try fnx.acts(t, &rng, rows * vh, 0.5);
    defer gpa.free(b_h);
    const cw_h = try aa.alloc(f32, ch * kernel);
    for (cw_h) |*x| x.* = rng.unit() * 0.4;
    const qw_h = try aa.alloc(f32, dk);
    const kww_h = try aa.alloc(f32, dk);
    for (qw_h, kww_h) |*q, *k| {
        q.* = 0.08 + rng.unit() * 0.02;
        k.* = 0.08 + rng.unit() * 0.02;
    }
    const alog_h = try aa.alloc(f32, vh);
    const dt_h = try aa.alloc(f32, vh);
    for (alog_h, dt_h) |*al, *dt| {
        al.* = -2.0 + rng.unit();
        dt.* = rng.unit() * 0.5;
    }
    const conv_init = try aa.alloc(f32, kept * ch);
    for (conv_init) |*x| x.* = rng.unit() * 0.5;
    const state_init = try aa.alloc(f32, vh * dv * dk);
    for (state_init) |*x| x.* = rng.unit() * 0.2;

    var d_x = try t.upload(x_h);
    defer d_x.free();
    var d_a = try t.upload(a_h);
    defer d_a.free();
    var d_b = try t.upload(b_h);
    defer d_b.free();
    var d_cw = try t.upload(cw_h);
    defer d_cw.free();
    var d_qw = try t.upload(qw_h);
    defer d_qw.free();
    var d_kww = try t.upload(kww_h);
    defer d_kww.free();
    var d_alog = try t.upload(alog_h);
    defer d_alog.free();
    var d_dt = try t.upload(dt_h);
    defer d_dt.free();

    const conv_bytes = kept * ch * 4;
    const state_bytes = vh * dv * dk * 4;
    var d_live = try t.alloc(conv_bytes + state_bytes);
    defer d_live.free();
    try d_live.upload(0, std.mem.sliceAsBytes(conv_init));
    try d_live.upload(conv_bytes, std.mem.sliceAsBytes(state_init));
    var d_win = try t.alloc(rows * (conv_bytes + state_bytes));
    defer d_win.free();
    const conv_snaps = at(d_win);
    const state_snaps = conv_snaps + rows * conv_bytes;

    const kept_stride = 4 * rows * (kw + vw + 2 * vh);
    var d_kept = try t.alloc(kept_stride);
    defer d_kept.free();
    const k_kept = at(d_kept);
    const v_kept = k_kept + 4 * rows * kw;
    const gate_kept = v_kept + 4 * rows * vw;
    const beta_kept = gate_kept + 4 * rows * vh;
    var d_qn = try t.alloc(rows * kw * 4);
    defer d_qn.free();
    var d_kn = try t.alloc(rows * kw * 4);
    defer d_kn.free();
    var d_v = try t.alloc(rows * vw * 4);
    defer d_v.free();
    var d_gate = try t.alloc(rows * vh * 4);
    defer d_gate.free();
    var d_beta = try t.alloc(rows * vh * 4);
    defer d_beta.free();
    var d_y = try t.alloc(rows * vw * 4);
    defer d_y.free();

    try t.on.fn_conv_split_tree(.{
        .x = at(d_x),
        .kind = kind,
        .weight = at(d_cw),
        .state = at(d_live),
        .states = conv_snaps,
        .qn = at(d_qn),
        .kn = k_kept,
        .v = v_kept,
        .tree_tab = at(d_tab),
        .channels = ch,
        .kernel = kernel,
        .rows = rows,
        .kw = kw,
        .vw = vw,
        .qw = at(d_qw),
        .kw_w = at(d_kww),
        .eps = 1e-6,
        .norm = 128,
        .ga = at(d_a),
        .gb = at(d_b),
        .a_log = at(d_alog),
        .dt_bias = at(d_dt),
        .gate = gate_kept,
        .beta = beta_kept,
        .gcount = rows * vh,
        .heads = vh,
    }, t.stream.handle);
    try t.on.fn_gdn_tree(ptr(?[*]const f32, d_qn), @ptrFromInt(k_kept), @ptrFromInt(v_kept), @ptrFromInt(gate_kept), @ptrFromInt(beta_kept), @ptrFromInt(at(d_live) + conv_bytes), ptr(?[*]f32, d_y), @ptrFromInt(state_snaps), ptr(?[*]const c_int, d_tab), rows, kh, vh, dk, dv, t.stream.handle);
    try t.stream.synchronize();

    const got_y = try aa.alloc(u32, rows * vw);
    try d_y.download(0, std.mem.sliceAsBytes(got_y));

    // Compare every branch against serial tf_conv_split + gated_delta_tile, and check tf_fn_tree_linear_keep.
    for (test_branches) |branch| {
        const bn = branch.len;
        const bx = try aa.alloc(u16, bn * ch);
        const ba = try aa.alloc(u16, bn * vh);
        const bb = try aa.alloc(u16, bn * vh);
        for (branch, 0..) |r, i| {
            @memcpy(bx[i * ch ..][0..ch], x_h[r * ch ..][0..ch]);
            @memcpy(ba[i * vh ..][0..vh], a_h[r * vh ..][0..vh]);
            @memcpy(bb[i * vh ..][0..vh], b_h[r * vh ..][0..vh]);
        }
        var db_x = try t.upload(bx);
        defer db_x.free();
        var db_a = try t.upload(ba);
        defer db_a.free();
        var db_b = try t.upload(bb);
        defer db_b.free();
        var db_conv = try t.upload(conv_init);
        defer db_conv.free();
        var db_state = try t.upload(state_init);
        defer db_state.free();
        var db_y = try t.alloc(bn * vw * 4);
        defer db_y.free();

        try t.on.tf_conv_split(.{
            .x = at(db_x),
            .kind = kind,
            .weight = at(d_cw),
            .state = at(db_conv),
            .qn = at(d_qn),
            .kn = at(d_kn),
            .v = at(d_v),
            .channels = ch,
            .kernel = kernel,
            .rows = @intCast(bn),
            .kw = kw,
            .vw = vw,
            .qw = at(d_qw),
            .kw_w = at(d_kww),
            .eps = 1e-6,
            .norm = 128,
            .ga = at(db_a),
            .gb = at(db_b),
            .a_log = at(d_alog),
            .dt_bias = at(d_dt),
            .gate = at(d_gate),
            .beta = at(d_beta),
            .gcount = @intCast(bn * vh),
            .heads = vh,
        }, t.stream.handle);
        try t.on.tf_gated_delta(ptr(?[*]const f32, d_qn), ptr(?[*]const f32, d_kn), ptr(?[*]const f32, d_v), ptr(?[*]const f32, d_gate), ptr(?[*]const f32, d_beta), ptr(?[*]f32, db_state), ptr(?[*]f32, db_y), 1, @intCast(bn), kh, vh, dk, dv, t.stream.handle, null);
        // Apply conv keep + path-indexed GDN replay into a fresh target buffer starting from state_init.
        var kept_live = try t.alloc(conv_bytes + state_bytes);
        defer kept_live.free();
        try kept_live.fill8(0);
        try kept_live.upload(conv_bytes, std.mem.sliceAsBytes(state_init));
        const tp = try hip.Launcher.FnTreePath.from(branch);
        try t.on.fn_tree_linear_keep(ptr(?*anyopaque, kept_live), ptr(?*const anyopaque, d_win), 1, rows, @intCast(conv_bytes / 4), @intCast(state_bytes / 4), @intCast(branch[bn - 1]), 0, t.stream.handle);
        try t.on.fn_gdn_replay_tree(ptr(?*anyopaque, kept_live), ptr(?*const anyopaque, d_kept), @intCast(kept_stride), @intCast(conv_bytes), @intCast(state_bytes), rows, kh, vh, dk, dv, 1, tp, t.stream.handle);
        try t.stream.synchronize();

        const ref_y = try aa.alloc(u32, bn * vw);
        try db_y.download(0, std.mem.sliceAsBytes(ref_y));
        for (branch, 0..) |r, i| {
            try std.testing.expectEqualSlices(u32, ref_y[i * vw ..][0..vw], got_y[r * vw ..][0..vw]);
        }
        const ref_conv = try aa.alloc(u32, kept * ch);
        const got_conv = try aa.alloc(u32, kept * ch);
        try db_conv.download(0, std.mem.sliceAsBytes(ref_conv));
        try kept_live.download(0, std.mem.sliceAsBytes(got_conv));
        try std.testing.expectEqualSlices(u32, ref_conv, got_conv);

        const ref_state = try aa.alloc(u32, vh * dv * dk);
        const got_state = try aa.alloc(u32, vh * dv * dk);
        try db_state.download(0, std.mem.sliceAsBytes(ref_state));
        try kept_live.download(conv_bytes, std.mem.sliceAsBytes(got_state));
        try std.testing.expectEqualSlices(u32, ref_state, got_state);
    }
}
