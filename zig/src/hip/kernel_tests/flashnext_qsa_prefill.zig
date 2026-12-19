//! Flash Next gfx12 WMMA QSA prefill kernels: zero-LDS RoPE, fused indexer, MinHash cluster, dense, union8, fused gate.
const std = @import("std");
const qsa = @import("../launches/flashnext_qsa.zig");
const rig = @import("rig.zig");
const fx = @import("flashnext.zig");
const Rig = rig.Rig;
const gpa = rig.gpa;
const ptr = fx.ptr;
const rnd = fx.rnd;

fn ptrAt(comptime T: type, b: anytype, byte_off: usize) T {
    return @ptrFromInt(@intFromPtr(b.ptr) + byte_off);
}

fn selectRef(scores: []const f32, nb: usize, end: usize, top: usize, ratio: usize, out: *std.ArrayList(i32)) !void {
    const order = try gpa.alloc(usize, nb);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = i;
    std.mem.sort(usize, order, scores, struct {
        fn lt(s: []const f32, a: usize, b: usize) bool {
            return s[a] > s[b] or (s[a] == s[b] and a < b);
        }
    }.lt);
    const keep = try gpa.alloc(bool, nb);
    defer gpa.free(keep);
    @memset(keep, false);
    for (order[0..top]) |b| keep[b] = true;
    for (0..nb) |b| if (keep[b]) for (0..ratio) |j| try out.append(gpa, @intCast(b * ratio + j));
    for (nb * ratio..end) |k| try out.append(gpa, @intCast(k));
}

fn scoreRowRef(t: *const Rig, iq_row: []const f32, pooled: []const u16, nb: usize, scores: []f32) void {
    const inv_sd: f64 = 1.0 / @sqrt(128.0);
    for (0..nb) |b| {
        var tot: f64 = 0;
        for (0..4) |h| {
            var dot: f64 = 0;
            for (0..128) |d| dot += @as(f64, iq_row[h * 128 + d]) * t.value(pooled[b * 128 + d]);
            if (dot > 0) tot += dot;
        }
        scores[b] = @floatCast(tot * inv_sd);
    }
}

fn refAttnRow(
    t: *const Rig,
    hq: []const f32,
    hk: []const u16,
    hv: []const u16,
    ids: []const i32,
    key_stride: usize,
    r: usize,
    count: usize,
    listed: bool,
    heads: usize,
    kv_heads: usize,
    dims: usize,
    cap: usize,
    scale: f32,
    out: []f64,
) !void {
    const gqa = heads / kv_heads;
    const w = try gpa.alloc(f64, count);
    defer gpa.free(w);
    for (0..heads) |h| {
        const kvh = h / gqa;
        var top_s: f64 = -std.math.inf(f64);
        for (0..count) |j| {
            const tok: usize = if (listed) @intCast(ids[r * key_stride + j]) else j;
            var s: f64 = 0;
            for (0..dims) |d| s += @as(f64, hq[(r * heads + h) * dims + d]) * t.value(hk[(kvh * cap + tok) * dims + d]);
            w[j] = s * scale;
            top_s = @max(top_s, w[j]);
        }
        var total: f64 = 0;
        for (w) |*x| {
            x.* = @exp(x.* - top_s);
            total += x.*;
        }
        for (0..dims) |d| {
            var acc: f64 = 0;
            for (0..count) |j| {
                const tok: usize = if (listed) @intCast(ids[r * key_stride + j]) else j;
                acc += w[j] * t.value(hv[(kvh * cap + tok) * dims + d]);
            }
            out[h * dims + d] = if (total > 0) acc / total else 0;
        }
    }
}

test "qsa prefill wmma12 indexer: exact top-512 (fp32 + 16-bit Q, small scores, lower-id ties)" {
    const t = try Rig.open(1 << 22);
    defer t.close();
    if (!qsa.qsaPrefillEligible(&t.on, t.kind(), 16, 2, 256, 4, 128, 512)) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x4A10 };
    const heads = 4;
    const dims = 128;
    const ratio = 4;
    const top = 512;
    const blocks = 2048;
    const key_stride = top * ratio + ratio;
    const ends = [_]i32{
        1,    512,  2048, 2051, 2052, 2053, 2055, 2056,
        3003, 4096, 5121, 6146, 7171, 8188, 8191, 8192,
    };
    const rows = ends.len;
    var complete: [rows]i32 = undefined;
    for (&complete, ends) |*c, e| c.* = @divFloor(e, ratio);
    const hiq = try gpa.alloc(f32, rows * heads * dims);
    defer gpa.free(hiq);
    for (hiq) |*x| x.* = rnd(t, rng.unit() * 0.2); // small scores exercising widened [2^-8, 2^7) coarse bins
    const hp = try fx.acts(t, &rng, blocks * dims, 1.0);
    defer gpa.free(hp);
    @memset(hiq[15 * heads * dims ..][0 .. heads * dims], 0);
    hiq[15 * heads * dims] = 1.0;
    for (0..blocks) |b| hp[b * dims] = t.bits(@as(f32, @floatFromInt(1 + (b % 4))) * 0.5);
    const hiq16 = try gpa.alloc(u16, rows * heads * dims);
    defer gpa.free(hiq16);
    for (hiq, hiq16) |x, *o| o.* = t.bits(x);
    var dq = try t.upload(hiq);
    defer dq.free();
    var dq16 = try t.upload(hiq16);
    defer dq16.free();
    var dp = try t.upload(hp);
    defer dp.free();
    var dc = try t.upload(&complete);
    defer dc.free();
    var de = try t.upload(&ends);
    defer de.free();
    var keys = try t.alloc(rows * key_stride * 4);
    defer keys.free();
    var cnt = try t.alloc(rows * 4);
    defer cnt.free();
    var sp = try t.alloc(rows * 4);
    defer sp.free();
    const stride = qsa.idxScoreStride(&t.on, blocks);
    var keys32 = try t.alloc(qsa.idxScratchBytes(&t.on, rows, stride));
    defer keys32.free();
    const sc = try gpa.alloc(f32, blocks);
    defer gpa.free(sc);
    for ([_]bool{ false, true }) |use16| {
        try qsa.idxPrefillWmma12(
            &t.on,
            if (use16) ptr(?*const anyopaque, dq16) else ptr(?*const anyopaque, dq),
            ptr(?*const anyopaque, dp),
            ptr(?[*]const i32, dc),
            ptr(?[*]const i32, de),
            ptr(?[*]i32, keys),
            key_stride,
            ptr(?[*]i32, cnt),
            ptr(?[*]i32, sp),
            t.kind(),
            rows,
            top,
            ratio,
            use16,
            ptr(?*anyopaque, keys32),
            @intCast(stride),
            .expanded,
            t.stream.handle,
        );
        try t.stream.synchronize();
        const gk = try rig.download(i32, keys);
        defer gpa.free(gk);
        const gc = try rig.download(i32, cnt);
        defer gpa.free(gc);
        const gsp = try rig.download(i32, sp);
        defer gpa.free(gsp);
        for (0..rows) |r| {
            const nb: usize = @intCast(complete[r]);
            if (nb <= top) {
                try std.testing.expectEqual(@as(i32, 0), gsp[r]);
                try std.testing.expectEqual(ends[r], gc[r]);
                continue;
            }
            try std.testing.expectEqual(@as(i32, 1), gsp[r]);
            scoreRowRef(t, hiq[r * heads * dims ..][0 .. heads * dims], hp, nb, sc);
            var want: std.ArrayList(i32) = .empty;
            defer want.deinit(gpa);
            try selectRef(sc[0..nb], nb, @intCast(ends[r]), top, ratio, &want);
            try std.testing.expectEqual(@as(i32, @intCast(want.items.len)), gc[r]);
            try std.testing.expectEqualSlices(i32, want.items, gk[r * key_stride ..][0..want.items.len]);
        }
    }
}

test "qsa prefill wmma12 dense, clustered union8 (with tail, overflow fallback, fused gate), and dual match fp64" {
    const t = try Rig.open(1 << 24);
    defer t.close();
    if (!qsa.qsaPrefillEligible(&t.on, t.kind(), 16, 2, 256, 4, 128, 512)) return error.SkipZigTest;
    var rng: rig.Rng = .{ .state = 0x4A20 };
    const heads = 16;
    const kv_heads = 2;
    const dims = 256;
    const cap = 4096;
    const top = 512;
    const key_stride = 2052;
    const dense_rows = 12;
    const sp_rows = 24; // 3 union8 tiles: clustered overlap + forced overflow fallback
    const rows = dense_rows + sp_rows;
    const scale: f32 = 1.0 / 16.0;

    const hk = try fx.acts(t, &rng, kv_heads * cap * dims, 1.0);
    defer gpa.free(hk);
    const hv = try fx.acts(t, &rng, kv_heads * cap * dims, 1.0);
    defer gpa.free(hv);
    const hq = try gpa.alloc(f32, rows * heads * dims);
    defer gpa.free(hq);
    for (hq) |*x| x.* = rnd(t, rng.unit() * 1.5);
    const hqg = try fx.acts(t, &rng, rows * heads * 2 * dims, 1.0);
    defer gpa.free(hqg);
    var count: [rows]i32 = undefined;
    var sparse: [rows]i32 = undefined;
    const ids = try gpa.alloc(i32, rows * key_stride);
    defer gpa.free(ids);
    @memset(ids, 0);
    for (0..dense_rows) |r| {
        sparse[r] = 0;
        count[r] = @intCast(if (r == 0) 1 else if (r == dense_rows - 1) 1024 else r * 67 + 13);
    }
    for (0..sp_rows) |sr| {
        const r = dense_rows + sr;
        sparse[r] = 1;
        const tail: usize = sr % 4;
        count[r] = @intCast(top * 4 + tail);
        for (0..top) |b| {
            const blk: i32 = if (sr < 16)
                @intCast((b + (sr % 2) * 8) % (cap / 4))
            else
                @intCast((b + (sr - 16) * 41) % (cap / 4));
            for (0..4) |j| ids[r * key_stride + b * 4 + j] = blk * 4 + @as(i32, @intCast(j));
        }
        for (0..tail) |j| ids[r * key_stride + top * 4 + j] = @intCast(cap - 8 + (sr % 4) + j);
    }
    var dk = try t.upload(hk);
    defer dk.free();
    var dv = try t.upload(hv);
    defer dv.free();
    var dq = try t.upload(hq);
    defer dq.free();
    var dqg = try t.upload(hqg);
    defer dqg.free();
    var dq16 = try t.alloc(rows * heads * dims * 2);
    defer dq16.free();
    var di = try t.upload(ids);
    defer di.free();
    var dc = try t.upload(&count);
    defer dc.free();
    var ds = try t.upload(&sparse);
    defer ds.free();
    var out_f32 = try t.alloc(rows * heads * dims * 4);
    defer out_f32.free();
    var out_gated = try t.alloc(rows * heads * dims * 2);
    defer out_gated.free();
    var out_dual = try t.alloc(sp_rows * heads * dims * 4);
    defer out_dual.free();
    const max_union: c_int = 600;
    const n_tiles = (sp_rows + 7) / 8;
    var perm = try t.alloc(sp_rows * 4);
    defer perm.free();
    var ub = try t.alloc(n_tiles * @as(usize, @intCast(max_union)) * 4);
    defer ub.free();
    var um = try t.alloc(n_tiles * @as(usize, @intCast(max_union)));
    defer um.free();
    var ul = try t.alloc(n_tiles * 4);
    defer ul.free();
    var tt = try t.alloc(n_tiles * 32 * 4);
    defer tt.free();
    var tm = try t.alloc(n_tiles * 32);
    defer tm.free();
    var tl = try t.alloc(n_tiles * 4);
    defer tl.free();
    var fb = try t.alloc(sp_rows * 4);
    defer fb.free();
    const st = t.stream.handle;
    try qsa.packQ16(&t.on, ptr(?[*]const f32, dq), ptr(?*anyopaque, dq16), t.kind(), rows * heads * dims, st);
    const sp_q_off = dense_rows * heads * dims * 4;
    const sp_q16_off = dense_rows * heads * dims * 2;
    const sp_qg_off = dense_rows * heads * 2 * dims * 2;
    const sp_id_off = dense_rows * key_stride * 4;
    const sp_c_off = dense_rows * 4;

    try qsa.clusterRows(
        &t.on,
        ptrAt(?[*]const i32, di, sp_id_off),
        key_stride,
        ptrAt(?[*]const i32, ds, sp_c_off),
        ptr(?[*]i32, perm),
        sp_rows,
        top,
        st,
    );
    try qsa.buildUnion8(
        &t.on,
        ptrAt(?[*]const i32, di, sp_id_off),
        key_stride,
        ptrAt(?[*]const i32, dc, sp_c_off),
        ptrAt(?[*]const i32, ds, sp_c_off),
        ptr(?[*]const i32, perm),
        ptr(?[*]i32, ub),
        ptr(?*anyopaque, um),
        ptr(?[*]i32, ul),
        ptr(?[*]i32, tt),
        ptr(?*anyopaque, tm),
        ptr(?[*]i32, tl),
        ptr(?[*]i32, fb),
        sp_rows,
        top,
        max_union,
        0,
        st,
    );
    // Pass A: FP32 output (qg == null)
    try qsa.denseAttnWmma12(
        &t.on,
        ptr(?*const anyopaque, dq16),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        t.kind(),
        ptr(?[*]const i32, dc),
        ptr(?[*]const i32, ds),
        null,
        null,
        ptr(?*anyopaque, out_f32),
        dense_rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        st,
    );
    try qsa.sparseUnion8Wmma12(
        &t.on,
        ptrAt(?*const anyopaque, dq16, sp_q16_off),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        t.kind(),
        ptr(?[*]const i32, perm),
        ptr(?[*]const i32, ub),
        ptr(?*const anyopaque, um),
        ptr(?[*]const i32, ul),
        ptr(?[*]const i32, tt),
        ptr(?*const anyopaque, tm),
        ptr(?[*]const i32, tl),
        null,
        null,
        ptrAt(?*anyopaque, out_f32, sp_q_off),
        sp_rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        max_union,
        0,
        st,
    );
    try qsa.sparseAttnWmma12(
        &t.on,
        ptrAt(?*const anyopaque, dq16, sp_q16_off),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        t.kind(),
        ptrAt(?[*]const i32, di, sp_id_off),
        key_stride,
        ptrAt(?[*]const i32, dc, sp_c_off),
        ptr(?[*]const i32, fb),
        null,
        null,
        ptrAt(?*anyopaque, out_f32, sp_q_off),
        sp_rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        true,
        false,
        true,
        st,
    );
    // Pass B: Fused gated 16-bit output (qg != null)
    try qsa.denseAttnWmma12(
        &t.on,
        ptr(?*const anyopaque, dq16),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        t.kind(),
        ptr(?[*]const i32, dc),
        ptr(?[*]const i32, ds),
        ptr(?*const anyopaque, dqg),
        null,
        ptr(?*anyopaque, out_gated),
        dense_rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        st,
    );
    try qsa.sparseUnion8Wmma12(
        &t.on,
        ptrAt(?*const anyopaque, dq16, sp_q16_off),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        t.kind(),
        ptr(?[*]const i32, perm),
        ptr(?[*]const i32, ub),
        ptr(?*const anyopaque, um),
        ptr(?[*]const i32, ul),
        ptr(?[*]const i32, tt),
        ptr(?*const anyopaque, tm),
        ptr(?[*]const i32, tl),
        ptrAt(?*const anyopaque, dqg, sp_qg_off),
        null,
        ptrAt(?*anyopaque, out_gated, sp_q16_off),
        sp_rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        max_union,
        0,
        st,
    );
    try qsa.sparseAttnWmma12(
        &t.on,
        ptrAt(?*const anyopaque, dq16, sp_q16_off),
        ptr(?*const anyopaque, dk),
        ptr(?*const anyopaque, dv),
        t.kind(),
        ptrAt(?[*]const i32, di, sp_id_off),
        key_stride,
        ptrAt(?[*]const i32, dc, sp_c_off),
        ptr(?[*]const i32, fb),
        ptrAt(?*const anyopaque, dqg, sp_qg_off),
        null,
        ptrAt(?*anyopaque, out_gated, sp_q16_off),
        sp_rows,
        heads,
        kv_heads,
        dims,
        cap,
        scale,
        true,
        false,
        true,
        st,
    );
    if (t.bf16) {
        try qsa.sparseAttnWmma12(
            &t.on,
            ptrAt(?*const anyopaque, dq, sp_q_off),
            ptr(?*const anyopaque, dk),
            ptr(?*const anyopaque, dv),
            t.kind(),
            ptrAt(?[*]const i32, di, sp_id_off),
            key_stride,
            ptrAt(?[*]const i32, dc, sp_c_off),
            ptrAt(?[*]const i32, ds, sp_c_off),
            null,
            null,
            ptr(?*anyopaque, out_dual),
            sp_rows,
            heads,
            kv_heads,
            dims,
            cap,
            scale,
            true,
            true,
            false,
            st,
        );
    }
    try t.stream.synchronize();
    const got_ul = try rig.download(i32, ul);
    defer gpa.free(got_ul);
    var any_union = false;
    var any_fb = false;
    for (got_ul) |v| {
        if (v > 0) any_union = true;
        if (v == -1) any_fb = true;
    }
    try std.testing.expect(any_union and any_fb);

    const got = try rig.download(f32, out_f32);
    defer gpa.free(got);
    const got_g = try rig.download(u16, out_gated);
    defer gpa.free(got_g);
    const got_dual = try rig.download(f32, out_dual);
    defer gpa.free(got_dual);
    const want = try gpa.alloc(f64, heads * dims);
    defer gpa.free(want);
    const tol_1p: f64 = if (t.bf16) 5e-3 else 1e-3;
    const tol_g: f64 = if (t.bf16) 1.5e-2 else 2e-3;
    for (0..rows) |r| {
        try refAttnRow(t, hq, hk, hv, ids, key_stride, r, @intCast(count[r]), sparse[r] != 0, heads, kv_heads, dims, cap, scale, want);
        for (0..heads) |h| for (0..dims) |d| {
            const idx = (r * heads + h) * dims + d;
            const gval = t.value(hqg[((r * heads + h) * 2 + 1) * dims + d]);
            const sig: f64 = 1.0 / (1.0 + @exp(-gval));
            try rig.expect(@abs(got[idx] - want[h * dims + d]) <= tol_1p, "wmma12 attn row {d} elem {d}", .{ r, h * dims + d });
            try rig.expect(@abs(t.value(got_g[idx]) - want[h * dims + d] * sig) <= tol_g, "wmma12 gated row {d} elem {d}", .{ r, h * dims + d });
            if (t.bf16 and r >= dense_rows) {
                const didx = ((r - dense_rows) * heads + h) * dims + d;
                try rig.expect(@abs(got_dual[didx] - want[h * dims + d]) <= 2e-4, "wmma12 dual row {d}", .{r});
            }
        };
    }

    // Verify paired-row sparse attention (expanded, i32 & u16 compact, phase 0 & 1, FP32 & gated).
    const IdCompact = @import("../launches/flashnext_qsa.zig").IdCompact;
    const c_stride: usize = top + 4;
    const u_stride: usize = (top + 1) / 2 + 4;
    const cids = try gpa.alloc(i32, sp_rows * c_stride);
    defer gpa.free(cids);
    const uids = try gpa.alloc(i32, sp_rows * u_stride);
    defer gpa.free(uids);
    @memset(cids, 0);
    @memset(uids, 0);
    for (0..sp_rows) |sr| {
        const r = dense_rows + sr;
        const tail: usize = @intCast(count[r] - top * 4);
        const u_row = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(uids[sr * u_stride ..][0..u_stride]));
        for (0..top) |b| {
            const bid = @divFloor(ids[r * key_stride + b * 4], 4);
            cids[sr * c_stride + b] = bid;
            u_row[b] = @intCast(bid);
        }
        for (0..tail) |j| {
            cids[sr * c_stride + top + j] = ids[r * key_stride + top * 4 + j];
            uids[sr * u_stride + (top + 1) / 2 + j] = ids[r * key_stride + top * 4 + j];
        }
    }
    var dci = try t.upload(cids);
    defer dci.free();
    var dui = try t.upload(uids);
    defer dui.free();
    for ([_]IdCompact{ .expanded, .i32, .u16 }) |cmp| for ([_]c_int{ 0, 1 }) |phase| {
        var pair_f32 = try t.alloc(sp_rows * heads * dims * 4);
        defer pair_f32.free();
        var pair_g = try t.alloc(sp_rows * heads * dims * 2);
        defer pair_g.free();
        const p_ids = switch (cmp) {
            .expanded => ptrAt(?[*]const i32, di, sp_id_off),
            .i32 => ptr(?[*]const i32, dci),
            .u16 => ptr(?[*]const i32, dui),
        };
        const p_stride: i64 = switch (cmp) {
            .expanded => key_stride,
            .i32 => c_stride,
            .u16 => u_stride,
        };
        var pa: @import("../launches/flashnext_qsa.zig").SparsePairArgs = .{
            .q16 = ptrAt(?*const anyopaque, dq16, sp_q16_off),
            .k = ptr(?*const anyopaque, dk),
            .v = ptr(?*const anyopaque, dv),
            .cache_kind = t.kind(),
            .ids = p_ids,
            .id_stride = p_stride,
            .count = ptrAt(?[*]const i32, dc, sp_c_off),
            .sparse = ptrAt(?[*]const i32, ds, sp_c_off),
            .qg = null,
            .suh = null,
            .out = ptr(?*anyopaque, pair_f32),
            .rows = sp_rows,
            .heads = heads,
            .kv_heads = kv_heads,
            .dims = dims,
            .cap = cap,
            .scale = scale,
            .top = top,
            .row_phase = phase,
            .compact = cmp,
        };
        try qsa.sparsePairWmma12(&t.on, pa, st);
        pa.qg = ptrAt(?*const anyopaque, dqg, sp_qg_off);
        pa.out = ptr(?*anyopaque, pair_g);
        try qsa.sparsePairWmma12(&t.on, pa, st);
        try t.stream.synchronize();
        const got_pf = try rig.download(f32, pair_f32);
        defer gpa.free(got_pf);
        const got_pg = try rig.download(u16, pair_g);
        defer gpa.free(got_pg);
        for (dense_rows..rows) |r| {
            try refAttnRow(t, hq, hk, hv, ids, key_stride, r, @intCast(count[r]), true, heads, kv_heads, dims, cap, scale, want);
            for (0..heads) |h| for (0..dims) |d| {
                const pidx = ((r - dense_rows) * heads + h) * dims + d;
                const gval = t.value(hqg[((r * heads + h) * 2 + 1) * dims + d]);
                const sig: f64 = 1.0 / (1.0 + @exp(-gval));
                try rig.expect(@abs(got_pf[pidx] - want[h * dims + d]) <= tol_1p, "wmma12 pair f32 cmp={t} ph={d} row {d}", .{ cmp, phase, r });
                try rig.expect(@abs(t.value(got_pg[pidx]) - want[h * dims + d] * sig) <= tol_g, "wmma12 pair g cmp={t} ph={d} row {d}", .{ cmp, phase, r });
            };
        }
    };
}
