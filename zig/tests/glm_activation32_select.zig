//! Sparse MLA selection & attention thresholds: 127..257, 2047..2049, 3071..3073 and 8191..8193 (merge/select/mark).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const cfg = tf.glm.config;
const st = tf.glm.state;
const mla32 = tf.glm.mla32;
const lin32 = tf.glm.linear32;
const wts = tf.glm.weights;
const fix = @import("glm_activation32_fixture.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

fn selKey(v: f32) u32 {
    const u: u32 = @bitCast(v);
    return if ((u & 0x8000_0000) != 0) ~u else (u | 0x8000_0000);
}

/// Independent dynamically-sized CPU oracle matching glm_select.metal tie & signed-zero ordering.
fn cpuSelectIndices(a: std.mem.Allocator, scores: []const f32, pos: u32, top_blocks: u32, kpool: u32, width: u32, out: []i32) !void {
    const np: usize = (pos + 1) / kpool;
    const chosen = @min(np, @as(usize, top_blocks));
    const Item = struct { key: u32, blk: u32 };
    const items = try a.alloc(Item, np);
    defer a.free(items);
    for (0..np) |b| items[b] = .{ .key = selKey(scores[b]), .blk = @intCast(b) };
    std.mem.sort(Item, items, {}, struct {
        fn less(_: void, x: Item, y: Item) bool {
            if (x.key != y.key) return x.key > y.key;
            return x.blk < y.blk;
        }
    }.less);
    const keep_blks = try a.alloc(u32, chosen);
    defer a.free(keep_blks);
    for (0..chosen) |i| keep_blks[i] = items[i].blk;
    std.mem.sort(u32, keep_blks, {}, std.sort.asc(u32));
    var at: usize = 0;
    for (keep_blks) |b| for (0..kpool) |j| {
        out[at] = @intCast(b * kpool + @as(u32, @intCast(j)));
        at += 1;
    };
    const tail = (pos + 1) % kpool;
    for (0..tail) |j| {
        out[at] = @intCast(pos + 1 - tail + @as(u32, @intCast(j)));
        at += 1;
    }
    while (at < width) : (at += 1) out[at] = -1;
}

/// Independent stable f64 attention oracle over `indices` (dense or sparse) for one row and head.
fn cpuAttendF64(a: std.mem.Allocator, ql: []const f32, keys: []const f32, indices: []const i32, kv_lora: usize, key_len: u32, out: []f64) !void {
    const n = indices.len;
    const sc = try a.alloc(f64, n);
    defer a.free(sc);
    var m: f64 = -std.math.inf(f64);
    for (0..n) |j| {
        const ki = indices[j];
        if (ki < 0 or @as(u32, @intCast(ki)) >= key_len) {
            sc[j] = -std.math.inf(f64);
            continue;
        }
        var dot: f64 = 0;
        const kr = keys[@as(usize, @intCast(ki)) * kv_lora ..][0..kv_lora];
        for (0..kv_lora) |d| dot += @as(f64, ql[d]) * @as(f64, kr[d]);
        sc[j] = dot * (1.0 / 16.0);
        m = @max(m, sc[j]);
    }
    const pr = try a.alloc(f64, n);
    defer a.free(pr);
    var denom: f64 = 0;
    for (0..n) |j| {
        pr[j] = if (sc[j] == -std.math.inf(f64)) 0.0 else @exp(sc[j] - m);
        denom += pr[j];
    }
    for (0..kv_lora) |d| {
        if (denom == 0.0) {
            out[d] = 0.0;
            continue;
        }
        var acc: f64 = 0;
        for (0..n) |j| {
            const ki = indices[j];
            if (ki >= 0 and @as(u32, @intCast(ki)) < key_len) {
                acc += pr[j] * @as(f64, keys[@as(usize, @intCast(ki)) * kv_lora + d]);
            }
        }
        out[d] = acc / denom;
    }
}

fn seedHistory(c: *const cfg.Config, m: *const st.Mla, total_keys: u32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const ks = @as([*]f32, @ptrCast(@alignCast(m.keys.addr())))[0 .. @as(usize, total_keys) * c.kv_lora];
    for (ks) |*v| v.* = (rnd.float(f32) - 0.5) * 0.4;
    const blocks: usize = total_keys / c.kpool;
    const pl = @as([*]f32, @ptrCast(@alignCast(m.pool.addr())))[0 .. blocks * c.i_dim];
    for (0..blocks) |b| {
        const row = pl[b * c.i_dim ..][0..c.i_dim];
        if (b == 1 or b == 5) {
            @memset(row, 0.0);
            row[0] = -0.0;
        } else if (b == 2 or b == 6) {
            @memset(row, 0.0);
        } else if (b == 3 or b == 7) {
            for (row, 0..) |*v, d| v.* = if (d < 4) 0.75 else 0.0;
        } else {
            const s: f32 = 0.05 + 0.9 * @as(f32, @floatFromInt((b * 2654435761) & 1023)) / 1024.0;
            for (row, 0..) |*v, d| v.* = s * ((rnd.float(f32) - 0.45) * 0.5 + if (d == b % c.i_dim) @as(f32, 0.6) else 0.0);
        }
    }
}

fn verifySelectAndAttend(rc: *eng_h.RunCtx, i_topk: u32, kv_lora: u32, mla_heads: u32, p0_list: []const u32, win_n: u32, cap: u32) !void {
    var c = fix.synthConfig(.f32);
    c.mtp = 0;
    c.mla_heads = mla_heads;
    c.kv_lora = kv_lora;
    c.i_topk = i_topk;
    c.i_heads = 4;
    c.i_dim = 64;
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, cap, rc.seed + 200 + i_topk, .{ .mixed = false });
    defer se.deinit();
    const mla_w = &se.e.w.layers[1].attn.mla;
    var max_p: u32 = 0;
    for (p0_list) |p0| max_p = @max(max_p, p0 + win_n);
    seedHistory(&c, &se.e.s.mla[0], max_p, rc.seed + 250 + i_topk);
    var prng = std.Random.DefaultPrng.init(rc.seed + 300 + i_topk);
    const rnd = prng.random();
    const xp_all = try rc.a.alloc(f32, @as(usize, win_n) * c.xProj());
    defer rc.a.free(xp_all);
    const iw_all = try rc.a.alloc(f32, @as(usize, win_n) * c.i_heads);
    defer rc.a.free(iw_all);
    for (xp_all) |*v| v.* = (rnd.float(f32) - 0.5) * 1.2;
    for (iw_all) |*v| v.* = 0.25 + rnd.float(f32) * 0.5;
    const width = c.keyWidth();
    const s_stride = se.e.s.cap / c.kpool + 1;
    const cpu_idx = try rc.a.alloc(i32, width);
    defer rc.a.free(cpu_idx);
    const cpu_att = try rc.a.alloc(f64, c.kv_lora);
    defer rc.a.free(cpu_att);
    const branch_multi = try rc.a.alloc(f32, @as(usize, win_n) * c.hidden);
    defer rc.a.free(branch_multi);
    for (p0_list) |p0| {
        @memcpy(@as([*]f32, @ptrCast(@alignCast(se.e.sc.xp.addr())))[0..xp_all.len], xp_all);
        @memcpy(@as([*]f32, @ptrCast(@alignCast(se.e.sc.iw.addr())))[0..iw_all.len], iw_all);
        var x = se.e.ctx();
        x.q_normed = false;
        const b = se.e.begin();
        mla32.mlaAttend(&x, b.enc, 0, mla_w, win_n, p0);
        try se.e.finish(b.cb, b.enc);
        @memcpy(branch_multi, @as([*]const f32, @ptrCast(@alignCast(se.e.sc.branch.addr())))[0..branch_multi.len]);
        const ql_gpu = try rc.a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(se.e.sc.ql.addr())))[0 .. @as(usize, win_n) * c.mla_heads * c.kv_lora]);
        defer rc.a.free(ql_gpu);
        const att_gpu = try rc.a.dupe(f32, @as([*]const f32, @ptrCast(@alignCast(se.e.sc.att.addr())))[0 .. @as(usize, win_n) * c.mla_heads * c.kv_lora]);
        defer rc.a.free(att_gpu);
        const keys_all = @as([*]const f32, @ptrCast(@alignCast(se.e.s.mla[0].keys.addr())))[0 .. @as(usize, p0 + win_n) * c.kv_lora];
        var dense: u32 = 0;
        while (dense < win_n and p0 + dense + 1 <= c.i_topk) dense += 1;
        if (dense < win_n) {
            const sparse_n = win_n - dense;
            const sc_gpu = @as([*]const f32, @ptrCast(@alignCast(se.e.sc.sscore.addr())));
            const idx_gpu = @as([*]const i32, @ptrCast(@alignCast(se.e.sc.indices.addr())));
            for (0..sparse_n) |sr| {
                const pos = p0 + dense + @as(u32, @intCast(sr));
                const row_sc = sc_gpu[sr * s_stride ..][0..s_stride];
                const row_idx = idx_gpu[sr * width ..][0..width];
                try cpuSelectIndices(rc.a, row_sc, pos, c.i_topk / c.kpool, c.kpool, width, cpu_idx);
                try check(std.mem.eql(i32, row_idx, cpu_idx), "selectKeys mismatch at i_topk={d} p0={d} row={d}", .{ i_topk, p0, sr });
                const r = dense + @as(u32, @intCast(sr));
                for (0..c.mla_heads) |h| {
                    const ql_row = ql_gpu[(r * c.mla_heads + h) * c.kv_lora ..][0..c.kv_lora];
                    const att_row = att_gpu[(r * c.mla_heads + h) * c.kv_lora ..][0..c.kv_lora];
                    try cpuAttendF64(rc.a, ql_row, keys_all, cpu_idx, c.kv_lora, p0 + win_n, cpu_att);
                    for (0..c.kv_lora) |d| {
                        const err = @abs(@as(f64, att_row[d]) - cpu_att[d]);
                        rc.stats.max_select_err = @max(rc.stats.max_select_err, err);
                        try check(err < 1e-4, "sparse attend f64 err={e} at p0={d}", .{ err, p0 });
                    }
                }
            }
        }
        for (0..win_n) |r| {
            @memcpy(@as([*]f32, @ptrCast(@alignCast(se.e.sc.xp.addr())))[0..c.xProj()], xp_all[r * c.xProj() ..][0..c.xProj()]);
            @memcpy(@as([*]f32, @ptrCast(@alignCast(se.e.sc.iw.addr())))[0..c.i_heads], iw_all[r * c.i_heads ..][0..c.i_heads]);
            var x1 = se.e.ctx();
            x1.q_normed = false;
            const b1 = se.e.begin();
            mla32.mlaAttend(&x1, b1.enc, 0, mla_w, 1, p0 + @as(u32, @intCast(r)));
            try se.e.finish(b1.cb, b1.enc);
            const got1 = @as([*]const f32, @ptrCast(@alignCast(se.e.sc.branch.addr())))[0..c.hidden];
            const want1 = branch_multi[r * c.hidden ..][0..c.hidden];
            try check(std.mem.eql(u8, std.mem.sliceAsBytes(got1), std.mem.sliceAsBytes(want1)), "multirow vs 1-row mlaAttend differs at i_topk={d} p0={d} r={d}", .{ i_topk, p0, r });
        }
        rc.stats.cases += 1;
    }
}

/// Direct signed-zero and tie verification on glm_select_merge / glm_index_select / glm_select_mark+merge.
fn testSignedZeroAndTies(rc: *eng_h.RunCtx) !void {
    var c = fix.synthConfig(.f32);
    c.mtp = 0;
    c.mla_heads = 2;
    c.kv_lora = 64;
    c.i_topk = 64;
    c.i_heads = 4;
    c.i_dim = 64;
    const cap: u32 = 33000;
    var se = try eng_h.SynthEngine.init(rc.a, rc.device, rc.queue, rc.k_f32, c, cap, rc.seed + 390, .{ .mixed = false });
    defer se.deinit();
    const s_stride = se.e.s.cap / c.kpool + 1;
    const width = c.keyWidth();
    const cpu_idx = try rc.a.alloc(i32, width);
    defer rc.a.free(cpu_idx);
    const p0s = [_]struct { p0: u32, n: u32 }{
        .{ .p0 = 3071 * 4 - 1, .n = 1 },
        .{ .p0 = 3072 * 4 - 1, .n = 1 },
        .{ .p0 = 3073 * 4 - 1, .n = 1 },
        .{ .p0 = 3072 * 4 - 2, .n = 4 },
        .{ .p0 = 8191 * 4 - 1, .n = 1 },
        .{ .p0 = 8192 * 4 - 1, .n = 1 },
        .{ .p0 = 8193 * 4 - 1, .n = 1 },
        .{ .p0 = 8192 * 4 - 2, .n = 4 },
    };
    const scores = @as([*]f32, @ptrCast(@alignCast(se.e.sc.sscore.addr())));
    const SelectArgs = extern struct { p0: u32, top: u32, width: u32, s_stride: u32, i_stride: u32 };
    for (p0s) |tc| {
        const most = (tc.p0 + tc.n) / c.kpool;
        for (0..tc.n) |r| {
            const np = (tc.p0 + @as(u32, @intCast(r)) + 1) / c.kpool;
            const row = scores[r * s_stride ..][0..s_stride];
            for (0..np) |b| {
                row[b] = if (b < 8) -0.0 else if (b < 16) 0.0 else if (b < 24) 1.5 else -@as(f32, @floatFromInt((b % 97) + 1)) * 0.01;
            }
            row[np - 1] = 2.0;
        }
        const sel = SelectArgs{ .p0 = tc.p0, .top = c.i_topk / c.kpool, .width = width, .s_stride = s_stride, .i_stride = width };
        const b = se.e.begin();
        const k = se.e.k;
        if (most > 3072 and most <= 8192) {
            b.enc.setPipeline(k.index_select);
            b.enc.setBuffer(se.e.sc.sscore.buf, se.e.sc.sscore.off, 0);
            b.enc.setBuffer(se.e.sc.indices.buf, se.e.sc.indices.off, 1);
            b.enc.setValue(sel, 2);
            b.enc.dispatchGroups(mtl.Size.of(tc.n, 1, 1), mtl.Size.of(1024, 1, 1));
        } else {
            const words = st.selectWords(se.e.s.cap, c.kpool);
            if (most > 3072) {
                b.enc.setPipeline(k.select_mark);
                b.enc.setBuffer(se.e.sc.sscore.buf, se.e.sc.sscore.off, 0);
                b.enc.setBuffer(se.e.sc.bits.buf, se.e.sc.bits.off, 1);
                b.enc.setValue(sel, 2);
                b.enc.setValue(words, 3);
                b.enc.dispatchGroups(mtl.Size.of((most + 4095) / 4096, tc.n, 1), mtl.Size.of(256, 1, 1));
            }
            b.enc.setPipeline(k.select_merge);
            b.enc.setBuffer(se.e.sc.sscore.buf, se.e.sc.sscore.off, 0);
            b.enc.setBuffer(se.e.sc.indices.buf, se.e.sc.indices.off, 1);
            b.enc.setValue(sel, 2);
            b.enc.setValue(words, 3);
            b.enc.setBuffer(se.e.sc.bits.buf, se.e.sc.bits.off, 4);
            b.enc.dispatchGroups(mtl.Size.of(tc.n, 1, 1), mtl.Size.of(512, 1, 1));
        }
        try se.e.finish(b.cb, b.enc);
        const idx_gpu = @as([*]const i32, @ptrCast(@alignCast(se.e.sc.indices.addr())));
        for (0..tc.n) |r| {
            try cpuSelectIndices(rc.a, scores[r * s_stride ..][0..s_stride], tc.p0 + @as(u32, @intCast(r)), c.i_topk / c.kpool, c.kpool, width, cpu_idx);
            try check(std.mem.eql(i32, idx_gpu[r * width ..][0..width], cpu_idx), "tie/signed-zero select mismatch at p0={d} n={d} r={d}", .{ tc.p0, tc.n, r });
        }
        rc.stats.cases += 1;
    }
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try verifySelectAndAttend(rc, 128, 128, 4, &.{ 126, 127, 128, 254, 255, 256 }, 1, 272);
    try verifySelectAndAttend(rc, 128, 128, 4, &.{126}, 4, 272);
    try verifySelectAndAttend(rc, 256, 128, 4, &.{ 254, 255, 256 }, 1, 272);
    try verifySelectAndAttend(rc, 2048, 64, 2, &.{ 2046, 2047, 2048 }, 1, 2064);
    try verifySelectAndAttend(rc, 2048, 64, 2, &.{2046}, 4, 2064);
    try verifySelectAndAttend(rc, 64, 64, 2, &.{ 3071 * 4 - 1, 3072 * 4 - 1, 3073 * 4 - 1, 8191 * 4 - 1, 8192 * 4 - 1, 8193 * 4 - 1 }, 1, 32800);
    try verifySelectAndAttend(rc, 64, 64, 2, &.{ 3072 * 4 - 2, 8192 * 4 - 2 }, 4, 32800);
    try testSignedZeroAndTies(rc);
    std.debug.print("PASS select/long-span thresholds (max_select_err={e:.3})\n", .{rc.stats.max_select_err});
}
