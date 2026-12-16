//! Real weights_fix packing (HC D=4096, router/igate), M3 admitWeights splits and non-multiple-of-4 affineSlice tails.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const tf = @import("tensorfold");
const cfg = tf.glm.config;
const wts = tf.glm.weights;
const weights_fix = tf.glm.weights_fix;
const act32 = tf.glm.activation32;
const lin32 = tf.glm.linear32;
const fix = @import("glm_activation32_fixture.zig");
const ref = @import("glm_activation32_ref.zig");
const eng_h = @import("glm_activation32_engine.zig");
const check = eng_h.check;

const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

fn writeTempTensor(path: [:0]const u8, data: []const u16) !platform.c.fd_t {
    const fd = platform.c.open(path, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.TestFile;
    const raw = std.mem.sliceAsBytes(data);
    var done: usize = 0;
    while (done < raw.len) {
        const n = platform.c.write(fd, raw.ptr + done, raw.len - done);
        if (n <= 0) return error.WriteFailed;
        done += @intCast(n);
    }
    return fd;
}

fn testHcPackAt4096(rc: *eng_h.RunCtx) !void {
    const D: usize = 4096;
    const F: usize = 4 * D;
    const rows_w: usize = 24;
    const raw = try rc.a.alloc(u16, rows_w * F);
    defer rc.a.free(raw);
    var prng = std.Random.DefaultPrng.init(rc.seed + 900);
    const rnd = prng.random();
    for (0..rows_w) |r| for (0..F) |col| {
        const v: f32 = if (col < 32)
            @as(f32, @floatFromInt((r + 1) * ((col % 7) + 1))) * 0.015625
        else
            (rnd.float(f32) - 0.5) * 0.125;
        raw[r * F + col] = fix.toBf(v);
    };
    var pbuf: [160]u8 = undefined;
    const path = try eng_h.makeTempPath(&pbuf, "hc4096", 0);
    defer _ = platform.c.unlink(path);
    const fd = try writeTempTensor(path, raw);
    defer _ = platform.c.close(fd);
    const fnp_buf = try rc.device.buffer(rows_w * F * 2, opts);
    defer fnp_buf.deinit();
    var fds = [_]platform.c.fd_t{fd};
    try weights_fix.transform(rc.a, &fds, .{
        .src = .{ .shard = 0, .off = 0, .len = rows_w * F * 2, .dtype = .bf16, .shape = .{ rows_w, F, 0, 0, 0 }, .rank = 2 },
        .dst = fnp_buf.contents(),
        .fix = .hc_pack,
    });
    const x_buf = try rc.device.buffer(2 * F * 4, opts);
    defer x_buf.deinit();
    const mixes_buf = try rc.device.buffer(2 * 16 * 25 * 4, opts);
    defer mixes_buf.deinit();
    const xs = x_buf.slice(f32, 2 * F);
    @memset(xs, 0);
    xs[13] = 2.0;
    xs[1024 + 517] = -1.5;
    xs[15 * 1024 + 1023] = 0.75;
    for (0..F) |col| {
        const sgn: f32 = if (col % 2 == 0) 1.0 else -1.0;
        xs[F + col] = sgn * (4.0 + @as(f32, @floatFromInt(col % 19)) * 0.0625);
    }
    const cb = rc.queue.commandBuffer();
    const enc = cb.compute(.serial);
    enc.setPipeline(rc.k_f32.f32.?.hc_mix);
    enc.setBuffer(x_buf, 0, 0);
    enc.setBuffer(fnp_buf, 0, 1);
    enc.setBuffer(mixes_buf, 0, 2);
    enc.setValue(act32.HcArgs{ .rows = 2, .hidden = D, .slices = 16, .sinkhorn = 20, .eps = 1e-5, .hc_eps = 1e-6 }, 3);
    enc.dispatchGroups(mtl.Size.of(16, 2, 1), mtl.Size.of(256, 1, 1));
    enc.end();
    cb.commit();
    cb.wait();
    try check(cb.failure() == null, "hc_mix GPU failed", .{});
    const parts = mixes_buf.slice(f32, 2 * 16 * 25);
    for (0..2) |row| {
        var sq_got: f64 = 0;
        var sq_want: f64 = 0;
        for (0..F) |col| sq_want += @as(f64, xs[row * F + col]) * @as(f64, xs[row * F + col]);
        for (0..16) |sl| sq_got += @as(f64, parts[(row * 16 + sl) * 25 + 24]);
        try check(@abs(sq_got - sq_want) <= 1e-3 * @max(sq_want, 1.0), "hc_mix sq mismatch row={d}", .{row});
        for (0..rows_w) |ch| {
            var got: f64 = 0;
            for (0..16) |sl| got += @as(f64, parts[(row * 16 + sl) * 25 + ch]);
            var want: f64 = 0;
            var mag: f64 = 0;
            for (0..F) |col| {
                const t = ref.fromBf16(raw[ch * F + col]) * @as(f64, xs[row * F + col]);
                want += t;
                mag += @abs(t);
            }
            const err = @abs(got - want);
            rc.stats.max_pack_err = @max(rc.stats.max_pack_err, err);
            try check(err <= 1e-4 * @max(mag, 1.0), "hc_pack D=4096 row={d} ch={d} err={e}", .{ row, ch, err });
        }
    }
    rc.stats.cases += 2;
}

fn testRouterPack(rc: *eng_h.RunCtx, E: usize, K: usize, tag: []const u8) !void {
    const raw = try rc.a.alloc(u16, E * K);
    defer rc.a.free(raw);
    var prng = std.Random.DefaultPrng.init(rc.seed + 910 + E);
    const rnd = prng.random();
    for (raw, 0..) |*v, i| v.* = fix.toBf((rnd.float(f32) - 0.5) * 0.5 + if (i % 31 == 0) @as(f32, 0.25) else 0.0);
    var pbuf: [160]u8 = undefined;
    const path = try eng_h.makeTempPath(&pbuf, tag, E);
    defer _ = platform.c.unlink(path);
    const fd = try writeTempTensor(path, raw);
    defer _ = platform.c.close(fd);
    const rp_buf = try rc.device.buffer(E * K * 2, opts);
    defer rp_buf.deinit();
    var fds = [_]platform.c.fd_t{fd};
    try weights_fix.transform(rc.a, &fds, .{
        .src = .{ .shard = 0, .off = 0, .len = E * K * 2, .dtype = .bf16, .shape = .{ E, K, 0, 0, 0 }, .rank = 2 },
        .dst = rp_buf.contents(),
        .fix = .router_pack,
    });
    const x_buf = try rc.device.buffer(2 * K * 4, opts);
    defer x_buf.deinit();
    const out_buf = try rc.device.buffer(2 * E * 4, opts);
    defer out_buf.deinit();
    const xs = x_buf.slice(f32, 2 * K);
    @memset(xs, 0);
    xs[0] = 1.0;
    xs[K - 1] = -2.0;
    xs[37] = 0.5;
    for (0..K) |k| xs[K + k] = if (k % 2 == 0) 8.0 + 0x1p-8 else -8.0;
    const cb = rc.queue.commandBuffer();
    const enc = cb.compute(.serial);
    lin32.routerLogits(&rc.k_f32.f32.?, enc, .{ .buf = x_buf }, .{ .buf = rp_buf }, .{ .buf = out_buf }, 2, @intCast(E), @intCast(K));
    enc.end();
    cb.commit();
    cb.wait();
    try check(cb.failure() == null, "routerLogits GPU failed", .{});
    const got = out_buf.slice(f32, 2 * E);
    for (0..2) |row| for (0..E) |e| {
        var want: f64 = 0;
        var mag: f64 = 0;
        for (0..K) |k| {
            const t = ref.fromBf16(raw[e * K + k]) * @as(f64, xs[row * K + k]);
            want += t;
            mag += @abs(t);
        }
        const err = @abs(@as(f64, got[row * E + e]) - want);
        rc.stats.max_pack_err = @max(rc.stats.max_pack_err, err);
        try check(err <= 1e-4 * @max(mag, 1.0), "router_pack {s} row={d} e={d} err={e}", .{ tag, row, e, err });
    };
    rc.stats.cases += 2;
}

fn makeValidSplit(q: wts.Affine) wts.Affine {
    var s = q;
    const half = q.n / 2;
    s.more = 1;
    s.runs[0] = .{ .w = q.w, .s = q.s, .b = q.b, .row = half, .n = q.n - half, .bits = q.bits, .group = q.group };
    return s;
}

fn testM3SplitsAndTails(rc: *eng_h.RunCtx) !void {
    const c = fix.synthConfig(.f32);
    var sm = try fix.SynthModel.init(rc.a, rc.device, c, 64, rc.seed + 920, false, true, false, true);
    defer sm.deinit();
    try act32.admitWeights(sm.w, &c);
    const forbid_ptrs = [_]*wts.Affine{
        &sm.w.embed,
        &sm.w.layers[1].attn.mla.kv_b,
        &sm.w.layers[1].mlp.moe.gate,
        &sm.w.layers[1].mlp.moe.up,
        &sm.w.layers[1].mlp.moe.down,
        &sm.w.layers[c.layers].attn.mla.kv_b,
        &sm.w.layers[c.layers].mlp.moe.gate,
    };
    for (forbid_ptrs, 0..) |ptr, idx| {
        const orig = ptr.*;
        ptr.* = makeValidSplit(orig);
        defer ptr.* = orig;
        try check(act32.admitWeights(sm.w, &c) == error.UnsupportedFloat32Format, "forbidden split field {d} must fail", .{idx});
    }
    var sm_abs = try fix.SynthModel.init(rc.a, rc.device, c, 64, rc.seed + 921, true, true, false, false);
    defer sm_abs.deinit();
    try act32.admitWeights(sm_abs.w, &c);
    for (0..2) |pi| {
        const orig = sm_abs.w.layers[1].attn.mla.absorbed.?[pi];
        sm_abs.w.layers[1].attn.mla.absorbed.?[pi] = makeValidSplit(orig);
        defer sm_abs.w.layers[1].attn.mla.absorbed.?[pi] = orig;
        try check(act32.admitWeights(sm_abs.w, &c) == error.UnsupportedFloat32Format, "absorbed split {d} must fail", .{pi});
    }
    const orig_head = sm.w.head;
    {
        var bad = orig_head;
        bad.more = 9;
        sm.w.head = bad;
        try check(act32.admitWeights(sm.w, &c) == error.UnsupportedFloat32Format, "more > runs.len must fail", .{});
        bad = makeValidSplit(orig_head);
        bad.runs[0].row += 4;
        sm.w.head = bad;
        try check(act32.admitWeights(sm.w, &c) == error.UnsupportedFloat32Format, "non-contiguous split must fail", .{});
        bad = makeValidSplit(orig_head);
        bad.runs[0].n = 0;
        sm.w.head = bad;
        try check(act32.admitWeights(sm.w, &c) == error.UnsupportedFloat32Format, "empty run split must fail", .{});
        bad = makeValidSplit(orig_head);
        bad.runs[0].n -= 4;
        sm.w.head = bad;
        try check(act32.admitWeights(sm.w, &c) == error.UnsupportedFloat32Format, "short total split must fail", .{});
        bad = makeValidSplit(orig_head);
        bad.runs[0].row = 0;
        sm.w.head = bad;
        try check(act32.admitWeights(sm.w, &c) == error.UnsupportedFloat32Format, "zero first run split must fail", .{});
        sm.w.head = orig_head;
    }
    const mixed_q = sm.w.layers[1].attn.mla.x_proj;
    try check(mixed_q.more == 1, "expected valid mixed split on x_proj", .{});
    const x_buf = try rc.device.buffer(2 * mixed_q.k * 4, opts);
    defer x_buf.deinit();
    const xs = x_buf.slice(f32, 2 * mixed_q.k);
    var x64: [2][256]f64 = undefined;
    var prng = std.Random.DefaultPrng.init(rc.seed + 930);
    for (0..2) |r| for (0..mixed_q.k) |k| {
        const v = (prng.random().float(f32) - 0.5) * 2.0;
        xs[r * mixed_q.k + k] = v;
        x64[r][k] = v;
    };
    const cutoffs = [_]u32{ 1, 2, 3, 5, 7, 13, mixed_q.runs[0].row - 1, mixed_q.runs[0].row + 3, mixed_q.n };
    const canary: u32 = 0xdead_beef;
    const out_buf = try rc.device.buffer(2 * (mixed_q.n + 16) * 4, opts);
    defer out_buf.deinit();
    for (cutoffs) |lim| {
        const ldo = lim + 4;
        @memset(out_buf.slice(u32, 2 * ldo), canary);
        const cb = rc.queue.commandBuffer();
        const enc = cb.compute(.serial);
        lin32.affineSlice(&rc.k_f32.f32.?, enc, mixed_q, .{ .buf = x_buf }, mixed_q.k, .{ .buf = out_buf }, ldo, 2, lim);
        enc.end();
        cb.commit();
        cb.wait();
        try check(cb.failure() == null, "affineSlice tail GPU failed", .{});
        const got_f = out_buf.slice(f32, 2 * ldo);
        const got_u = out_buf.slice(u32, 2 * ldo);
        const want = try rc.a.alloc(f64, lim);
        defer rc.a.free(want);
        for (0..2) |r| {
            ref.affineMatVec(mixed_q, x64[r][0..mixed_q.k], want, lim);
            for (0..lim) |j| try check(@abs(@as(f64, got_f[r * ldo + j]) - want[j]) < 1e-4, "affineSlice cutoff={d} mismatch", .{lim});
            for (lim..ldo) |j| try check(got_u[r * ldo + j] == canary, "affineSlice cutoff={d} overwrote guard at {d}", .{ lim, j });
        }
        rc.stats.cases += 1;
    }
}

pub fn run(rc: *eng_h.RunCtx) !void {
    try testHcPackAt4096(rc);
    try testRouterPack(rc, 16, 256, "router");
    try testRouterPack(rc, 64, 256, "igate");
    try testM3SplitsAndTails(rc);
    std.debug.print("PASS packing/M3-splits/non-mult4-tails (max_pack_err={e:.3})\n", .{rc.stats.max_pack_err});
}
