//! Device contract: every M5+ fused decode and prompt launch writes the bytes of the launches it replaces.
const std = @import("std");
const mtl = @import("metal");
const pkg = @import("dsv41_metal");
const fixture = @import("fixture.zig");

const pl = pkg.pipelines;
const Ref = pl.glue.Ref;
const cv = pkg.ctx.cv;
const row_counts = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 16 };
const max_rows = pl.max_rows;
const eps: f32 = 1e-6;

/// Shared buffers of one test: inputs drawn from a seed, and outputs in pairs (the old launch's, the new one's).
const Bench = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    p: pl.Pipelines,
    rng: std.Random.DefaultPrng = .init(0x11525),
    held: std.ArrayList(mtl.Buffer) = .empty,
    bad: usize = 0,

    const a = std.testing.allocator;

    fn init() !*Bench {
        const b = try a.create(Bench);
        errdefer a.destroy(b);
        var c = fixture.config();
        c.experts = 384;
        c.topk = 6;
        b.* = .{ .device = try mtl.Device.init(), .queue = undefined, .p = undefined };
        errdefer b.device.deinit();
        b.queue = try b.device.queue();
        errdefer b.queue.deinit();
        b.p = try pl.Pipelines.loadWith(a, b.device, &c, .{ .nax_turbo = true });
        return b;
    }

    fn deinit(b: *Bench) void {
        for (b.held.items) |x| x.deinit();
        b.held.deinit(a);
        b.p.deinit();
        b.queue.deinit();
        b.device.deinit();
        a.destroy(b);
    }

    fn raw(b: *Bench, bytes: usize) !Ref {
        const buf = try b.device.buffer(bytes, mtl.ResourceOptions.shared);
        errdefer buf.deinit();
        @memset(buf.slice(u8, bytes), 0xA5);
        try b.held.append(a, buf);
        return .{ .buf = buf };
    }

    /// A signed value whose exponent spans nine binades, so a different order of additions rounds differently.
    fn value(b: *Bench) f32 {
        const r = b.rng.random();
        const m = 1 + r.float(f32);
        const e: f32 = @floatFromInt(@as(i32, r.intRangeAtMost(i8, -6, 2)));
        return (if (r.boolean()) -m else m) * std.math.exp2(e);
    }

    fn bf16(b: *Bench, n: usize) !Ref {
        const x = try b.raw(n * 2);
        for (x.buf.slice(u16, n)) |*v| v.* = @truncate(@as(u32, @bitCast(b.value())) >> 16);
        // signed zeros, a subnormal and a value past act_quant's largest code
        const odd = [_]u16{ 0x0000, 0x8000, 0x0001, 0x4600 };
        for (0..n / 64) |i| x.buf.slice(u16, n)[i * 64 + b.rng.random().uintLessThan(usize, 64)] = odd[i % odd.len];
        return x;
    }

    fn f32s(b: *Bench, n: usize) !Ref {
        const x = try b.raw(n * 4);
        for (x.buf.slice(f32, n)) |*v| v.* = b.value();
        return x;
    }

    fn pair(b: *Bench, bytes: usize) ![2]Ref {
        return .{ try b.raw(bytes), try b.raw(bytes) };
    }

    fn open(b: *Bench) struct { cb: mtl.CommandBuffer, e: mtl.ComputeEncoder } {
        const cb = b.queue.commandBuffer();
        return .{ .cb = cb, .e = cb.compute(.concurrent) };
    }

    fn close(pass: anytype) !void {
        pass.e.end();
        pass.cb.commit();
        pass.cb.wait();
        if (pass.cb.failure() != null) return error.LaunchFailed;
    }

    /// Counts the bytes in which the pair differs; the whole buffer, so a write past the rows counts too.
    fn same(b: *Bench, name: []const u8, rows: u32, dim: u32, out: [2]Ref) void {
        const n = out[0].buf.length();
        var diff: usize = 0;
        for (out[0].buf.slice(u8, n), out[1].buf.slice(u8, n)) |x, y| diff += @intFromBool(x != y);
        if (diff == 0) return;
        b.bad += 1;
        std.debug.print("DIFFERS {s} rows={d} dim={d}: {d} of {d} bytes\n", .{ name, rows, dim, diff, n });
    }
};

/// The hidden widths a one-launch prenorm takes: the release's, a narrower one and the widest.
const dims = [_]u32{ 4096, 2560, 5120 };

test "dsv41 turbo bytes: prenorm, postnorm and the head's hcpre+rmsnorm" {
    var b = try Bench.init();
    defer b.deinit();
    const dt = if (b.p.decode_turbo) |*q| q else return error.SkipZigTest;
    const df = &(b.p.decode_fused orelse return error.SkipZigTest);
    const fo = pl.fold.Ref;
    for (dims) |dim| for (row_counts) |rows| {
        const R: usize = rows;
        const x = try b.bf16(R * 4 * dim);
        const pre = try b.f32s(R * 4);
        const w = try b.f32s(dim);
        const br = try b.bf16(R * dim);
        const post = try b.f32s(R * 4);
        const comb = try b.f32s(R * 16);
        const h = try b.pair(R * dim * 2);
        const hn = try b.pair(R * dim * 2);
        const hq = try b.pair(R * dim * 2);
        {
            const s = b.open();
            try pl.fold.prenorm(&b.p.fold, s.e, cv(fo, x), cv(fo, pre), cv(fo, w), cv(fo, h[0]), cv(fo, hn[0]), cv(fo, hq[0]), rows, dim, eps);
            pl.decode_turbo.prenorm(dt, s.e, cv(fo, x), cv(fo, pre), cv(fo, w), cv(fo, h[1]), cv(fo, hn[1]), cv(fo, hq[1]), rows, dim, eps);
            try Bench.close(s);
        }
        b.same("prenorm h", rows, dim, h);
        b.same("prenorm hn", rows, dim, hn);
        b.same("prenorm hq", rows, dim, hq);

        const ph = try b.pair(R * dim * 2);
        const phn = try b.pair(R * dim * 2);
        const phq = try b.pair(R * dim * 2);
        const px = try b.pair(R * 4 * dim * 2);
        {
            const s = b.open();
            const q: pl.fold.Post = .{ .branch = cv(fo, br), .post = cv(fo, post), .comb = cv(fo, comb), .x1 = cv(fo, px[0]) };
            try pl.fold.prenormPost(&b.p.fold, s.e, cv(fo, x), cv(fo, pre), cv(fo, w), cv(fo, ph[0]), cv(fo, phn[0]), cv(fo, phq[0]), q, rows, dim, eps);
            pl.decode_fused.postnorm(df, s.e, x, pre, w, ph[1], phn[1], phq[1], br, post, comb, px[1], rows, dim, eps);
            try Bench.close(s);
        }
        b.same("postnorm x1", rows, dim, px);
        b.same("postnorm h", rows, dim, ph);
        b.same("postnorm hn", rows, dim, phn);
        b.same("postnorm hq", rows, dim, phq);

        const hf = try b.pair(R * dim * 2);
        const hfn = try b.pair(R * dim * 2);
        {
            const s = b.open();
            pl.hc.pre(&b.p.hc, s.e, cv(pl.hc.Ref, x), cv(pl.hc.Ref, pre), cv(pl.hc.Ref, hf[0]), rows, dim);
            pl.decode_fused.hcpreRmsnorm(df, s.e, x, pre, w, hf[1], hfn[1], rows, dim, eps);
            s.e.barrier();
            pl.glue.rmsnorm(&b.p.glue, s.e, hf[0], w, hfn[0], rows, dim, eps);
            try Bench.close(s);
        }
        b.same("hcpre_rmsnorm hf", rows, dim, hf);
        b.same("hcpre_rmsnorm hfn", rows, dim, hfn);
    };
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

test "dsv41 turbo bytes: combpost, and combpost with the next layer's prenorm" {
    var b = try Bench.init();
    defer b.deinit();
    const dt = if (b.p.decode_turbo) |*q| q else return error.SkipZigTest;
    const df = &(b.p.decode_fused orelse return error.SkipZigTest);
    const fo = pl.fold.Ref;
    const topk = 6;
    const experts = 384;
    for (dims) |dim| for (row_counts) |rows| {
        const R: usize = rows;
        const out = try b.bf16(R * topk * dim);
        const wts = try b.f32s(R * topk);
        const where = try b.raw(R * topk * 4);
        const ids = try b.raw(R * topk * 4);
        for (where.buf.slice(u32, R * topk), 0..) |*v, i| v.* = @intCast((i * 5 + 3) % (R * topk));
        if (rows > 1) where.buf.slice(u32, R * topk)[topk + 1] = 0xFFFF_FFFF;
        for (ids.buf.slice(u32, R * topk)) |*v| v.* = b.rng.random().uintLessThan(u32, experts);
        const sh = try b.bf16(R * dim);
        const res = try b.bf16(R * 4 * dim);
        const post = try b.f32s(R * 4);
        const comb = try b.f32s(R * 16);
        const npre = try b.f32s(R * 4);
        const nw = try b.f32s(dim);
        // three outputs each: the old launches, the turbo combpost, the one with the next prenorm
        var sum: [3]Ref = undefined;
        var branch: [3]Ref = undefined;
        var y: [3]Ref = undefined;
        for (&sum, &branch, &y) |*s, *br, *yy| {
            s.* = try b.raw(R * dim * 4);
            br.* = try b.raw(R * dim * 2);
            yy.* = try b.raw(R * 4 * dim * 2);
        }
        const h = try b.pair(R * dim * 2);
        const hn = try b.pair(R * dim * 2);
        const hq = try b.pair(R * dim * 2);
        const s = b.open();
        var r: pl.fold.Routed = .{ .out = cv(fo, out), .where = cv(fo, where), .weights = cv(fo, wts), .ids = cv(fo, ids), .sum = cv(fo, sum[0]), .topk = topk, .per_group = experts / 8 };
        pl.fold.combpost(&b.p.fold, s.e, r, cv(fo, sh), cv(fo, branch[0]), cv(fo, res), cv(fo, post), cv(fo, comb), cv(fo, y[0]), rows, dim);
        r.sum = cv(fo, sum[1]);
        pl.decode_turbo.combpost(dt, s.e, r, cv(fo, sh), cv(fo, branch[1]), cv(fo, res), cv(fo, post), cv(fo, comb), cv(fo, y[1]), rows, dim);
        r.sum = cv(fo, sum[2]);
        pl.decode_fused.combpostPrenorm(df, s.e, r, sh, branch[2], res, post, comb, y[2], npre, nw, h[1], hn[1], hq[1], rows, dim, eps);
        s.e.barrier();
        try pl.fold.prenorm(&b.p.fold, s.e, cv(fo, y[0]), cv(fo, npre), cv(fo, nw), cv(fo, h[0]), cv(fo, hn[0]), cv(fo, hq[0]), rows, dim, eps);
        try Bench.close(s);
        b.same("combpost sum", rows, dim, .{ sum[0], sum[1] });
        b.same("combpost branch", rows, dim, .{ branch[0], branch[1] });
        b.same("combpost y", rows, dim, .{ y[0], y[1] });
        b.same("combpost_prenorm sum", rows, dim, .{ sum[0], sum[2] });
        b.same("combpost_prenorm branch", rows, dim, .{ branch[0], branch[2] });
        b.same("combpost_prenorm y", rows, dim, .{ y[0], y[2] });
        b.same("combpost_prenorm h", rows, dim, h);
        b.same("combpost_prenorm hn", rows, dim, hn);
        b.same("combpost_prenorm hq", rows, dim, hq);
    };
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

test "dsv41 turbo bytes: the query norm with the window key" {
    var b = try Bench.init();
    defer b.deinit();
    const df = &(b.p.decode_fused orelse return error.SkipZigTest);
    const fu = pl.fused.Ref;
    const kd = 512;
    const ring_rows = 256;
    const positions = 64;
    const table = try b.raw(positions * 64 * 4);
    for (table.buf.slice(f32, positions * 64), 0..) |*v, i| {
        const angle = @as(f32, @floatFromInt(i / 64)) / std.math.pow(f32, 10000, @as(f32, @floatFromInt(i % 32)) / 32);
        v.* = if (i % 64 < 32) @cos(angle) else @sin(angle);
    }
    for ([_]u32{ 1280, 1024 }) |qd| for (row_counts) |rows| {
        const R: usize = rows;
        const qa = try b.bf16(R * qd);
        const qw = try b.f32s(qd);
        const kv = try b.bf16(R * kd);
        const kw = try b.f32s(kd);
        const pos = try b.raw(R * 4);
        const dest = try b.raw(R * 2 * 4);
        for (0..R) |r| {
            pos.buf.slice(i32, R)[r] = if (r == 2) -1 else @intCast(7 + r);
            dest.buf.slice(i32, R * 2)[2 * r] = @intCast(7 + r);
            dest.buf.slice(i32, R * 2)[2 * r + 1] = if (r % 4 == 3) -1 else @intCast(7 + r + 128);
        }
        const qr = try b.pair(R * qd * 2);
        const qrq = try b.pair(R * qd * 2);
        var n: [3]Ref = undefined;
        var ro: [3]Ref = undefined;
        var q: [3]Ref = undefined;
        var win: [3]Ref = undefined;
        for (&n, &ro, &q, &win) |*u, *v, *w, *z| {
            u.* = try b.raw(R * kd * 2);
            v.* = try b.raw(R * kd * 2);
            w.* = try b.raw(R * kd * 2);
            z.* = try b.raw(ring_rows * kd * 2);
        }
        const s = b.open();
        try pl.fused.normq(&b.p.fused, s.e, cv(fu, qa), cv(fu, qw), cv(fu, qr[0]), cv(fu, qrq[0]), rows, qd, eps);
        try pl.fused.kv(&b.p.fused, s.e, .{ .kv = cv(fu, kv), .w = cv(fu, kw), .kvn = cv(fu, n[0]), .kvr = cv(fu, ro[0]), .kvq = cv(fu, q[0]), .ring = cv(fu, win[0]), .pos = cv(fu, pos), .table = cv(fu, table), .dest = cv(fu, dest), .reps = 2 }, rows, kd, eps);
        pl.decode_fused.normqKv(df, s.e, .{ .qa = qa, .qw = qw, .qr = qr[1], .qrq = qrq[1], .kv = kv, .kvw = kw, .kvn = n[1], .kvr = ro[1], .kvq = q[1], .win = win[1], .pos = pos, .table = table, .dest = dest, .reps = 2 }, rows, qd, kd, eps);
        pl.decode_fused.kvOnly(df, s.e, kv, kw, n[2], ro[2], q[2], win[2], pos, table, dest, 2, rows, kd, eps);
        try Bench.close(s);
        b.same("normq_kv qr", rows, qd, qr);
        b.same("normq_kv qrq", rows, qd, qrq);
        for ([_][]const u8{ "normq_kv kv", "kv_only" }, 1..) |name, i| {
            b.same(name, rows, kd, .{ n[0], n[i] });
            b.same(name, rows, kd, .{ ro[0], ro[i] });
            b.same(name, rows, kd, .{ q[0], q[i] });
            b.same(name, rows, kd, .{ win[0], win[i] });
        }
    };
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

test "dsv41 turbo bytes: the query norm with the window key over two slots" {
    var b = try Bench.init();
    defer b.deinit();
    const df = &(b.p.decode_fused orelse return error.SkipZigTest);
    const fu = pl.fused.Ref;
    const qd = 1280;
    const kd = 512;
    const ring_bytes = 256 * kd * 2;
    const table = try b.f32s(64 * 64);
    for (row_counts) |rows| {
        const R: usize = rows;
        const qa = try b.bf16(R * qd);
        const qw = try b.f32s(qd);
        const kv = try b.bf16(R * kd);
        const kw = try b.f32s(kd);
        const pos = try b.raw(R * 4);
        const dest = try b.raw(R * 2 * 4);
        const slots = try b.raw(R * 4);
        for (0..R) |r| {
            pos.buf.slice(i32, R)[r] = @intCast(5 + r);
            dest.buf.slice(i32, R * 2)[2 * r] = @intCast(5 + r);
            dest.buf.slice(i32, R * 2)[2 * r + 1] = @intCast(5 + r + 128);
            slots.buf.slice(i32, R)[r] = @intFromBool(r >= (R + 1) / 2);
        }
        const qr = try b.pair(R * qd * 2);
        const qrq = try b.pair(R * qd * 2);
        const n = try b.pair(R * kd * 2);
        const ro = try b.pair(R * kd * 2);
        const q = try b.pair(R * kd * 2);
        const win = [2][2]Ref{ try b.pair(ring_bytes), try b.pair(ring_bytes) };
        const tabs = try b.pair(2 * @sizeOf(pkg.segs.Seg));
        for (tabs, 0..) |t, i| for (t.buf.slice(pkg.segs.Seg, 2), 0..) |*g, slot| {
            g.* = .{ .window = win[slot][i].buf.gpuAddress(), .base = 0, .rows = rows };
        };
        const s = b.open();
        for (win) |w| for (w) |x| s.e.useResource(x.buf, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        try pl.fused.normq(&b.p.fused, s.e, cv(fu, qa), cv(fu, qw), cv(fu, qr[0]), cv(fu, qrq[0]), rows, qd, eps);
        try pl.fused.kvSegs(&b.p.fused, s.e, .{ .kv = cv(fu, kv), .w = cv(fu, kw), .kvn = cv(fu, n[0]), .kvr = cv(fu, ro[0]), .kvq = cv(fu, q[0]), .ring = cv(fu, kv), .pos = cv(fu, pos), .table = cv(fu, table), .dest = cv(fu, dest), .reps = 2 }, cv(fu, tabs[0]), cv(fu, slots), rows, kd, eps);
        pl.decode_fused.normqKvSegs(df, s.e, .{ .qa = qa, .qw = qw, .qr = qr[1], .qrq = qrq[1], .kv = kv, .kvw = kw, .kvn = n[1], .kvr = ro[1], .kvq = q[1], .win = kv, .pos = pos, .table = table, .dest = dest, .reps = 2 }, tabs[1], slots, rows, qd, kd, eps);
        try Bench.close(s);
        b.same("normq_kv_segs qr", rows, qd, qr);
        b.same("normq_kv_segs qrq", rows, qd, qrq);
        b.same("normq_kv_segs kvn", rows, kd, n);
        b.same("normq_kv_segs kvr", rows, kd, ro);
        b.same("normq_kv_segs kvq", rows, kd, q);
        for (win) |w| b.same("normq_kv_segs ring", rows, kd, w);
    }
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

test "dsv41 turbo bytes: the packed bf16 head" {
    var b = try Bench.init();
    defer b.deinit();
    const dt = if (b.p.decode_turbo) |*q| q else return error.SkipZigTest;
    const old = &(b.p.lbf11 orelse return error.SkipZigTest);
    const k = 4096;
    const n = 4104; // past 4,096 columns, where the shared launch has one chain a column as the release's head does
    const w = try b.bf16(n * k);
    var packer = try mtl.lbf11.Packer.load(b.device, @import("kernel_sources").lbf11_pack);
    defer packer.deinit();
    var head = try packer.packBuffer(b.device, w.buf, 0, n, k);
    defer head.deinit();
    const x = try b.bf16(max_rows * k);
    for (row_counts) |rows| {
        const y = try b.pair(@as(usize, rows) * n * 4);
        const s = b.open();
        old.encode(s.e, x.buf, 0, head, y[0].buf, 0, rows, k, n, 0, 0, 1, true, false);
        pl.decode_turbo.lbf11Head(dt, s.e, x, head, y[1], rows);
        try Bench.close(s);
        b.same("lbf11_head", rows, n, y);
    }
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

/// Prompt row counts: around the 32-row blocks a matrix-unit launch would take, and one odd tail.
const prompt_rows = [_]u32{ 1, 2, 31, 32, 33, 67 };

test "dsv41 turbo bytes: the prompt's prenorm, and hc_post with the next prenorm" {
    var b = try Bench.init();
    defer b.deinit();
    const pf = pl.prefill_fused;
    const p = &(b.p.prefill_fused orelse return error.SkipZigTest);
    const ch = pl.hc.Ref;
    const fu = pl.fused.Ref;
    // 4096 takes the five-vector kernel, 6144 the eight-vector one
    for ([_]u32{ 4096, 2560, 6144 }) |dim| for (prompt_rows) |rows| {
        const R: usize = rows;
        const x = try b.bf16(R * 4 * dim);
        const pre = try b.f32s(R * 4);
        const w = try b.f32s(dim);
        const br = try b.bf16(R * dim);
        const post = try b.f32s(R * 4);
        const comb = try b.f32s(R * 16);
        const h = try b.raw(R * dim * 2);
        const h2 = try b.raw(R * dim * 2);
        const hn = try b.pair(R * dim * 2);
        const hq = try b.pair(R * dim * 2);
        const x1 = try b.pair(R * 4 * dim * 2);
        const hn2 = try b.pair(R * dim * 2);
        const hq2 = try b.pair(R * dim * 2);
        const s = b.open();
        const strides = .{ .k = dim, .nb = rows, .na = 1, .sa = 0, .sb = dim, .ta = 0, .tb = dim };
        pl.hc.pre(&b.p.hc, s.e, cv(ch, x), cv(ch, pre), cv(ch, h), rows, dim);
        pl.hc.post(&b.p.hc, s.e, cv(ch, br), cv(ch, x), cv(ch, post), cv(ch, comb), cv(ch, x1[0]), rows, dim);
        pf.prenormActq(p, s.e, cv(pf.Ref, x), cv(pf.Ref, pre), cv(pf.Ref, w), cv(pf.Ref, hn[1]), cv(pf.Ref, hq[1]), rows, dim, eps);
        pf.postPrenormActq(p, s.e, cv(pf.Ref, br), cv(pf.Ref, x), cv(pf.Ref, post), cv(pf.Ref, comb), cv(pf.Ref, pre), cv(pf.Ref, w), cv(pf.Ref, x1[1]), cv(pf.Ref, hn2[1]), cv(pf.Ref, hq2[1]), rows, dim, eps);
        s.e.barrier();
        pl.glue.rmsnorm(&b.p.glue, s.e, h, w, hn[0], rows, dim, eps);
        pl.hc.pre(&b.p.hc, s.e, cv(ch, x1[0]), cv(ch, pre), cv(ch, h2), rows, dim);
        s.e.barrier();
        try pl.fused.actq(&b.p.fused, s.e, cv(fu, hn[0]), cv(fu, hq[0]), strides);
        pl.glue.rmsnorm(&b.p.glue, s.e, h2, w, hn2[0], rows, dim, eps);
        s.e.barrier();
        try pl.fused.actq(&b.p.fused, s.e, cv(fu, hn2[0]), cv(fu, hq2[0]), strides);
        try Bench.close(s);
        b.same("prompt prenorm hn", rows, dim, hn);
        b.same("prompt prenorm hq", rows, dim, hq);
        b.same("prompt post_prenorm x1", rows, dim, x1);
        b.same("prompt post_prenorm hn", rows, dim, hn2);
        b.same("prompt post_prenorm hq", rows, dim, hq2);
    };
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

test "dsv41 turbo bytes: the prompt's act_quant, in-place RoPE and joined hc_post" {
    var b = try Bench.init();
    defer b.deinit();
    const pf = pl.prefill_fused;
    const p = &(b.p.prefill_fused orelse return error.SkipZigTest);
    const ch = pl.hc.Ref;
    const fu = pl.fused.Ref;
    const xr = pl.experts.Ref;
    const dim = 4096;
    const topk = 6;
    const experts = 384;
    const heads = 40;
    const head = 512;
    const positions = 128;
    const table = try b.f32s(positions * 64);
    for (prompt_rows) |rows| {
        const R: usize = rows;
        const s = b.open();
        const v = try b.bf16(R * dim);
        const quant = try b.pair(R * dim * 2);
        const strides = .{ .k = dim, .nb = rows, .na = 1, .sa = 0, .sb = dim, .ta = 0, .tb = dim };
        try pl.fused.actq(&b.p.fused, s.e, cv(fu, v), cv(fu, quant[0]), strides);
        pf.actqV8(p, s.e, cv(pf.Ref, v), cv(pf.Ref, quant[1]), strides);

        const q = try b.bf16(R * heads * head);
        const turned = try b.pair(R * heads * head * 2);
        @memcpy(turned[1].buf.slice(u8, R * heads * head * 2), q.buf.slice(u8, R * heads * head * 2));
        const pos = try b.raw(R * 4);
        for (pos.buf.slice(i32, R), 0..) |*at, r| at.* = @intCast((r * 3) % positions);
        try pl.glue.rope(&b.p.glue, s.e, q, turned[0], pos, table, rows, heads, head, positions);
        pf.ropeInplace(p, s.e, cv(pf.Ref, turned[1]), cv(pf.Ref, pos), cv(pf.Ref, table), rows, heads, head, positions);

        const eout = try b.bf16(R * topk * dim);
        const where = try b.raw(R * topk * 4);
        const ids = try b.raw(R * topk * 4);
        for (where.buf.slice(u32, R * topk), 0..) |*at, i| at.* = @intCast((i * 5 + 3) % (R * topk));
        if (rows > 1) where.buf.slice(u32, R * topk)[topk + 1] = 0xFFFF_FFFF;
        for (ids.buf.slice(u32, R * topk)) |*at| at.* = b.rng.random().uintLessThan(u32, experts);
        const ones = try b.raw(R * topk * 4);
        @memset(ones.buf.slice(f32, R * topk), 1);
        const sh = try b.bf16(R * dim);
        const res = try b.bf16(R * 4 * dim);
        const post = try b.f32s(R * 4);
        const comb = try b.f32s(R * 16);
        const sum = try b.raw(R * dim * 4);
        const branch = try b.raw(R * dim * 2);
        const y = try b.pair(R * 4 * dim * 2);
        const y2 = try b.raw(R * 4 * dim * 2);
        const call: pl.experts.Call = .{ .rows = rows, .k = dim, .n = 2048, .experts = experts, .topk = topk };
        const route: pl.experts.Route = .{ .ids = cv(xr, ids), .weights = cv(xr, ones), .slots = cv(xr, ids), .nslots = cv(xr, ids), .pairs = cv(xr, ids), .where = cv(xr, where) };
        pl.experts.combine(&b.p.experts, s.e, cv(xr, eout), route, cv(xr, ones), cv(xr, sum), true, call);
        pf.combineJoinpostV4(p, s.e, cv(pf.Ref, eout), cv(pf.Ref, where), cv(pf.Ref, ids), cv(pf.Ref, sh), cv(pf.Ref, res), cv(pf.Ref, post), cv(pf.Ref, comb), cv(pf.Ref, y[1]), rows, dim, topk, pl.experts.perGroup(call));
        s.e.barrier();
        const gk = pl.glue_k;
        gk.moeJoin(&b.p.glue_k, s.e, cv(gk.Ref, sum), cv(gk.Ref, sh), cv(gk.Ref, branch), rows * dim);
        pf.joinpostV4(p, s.e, cv(pf.Ref, sum), cv(pf.Ref, sh), cv(pf.Ref, res), cv(pf.Ref, post), cv(pf.Ref, comb), cv(pf.Ref, y2), rows, dim);
        s.e.barrier();
        pl.hc.post(&b.p.hc, s.e, cv(ch, branch), cv(ch, res), cv(ch, post), cv(ch, comb), cv(ch, y[0]), rows, dim);
        try Bench.close(s);
        b.same("prompt actq", rows, dim, quant);
        b.same("prompt rope", rows, head, turned);
        b.same("prompt combine_joinpost", rows, dim, y);
        b.same("prompt joinpost", rows, dim, .{ y[0], y2 });
    }
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

test "dsv41 turbo bytes: CSA2 NAX Split-K merge fused oq, xdec r1..r4 tiers, and 256T route_turbo match 0-ULP references" {
    var b = try Bench.init();
    defer b.deinit();
    const np = b.p.attn.decodeNax() orelse return error.SkipZigTest;
    const xd = if (b.p.xdec) |*q| q else return error.SkipZigTest;
    const pt = b.p.gate_plan_turbo orelse return error.SkipZigTest;
    const sources = @import("kernel_sources");
    var np40 = try pl.attn.nax.Pipelines.loadSourceWith(b.device, sources.dsv41.csa2_nax, .{ .language = mtl.types.languageVersion(4, 0) });
    defer np40.deinit();
    var xd40 = try pl.xdec.Pipelines.loadSourceWith(b.device, sources.dsv41.xdec, .{ .language = mtl.types.languageVersion(4, 0) });
    defer xd40.deinit();
    const heads: u32 = 64;
    const groups: u32 = 8;
    const kg: u32 = (heads / groups) * 512;
    for ([_]u32{ 1, 4 }) |rows| {
        const total: usize = @as(usize, rows) * heads * 512;
        const q = try b.bf16(total);
        const win = try b.bf16(128 * 512);
        const idx = try b.raw(@as(usize, rows) * 512 * 4);
        @memset(idx.buf.slice(i32, @as(usize, rows) * 512), -1);
        const meta = try b.raw(@as(usize, rows) * 32);
        @memset(meta.buf.slice(i32, @as(usize, rows) * 8), 0);
        for (0..rows) |r| meta.buf.slice(i32, @as(usize, rows) * 8)[r * 8] = @intCast(16 + r);
        const sk = try b.f32s(heads);
        const cs = try b.f32s(64 * 64);
        const o_ref = try b.raw(total * 2);
        const oq = try b.pair(total * 2);
        const oq40 = try b.raw(total * 2);
        const bind: pl.attn.nax.Bind = .{ .q = cv(pl.attn.nax.Ref, q), .w = cv(pl.attn.nax.Ref, win), .c = cv(pl.attn.nax.Ref, win), .i = cv(pl.attn.nax.Ref, idx), .m = cv(pl.attn.nax.Ref, meta), .sk = cv(pl.attn.nax.Ref, sk), .cs = cv(pl.attn.nax.Ref, cs), .o = cv(pl.attn.nax.Ref, o_ref) };
        const cl: pl.attn.nax.Call = .{ .rows = rows, .heads = heads, .out = .bf16 };
        const s = b.open();
        try pl.attn.nax.encodeDecode(np, s.e, bind, cl, 0);
        s.e.barrier();
        try pl.fused.actq(&b.p.fused, s.e, cv(pl.fused.Ref, o_ref), cv(pl.fused.Ref, oq[0]), .{ .k = kg, .nb = rows, .na = groups, .sa = kg, .sb = heads * 512, .ta = rows * kg, .tb = kg });
        s.e.barrier();
        _ = try pl.attn.nax.encodeDecodeWithOq(np, s.e, bind, cl, 0, cv(pl.attn.nax.Ref, oq[1]), groups);
        s.e.barrier();
        _ = try pl.attn.nax.encodeDecodeWithOq(&np40, s.e, bind, cl, 0, cv(pl.attn.nax.Ref, oq40), groups);
        try Bench.close(s);
        b.same("csa2 nax fused oq", rows, heads * 512, oq);
        b.same("csa2 nax metal4.0 oq", rows, heads * 512, .{ oq[0], oq40 });
    }
    // 2. xdec r1/r2/r6 + Metal 4.0 vs r6 reference across 1, 2, 6, 7 rows
    var r6_only = xd.*;
    r6_only.up_tiers = @splat(xd.up_tiers[2]);
    r6_only.down_tiers = @splat(xd.down_tiers[2]);
    const k: u32 = 512;
    const n: u32 = 256;
    const ex_n: u32 = 8;
    const tk: u32 = 6;
    const per_ex: usize = 2 * n * (k / 2 + k / 32) + k * (n / 2 + n / 32);
    const wbuf = try b.raw(ex_n * per_ex);
    for (wbuf.buf.slice(u8, ex_n * per_ex)) |*byte| byte.* = @truncate(b.rng.random().int(u8) & 0x7F);
    const tab = try b.raw(ex_n * @sizeOf(pl.experts.ExpertPtrs));
    const base_a = wbuf.buf.gpuAddress();
    for (tab.buf.slice(pl.experts.ExpertPtrs, ex_n), 0..) |*ep, ei| {
        const a0 = base_a + ei * per_ex;
        ep.* = .{ .w1p = a0, .w1s = a0 + n * (k / 2), .w3p = a0 + n * (k / 2 + k / 32), .w3s = a0 + n * (k + k / 32), .w2p = a0 + 2 * n * (k / 2 + k / 32), .w2s = a0 + 2 * n * (k / 2 + k / 32) + k * (n / 2) };
    }
    for ([_]u32{ 1, 2, 6, 7 }) |rows| {
        const npairs = rows * tk;
        const x = try b.bf16(rows * k);
        const slots = try b.raw(ex_n * 3 * 4);
        slots.buf.slice(u32, 3)[0] = 0;
        slots.buf.slice(u32, 3)[1] = 0;
        slots.buf.slice(u32, 3)[2] = rows;
        const nslots = try b.raw(4);
        nslots.buf.slice(u32, 1)[0] = 1;
        const pairs = try b.raw(npairs * 4);
        for (0..rows) |r| pairs.buf.slice(u32, npairs)[r] = @intCast(r * tk);
        const rw = try b.f32s(npairs);
        const act = try b.pair(npairs * n * 2);
        const act40 = try b.raw(npairs * n * 2);
        const dn = try b.pair(npairs * k * 2);
        const dn40 = try b.raw(npairs * k * 2);
        const rt: pl.experts.Route = .{ .ids = cv(pl.experts.Ref, pairs), .weights = cv(pl.experts.Ref, rw), .slots = cv(pl.experts.Ref, slots), .nslots = cv(pl.experts.Ref, nslots), .pairs = cv(pl.experts.Ref, pairs), .where = cv(pl.experts.Ref, pairs) };
        const cl: pl.experts.Call = .{ .rows = rows, .k = k, .n = n, .experts = ex_n, .topk = tk };
        const s = b.open();
        pl.experts.use(s.e, &.{wbuf.buf});
        pl.xdec.encodeUp(&r6_only, s.e, cv(pl.experts.Ref, x), cv(pl.experts.Ref, tab), rt, cv(pl.experts.Ref, act[0]), cl, 7.0);
        pl.xdec.encodeUp(xd, s.e, cv(pl.experts.Ref, x), cv(pl.experts.Ref, tab), rt, cv(pl.experts.Ref, act[1]), cl, 7.0);
        pl.xdec.encodeUp(&xd40, s.e, cv(pl.experts.Ref, x), cv(pl.experts.Ref, tab), rt, cv(pl.experts.Ref, act40), cl, 7.0);
        s.e.barrier();
        pl.xdec.encodeDown(&r6_only, s.e, cv(pl.experts.Ref, act[0]), cv(pl.experts.Ref, tab), rt, cv(pl.experts.Ref, dn[0]), cl);
        pl.xdec.encodeDown(xd, s.e, cv(pl.experts.Ref, act[1]), cv(pl.experts.Ref, tab), rt, cv(pl.experts.Ref, dn[1]), cl);
        pl.xdec.encodeDown(&xd40, s.e, cv(pl.experts.Ref, act40), cv(pl.experts.Ref, tab), rt, cv(pl.experts.Ref, dn40), cl);
        try Bench.close(s);
        b.same("xdec up tier", rows, tk * n, act);
        b.same("xdec up metal4.0", rows, tk * n, .{ act[0], act40 });
        b.same("xdec down tier", rows, tk * k, dn);
        b.same("xdec down metal4.0", rows, tk * k, .{ dn[0], dn40 });
    }
    for ([_]u32{ 1, 4, 16 }) |rows| {
        const x = try b.bf16(rows * 512);
        const gw = try b.bf16(384 * 512);
        const bias = try b.f32s(384);
        const img = try b.raw(rows);
        @memset(img.buf.slice(u8, rows), 0);
        const sync = try b.raw(16);
        @memset(sync.buf.slice(u8, 16), 0);
        const pk = try b.pair(rows * 6 * 4);
        const wt = try b.pair(rows * 6 * 4);
        const pl0 = [4]Ref{ try b.raw(12 * rows * 6), try b.raw(4), try b.raw(4 * rows * 6), try b.raw(4 * rows * 6) };
        const pl1 = [4]Ref{ try b.raw(12 * rows * 6), try b.raw(4), try b.raw(4 * rows * 6), try b.raw(4 * rows * 6) };
        const s = b.open();
        pl.glue.gatePlan(b.p.gate_plan, s.e, .{ .logits = try b.raw(rows * 384 * 4), .bias = bias, .bias_vl = bias, .image = img, .picks = pk[0], .weights = wt[0] }, pl0, x, gw, sync, rows, 512, 384, 6, 1.5);
        s.e.barrier();
        pl.glue.gatePlanTurbo(pt, s.e, .{ .logits = try b.raw(rows * 384 * 4), .bias = bias, .bias_vl = bias, .image = img, .picks = pk[1], .weights = wt[1] }, pl1, x, gw, sync, rows, 512, 384, 6, 1.5);
        try Bench.close(s);
        b.same("route_turbo picks", rows, 6 * 2, pk);
        b.same("route_turbo weights", rows, 6 * 2, wt);
    }
    try std.testing.expectEqual(@as(usize, 0), b.bad);
}

test {
    _ = @import("turbo_fallback_test.zig");
}
