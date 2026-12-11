//! `tf-tp-test xchg`: the two-card TP mailbox check and timing suite, without NCCL.
const std = @import("std");
const cuda = @import("cuda");
const tp = @import("tp");

const Mailbox = tp.mailbox.Mailbox;
const reference = tp.reference;

/// A slot of 4 MiB a rank: Flash-Next's (a 2,048-row prompt gather runs as 4 launches).
const slot = 4 << 20;

const T = struct {
    d: *const cuda.Driver,
    b: *tp.Bootstrap,
    rank: u32,
    world: u32,
    stream: cuda.Stream,
    passes: u32 = 0,
    failures: u32 = 0,

    fn verdict(t: *T, ok: bool, comptime what: []const u8, args: anytype) void {
        if (ok) t.passes += 1 else t.failures += 1;
        std.debug.print("{s} rank {d}: " ++ what ++ "\n", .{ if (ok) "PASS" else "FAIL", t.rank } ++ args);
    }

    fn barrier(t: *T) !void {
        try t.b.agree("xchg", "barrier");
    }

    fn sync(t: *T, m: *Mailbox) !bool {
        try t.stream.synchronize();
        m.check() catch |e| {
            std.debug.print("FAIL rank {d}: mailbox check: {t}\n", .{ t.rank, e });
            return false;
        };
        return true;
    }
};

pub fn run(cfg: tp.Config, image: []const u8) !u8 {
    if (cfg.world != 2) {
        std.debug.print("FAIL xchg takes TF_TP_WORLD=2 (a two-card split)\n", .{});
        return 2;
    }
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, @intCast(cfg.device));
    defer ctx.deinit();
    var name_buf: [128]u8 = undefined;
    std.debug.print("INFO rank {d}/{d} on {s} (sm_{d}), mailbox kernel {d} B\n", .{ cfg.rank, cfg.world, try ctx.name(&name_buf), try ctx.capability(), image.len });
    var b = try tp.Bootstrap.open(cfg);
    defer b.close();
    var t: T = .{ .d = &driver, .b = &b, .rank = cfg.rank, .world = cfg.world, .stream = try cuda.Stream.init(&driver, true) };
    defer t.stream.deinit();
    const inbox: tp.config.Inbox = if (@import("sys").environment.Process.get(.{}, "TF_TP_INBOX") == null) .auto else cfg.mailbox_inbox;

    // 1. the planted probe fault must refuse device inboxes and leave working host inboxes
    {
        var m = try Mailbox.init(&driver, &b, image, .{ .max_bytes = slot, .timeout_ns = cfg.mailbox_timeout_ns, .inbox = .auto, .plant_probe_fault = true, .probe_timeout_ns = 5 * std.time.ns_per_s, .ll_max_bytes = cfg.mailbox_ll_bytes, .ce_min_bytes = cfg.mailbox_ce_bytes });
        defer m.deinit();
        t.verdict(!m.isDirect(), "planted probe fault (rank 0 flips one bit of its patterns): device inboxes {s}", .{if (m.isDirect()) "KEPT (the probe did not see it)" else "refused, host inboxes in use"});
        try exchanges(&t, &m, "fallback", &.{ 1, 8, 128 });
    }
    try t.barrier();

    // 2. the mailbox as asked
    var m = Mailbox.init(&driver, &b, image, .{ .max_bytes = slot, .timeout_ns = cfg.mailbox_timeout_ns, .inbox = inbox, .ll_max_bytes = cfg.mailbox_ll_bytes, .ce_min_bytes = cfg.mailbox_ce_bytes }) catch |e| {
        std.debug.print("FAIL rank {d}: the mailbox did not open with TF_TP_INBOX={t}: {t}\n", .{ t.rank, inbox, e });
        return 1;
    };
    defer m.deinit();
    m.setCopyEngineScope(true); // the test stands for a caller whose exchanges overlap other work
    const label = if (m.isDirect()) "device" else "host";
    std.debug.print("INFO rank {d}: TF_TP_INBOX={t}: inboxes in {s} memory\n", .{ t.rank, inbox, if (m.isDirect()) "card" else "host" });
    if (inbox != .host) t.verdict(m.isDirect() or inbox == .auto, "TF_TP_INBOX={t}: device inboxes {s}", .{ inbox, if (m.isDirect()) "in use" else "refused by the probe" });
    try exchanges(&t, &m, label, &.{ 1, 8, 16, 128, 2048 });
    try graphs(&t, &m, label);
    try t.barrier();
    std.debug.print("SUMMARY rank {d}: {d} passed, {d} failed\n", .{ t.rank, t.passes, t.failures });
    return if (t.failures == 0 and t.passes > 0) 0 else 1;
}

/// Rank q's bytes of one call: reference.fill's values for (q, seed).
fn data(gpa: std.mem.Allocator, ty: tp.DType, q: u32, n: usize, seed: u64) ![]u8 {
    const out = try gpa.alloc(u8, n);
    reference.fill(out, ty, q, seed);
    return out;
}

/// Pairs of rank q: value and id; every 5th row ties across ranks, every 7th row has a NaN on rank 1, every 11th on...
fn pairs(gpa: std.mem.Allocator, q: u32, rows: usize, seed: u64) ![]u8 {
    const out = try gpa.alloc(u8, rows * 8);
    var rng = std.Random.DefaultPrng.init(seed ^ (@as(u64, q) *% 0x9E3779B97F4A7C15));
    for (0..rows) |i| {
        var v: f32 = rng.random().float(f32) * 20 - 10;
        if (i % 5 == 0) v = 3.5;
        if (i % 7 == 0 and q == 1) v = std.math.nan(f32);
        if (i % 11 == 0 and q == 0) v = std.math.nan(f32);
        const id: u32 = @intCast(q * 124160 + (i * 977) % 124160);
        std.mem.writeInt(u32, out[8 * i ..][0..4], @bitCast(v), .little);
        std.mem.writeInt(u32, out[8 * i + 4 ..][0..4], id, .little);
    }
    return out;
}

/// The pick's rule on the host: rank 1's pair where its value is strictly greater than rank 0's, else rank 0's.
fn pickRef(out: []u8, r0: []const u8, r1: []const u8) void {
    for (0..out.len / 8) |i| {
        const a: f32 = @bitCast(std.mem.readInt(u32, r0[8 * i ..][0..4], .little));
        const b: f32 = @bitCast(std.mem.readInt(u32, r1[8 * i ..][0..4], .little));
        @memcpy(out[8 * i ..][0..8], if (b > a) r1[8 * i ..][0..8] else r0[8 * i ..][0..8]);
    }
}

fn firstDiff(a: []const u8, b: []const u8) ?usize {
    if (a.len != b.len) return 0;
    for (a, b, 0..) |x, y, i| if (x != y) return i;
    return null;
}

/// IEEE-754 round-to-nearest-even (matches CUDA __float2int_rn).
fn rintEven(x: f32) i32 {
    const f = @floor(x);
    const d = x - f;
    if (d > 0.5) return @intFromFloat(f + 1.0);
    if (d < 0.5) return @intFromFloat(f);
    const fi: i32 = @intFromFloat(f);
    return if ((fi & 1) == 0) fi else fi + 1;
}

/// Host reference for per-256-col Q16 pack+unpack+rank-order FP32 sum (exact match to tp_ce_pack_q16 + sum_q16_bytes).
fn sumQ16Ref(out: []u8, r0: []const u8, r1: []const u8) f64 {
    const count = r0.len / 4;
    const slices = count / 256;
    var max_rel: f64 = 0;
    for (0..slices) |sc| {
        const base = sc * 256;
        var dq: [2][256]f32 = undefined;
        var amax_pair: f64 = 0;
        for ([2][]const u8{ r0, r1 }, 0..) |raw, q| {
            var bm: f32 = 0;
            for (0..256) |j| {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw[(base + j) * 4 ..][0..4], .little));
                const av = @abs(v);
                if (!std.math.isFinite(v)) {
                    bm = std.math.inf(f32);
                } else if (av > bm) bm = av;
            }
            if (bm > amax_pair) amax_pair = bm;
            const ok = bm >= 1.0e-33 and std.math.isFinite(bm);
            const scale: f32 = if (ok) bm * (1.0 / 32767.0) else if (std.math.isFinite(bm)) 0.0 else std.math.nan(f32);
            const inv: f32 = if (ok) 32767.0 / bm else 0.0;
            for (0..256) |j| {
                const v: f32 = @bitCast(std.mem.readInt(u32, raw[(base + j) * 4 ..][0..4], .little));
                if (!ok) {
                    dq[q][j] = if (std.math.isFinite(bm)) 0.0 else scale;
                } else {
                    const qi: i32 = rintEven(v * inv);
                    const c = std.math.clamp(qi, -32767, 32767);
                    dq[q][j] = @as(f32, @floatFromInt(c)) * scale;
                }
            }
        }
        for (0..256) |j| {
            const sum: f32 = dq[0][j] + dq[1][j];
            std.mem.writeInt(u32, out[(base + j) * 4 ..][0..4], @bitCast(sum), .little);
            if (amax_pair > 0) {
                const v0: f32 = @bitCast(std.mem.readInt(u32, r0[(base + j) * 4 ..][0..4], .little));
                const v1: f32 = @bitCast(std.mem.readInt(u32, r1[(base + j) * 4 ..][0..4], .little));
                const exact = @as(f64, v0) + @as(f64, v1);
                const rel = @abs(@as(f64, sum) - exact) / amax_pair;
                if (rel > max_rel) max_rel = rel;
            }
        }
    }
    return max_rel;
}

/// Every call shape at each row count, against the host reference.
fn exchanges(t: *T, m: *Mailbox, label: []const u8, rows_list: []const usize) !void {
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const peer = 1 - t.rank;
    for (rows_list, 0..) |rows, k| {
        _ = arena_state.reset(.retain_capacity);
        const seed: u64 = 0x7870_0000 + k;
        // gatherRows: the mixer's 3,072 bf16 a row a card, and (at <= 128 rows) a card's 124,160 logits a row
        for ([_]usize{ 6144, 248320 }) |rb| {
            if (rb == 248320 and rows > 128) continue;
            const mine = try data(a, .bf16, t.rank, rows * rb, seed);
            const theirs = try data(a, .bf16, peer, rows * rb, seed);
            const want = try a.alloc(u8, rows * 2 * rb);
            for (0..rows) |i| {
                @memcpy(want[i * 2 * rb + t.rank * rb ..][0..rb], mine[i * rb ..][0..rb]);
                @memcpy(want[i * 2 * rb + peer * rb ..][0..rb], theirs[i * rb ..][0..rb]);
            }
            var src = try cuda.DeviceBuffer.fromHost(t.d, mine);
            defer src.free();
            var dst = try cuda.DeviceBuffer.alloc(t.d, want.len);
            defer dst.free();
            try dst.fill8(0xA5, null);
            try m.gatherRows(dst.ptr, src.ptr, rows, rb, t.stream.handle);
            const got = try a.alloc(u8, want.len);
            const synced = try t.sync(m);
            try dst.download(0, got);
            const diff = firstDiff(got, want);
            t.verdict(synced and diff == null, "{s} gatherRows {d} rows x {d} B a card ({d} launches): {d} bytes, first difference {?d}", .{ label, rows, rb, launches(rows * rb, rb), want.len, diff });
        }
        // sums: the expert sum (2,560 bf16 a row), out of place and in place; verification mode's 11 x 2,560 fp32
        for ([_]struct { ty: tp.DType, per_row: usize, in_place: bool }{ .{ .ty = .bf16, .per_row = 2560, .in_place = false }, .{ .ty = .bf16, .per_row = 2560, .in_place = true }, .{ .ty = .f32, .per_row = 11 * 2560, .in_place = false } }) |c| {
            if (c.ty == .f32 and rows > 128) continue;
            const n = rows * c.per_row * c.ty.size();
            const ins = [2][]u8{ try data(a, c.ty, 0, n, seed + 1), try data(a, c.ty, 1, n, seed + 1) };
            const want = try a.alloc(u8, n);
            reference.reduce(want, &.{ ins[0], ins[1] }, c.ty, .sum);
            var src = try cuda.DeviceBuffer.fromHost(t.d, ins[t.rank]);
            defer src.free();
            var dst = if (c.in_place) src else try cuda.DeviceBuffer.alloc(t.d, n);
            defer if (!c.in_place) dst.free();
            try m.sum(src.ptr, dst.ptr, rows * c.per_row, c.ty, t.stream.handle);
            const got = try a.alloc(u8, n);
            const synced = try t.sync(m);
            try dst.download(0, got);
            const diff = firstDiff(got, want);
            t.verdict(synced and diff == null, "{s} sum {t} {d} rows x {d}{s} ({d} launches): {d} bytes, first difference {?d}", .{ label, c.ty, rows, c.per_row, if (c.in_place) " in place" else "", launches(n, 16), n, diff });
        }
        // sumQ16: per-256-col block-scaled int16 (528 B/slice), in place, across both flag and CE paths (edge-case s...
        {
            const count = rows * 2560;
            const n = count * 4;
            const ins = [2][]u8{ try data(a, .f32, 0, n, seed + 5), try data(a, .f32, 1, n, seed + 5) };
            // Plant an edge-case slice (zeros + subnormals < 1e-33) in slice 0 on rank 0 to test underflow guard.
            for (0..256) |j| {
                const ev: f32 = if (j % 2 == 0) 0.0 else 1.0e-36;
                std.mem.writeInt(u32, ins[0][j * 4 ..][0..4], @bitCast(ev), .little);
            }
            const want = try a.alloc(u8, n);
            const max_rel = sumQ16Ref(want, ins[0], ins[1]);
            var buf = try cuda.DeviceBuffer.fromHost(t.d, ins[t.rank]);
            defer buf.free();
            var scratch = try cuda.DeviceBuffer.alloc(t.d, (count / 256) * 528);
            defer scratch.free();
            try m.sumQ16(buf.ptr, buf.ptr, scratch.ptr, count, t.stream.handle);
            const got = try a.alloc(u8, n);
            const synced = try t.sync(m);
            try buf.download(0, got);
            // Allow at most 1 ULP tie difference from GPU rint/fdiv vs host round; check exact FP64 error bound & pe...
            var max_gpu_rel: f64 = 0;
            var max_ref_rel: f64 = 0;
            var all_finite = true;
            for (0..count / 256) |sc| {
                const base = sc * 256;
                var amax: f64 = 0;
                for (0..256) |j| {
                    const v0: f32 = @bitCast(std.mem.readInt(u32, ins[0][(base + j) * 4 ..][0..4], .little));
                    const v1: f32 = @bitCast(std.mem.readInt(u32, ins[1][(base + j) * 4 ..][0..4], .little));
                    amax = @max(amax, @max(@abs(@as(f64, v0)), @abs(@as(f64, v1))));
                }
                for (0..256) |j| {
                    const g_bits = std.mem.readInt(u32, got[(base + j) * 4 ..][0..4], .little);
                    const w_bits = std.mem.readInt(u32, want[(base + j) * 4 ..][0..4], .little);
                    const g: f32 = @bitCast(g_bits);
                    const w: f32 = @bitCast(w_bits);
                    if (!std.math.isFinite(g)) all_finite = false;
                    if (amax > 0) {
                        const v0: f32 = @bitCast(std.mem.readInt(u32, ins[0][(base + j) * 4 ..][0..4], .little));
                        const v1: f32 = @bitCast(std.mem.readInt(u32, ins[1][(base + j) * 4 ..][0..4], .little));
                        const rel = @abs(@as(f64, g) - (@as(f64, v0) + @as(f64, v1))) / amax;
                        if (rel > max_gpu_rel) max_gpu_rel = rel;
                        const rref = @abs(@as(f64, g) - @as(f64, w)) / amax;
                        if (rref > max_ref_rel) max_ref_rel = rref;
                    } else if (g != 0.0) {
                        all_finite = false;
                    }
                }
            }
            // Cross-rank bit-for-bit check via exchangeBytes of the first 4096 bytes of output.
            const cmp_n = @min(n, 4096);
            var peer_out = try cuda.DeviceBuffer.alloc(t.d, cmp_n);
            defer peer_out.free();
            try m.exchangeBytes(buf.ptr, peer_out.ptr, cmp_n, t.stream.handle);
            const peer_got = try a.alloc(u8, cmp_n);
            const synced2 = try t.sync(m);
            try peer_out.download(0, peer_got);
            const rank_diff = firstDiff(got[0..cmp_n], peer_got);
            // Planted fault control: flip 1 bit in peer_got and assert firstDiff catches it.
            peer_got[cmp_n / 2] ^= 0x01;
            const planted_red = firstDiff(got[0..cmp_n], peer_got) != null;
            const ok = synced and synced2 and all_finite and rank_diff == null and planted_red and max_gpu_rel <= 1.0e-4 and max_ref_rel <= 1.0e-6;
            t.verdict(ok, "{s} sumQ16 {d} rows x 2560 in place: rank_diff={?d}, planted_red={}, max_rel={e:.2} (ref {e:.2}), gpu_vs_ref={e:.2}", .{ label, rows, rank_diff, planted_red, max_gpu_rel, max_rel, max_ref_rel });
        }
        // pick, in place
        {
            const ps = [2][]u8{ try pairs(a, 0, rows, seed + 2), try pairs(a, 1, rows, seed + 2) };
            const want = try a.alloc(u8, rows * 8);
            pickRef(want, ps[0], ps[1]);
            var buf = try cuda.DeviceBuffer.fromHost(t.d, ps[t.rank]);
            defer buf.free();
            try m.pick(buf.ptr, rows, t.stream.handle);
            const got = try a.alloc(u8, rows * 8);
            const synced = try t.sync(m);
            try buf.download(0, got);
            const diff = firstDiff(got, want);
            var from_peer: usize = 0;
            for (0..rows) |i| from_peer += @intFromBool(std.mem.eql(u8, want[8 * i ..][0..8], ps[peer][8 * i ..][0..8]) and !std.mem.eql(u8, want[8 * i ..][0..8], ps[t.rank][8 * i ..][0..8]));
            t.verdict(synced and diff == null, "{s} pick {d} rows (ties, NaN on either rank): first difference {?d}; {d} rows took the peer's pair", .{ label, rows, diff, from_peer });
        }
    }
    // a gather and an exchange past a slot (the drafter's candidates fit one; a long one runs in parts)
    _ = arena_state.reset(.retain_capacity);
    for ([_]usize{ 128 * 128, slot + 4096 + 48 }) |n| {
        const mine = try data(a, .u8, t.rank, n, 99);
        const theirs = try data(a, .u8, peer, n, 99);
        var all = try cuda.DeviceBuffer.alloc(t.d, 2 * n);
        defer all.free();
        try all.upload(t.rank * n, mine); // in place: this rank's shard at its own place
        try m.allGatherBytes(all.ptr + t.rank * n, all.ptr, n, t.stream.handle);
        var ex = try cuda.DeviceBuffer.alloc(t.d, n);
        defer ex.free();
        try m.exchangeBytes(all.ptr + t.rank * n, ex.ptr, n, t.stream.handle);
        const got = try a.alloc(u8, 3 * n);
        const synced = try t.sync(m);
        try all.download(0, got[0 .. 2 * n]);
        try ex.download(0, got[2 * n ..]);
        const want = try a.alloc(u8, 3 * n);
        @memcpy(want[t.rank * n ..][0..n], mine);
        @memcpy(want[peer * n ..][0..n], theirs);
        @memcpy(want[2 * n ..], theirs);
        const diff = firstDiff(got, want);
        t.verdict(synced and diff == null, "{s} allGatherBytes in place + exchangeBytes of {d} bytes ({d} launches): first difference {?d}", .{ label, n, launches(n, 1), diff });
    }
}

fn launches(total: usize, unit: usize) usize {
    const per = @max(unit, slot / unit * unit);
    return (total + per - 1) / per;
}

/// One layer's exchanges at 64 rows captured once (gather, sum, pick), replayed three times with fresh inputs, an ea...
fn graphs(t: *T, m: *Mailbox, label: []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const rows = 64;
    const peer = 1 - t.rank;
    var g_src = try cuda.DeviceBuffer.alloc(t.d, rows * 6144);
    defer g_src.free();
    var g_dst = try cuda.DeviceBuffer.alloc(t.d, rows * 12288);
    defer g_dst.free();
    var s_buf = try cuda.DeviceBuffer.alloc(t.d, rows * 5120);
    defer s_buf.free();
    var p_buf = try cuda.DeviceBuffer.alloc(t.d, rows * 8);
    defer p_buf.free();
    var e_buf = try cuda.DeviceBuffer.alloc(t.d, 4096);
    defer e_buf.free();
    try cuda.graph.beginCapture(t.stream, .thread_local);
    const err: ?anyerror = blk: {
        m.gatherRows(g_dst.ptr, g_src.ptr, rows, 6144, t.stream.handle) catch |e| break :blk e;
        m.sum(s_buf.ptr, s_buf.ptr, rows * 2560, .bf16, t.stream.handle) catch |e| break :blk e;
        m.pick(p_buf.ptr, rows, t.stream.handle) catch |e| break :blk e;
        break :blk null;
    };
    var g = try cuda.graph.endCapture(t.stream);
    defer g.deinit();
    if (err) |e| return e;
    var exec = try g.instantiate();
    defer exec.deinit();
    for (0..3) |rep| {
        _ = arena_state.reset(.retain_capacity);
        const seed: u64 = 0x6772_0000 + rep;
        const gm = try data(a, .bf16, t.rank, rows * 6144, seed);
        const gp = try data(a, .bf16, peer, rows * 6144, seed);
        const ss = [2][]u8{ try data(a, .bf16, 0, rows * 5120, seed + 1), try data(a, .bf16, 1, rows * 5120, seed + 1) };
        const ps = [2][]u8{ try pairs(a, 0, rows, seed + 2), try pairs(a, 1, rows, seed + 2) };
        try g_src.upload(0, gm);
        try s_buf.upload(0, ss[t.rank]);
        try p_buf.upload(0, ps[t.rank]);
        const eager_in = try data(a, .f32, t.rank, 4096, seed + 3);
        try e_buf.upload(0, eager_in);
        try exec.launchOn(t.stream);
        try m.sum(e_buf.ptr, e_buf.ptr, 1024, .f32, t.stream.handle); // eager, between replays
        const synced = try t.sync(m);
        const got_g = try a.alloc(u8, rows * 12288);
        try g_dst.download(0, got_g);
        const got_s = try a.alloc(u8, rows * 5120);
        try s_buf.download(0, got_s);
        const got_p = try a.alloc(u8, rows * 8);
        try p_buf.download(0, got_p);
        const want_g = try a.alloc(u8, rows * 12288);
        for (0..rows) |i| {
            @memcpy(want_g[i * 12288 + t.rank * 6144 ..][0..6144], gm[i * 6144 ..][0..6144]);
            @memcpy(want_g[i * 12288 + peer * 6144 ..][0..6144], gp[i * 6144 ..][0..6144]);
        }
        const want_s = try a.alloc(u8, rows * 5120);
        reference.reduce(want_s, &.{ ss[0], ss[1] }, .bf16, .sum);
        const want_p = try a.alloc(u8, rows * 8);
        pickRef(want_p, ps[0], ps[1]);
        const ok = synced and firstDiff(got_g, want_g) == null and firstDiff(got_s, want_s) == null and firstDiff(got_p, want_p) == null;
        t.verdict(ok, "{s} graph replay {d} (gatherRows, in-place sum, pick at {d} rows; an eager sum after it): gather {?d}, sum {?d}, pick {?d}", .{ label, rep, rows, firstDiff(got_g, want_g), firstDiff(got_s, want_s), firstDiff(got_p, want_p) });
    }
}

const per_graph = 96;
const work_bytes = 1 << 20;
const cold_bytes = 256 << 20;

/// µs a replay of a graph of 96 x (copy of 1 MiB from cold memory, then `op` at `rows` if `with`).
fn stepGraph(t: *T, m: *Mailbox, bufs: *const Bufs, op: Op, rows: usize, with: bool, replays: u32) !f64 {
    try cuda.graph.beginCapture(t.stream, .thread_local);
    const err: ?anyerror = blk: {
        for (0..per_graph) |k| {
            const at = (k * work_bytes) % (cold_bytes - work_bytes);
            bufs.work.copyFrom(at, bufs.cold.ptr + (cold_bytes - work_bytes - at), work_bytes, t.stream.handle) catch |e| break :blk e;
            if (!with) continue;
            switch (op) {
                .sum => m.sum(bufs.src.ptr, bufs.dst.ptr, rows * 2560, .bf16, t.stream.handle) catch |e| break :blk e,
                .sum_f32 => m.sum(bufs.src.ptr, bufs.dst.ptr, rows * 2560, .f32, t.stream.handle) catch |e| break :blk e,
                .gather => m.gatherRows(bufs.dst.ptr, bufs.src.ptr, rows, 6144, t.stream.handle) catch |e| break :blk e,
                // the harness's gather ([2][rows x 6,144 B], the kernel's original gather): gatherRows' cost beside it
                .gather_flat => m.allGatherBytes(bufs.src.ptr, bufs.dst.ptr, rows * 6144, t.stream.handle) catch |e| break :blk e,
            }
        }
        break :blk null;
    };
    var g = try cuda.graph.endCapture(t.stream);
    defer g.deinit();
    if (err) |e| return e;
    var exec = try g.instantiate();
    defer exec.deinit();
    try exec.upload(t.stream);
    try exec.launchOn(t.stream); // warm
    try t.stream.synchronize();
    try t.barrier();
    var e0 = try cuda.Event.init(t.d, true);
    defer e0.deinit();
    var e1 = try cuda.Event.init(t.d, true);
    defer e1.deinit();
    try e0.record(t.stream);
    for (0..replays) |_| try exec.launchOn(t.stream);
    try e1.record(t.stream);
    try e1.synchronize();
    try m.check();
    return @as(f64, try cuda.Event.elapsedMs(e0, e1)) * 1000.0 / @as(f64, @floatFromInt(replays));
}

const Op = enum { sum, sum_f32, gather, gather_flat };

fn rowBytes(op: Op) usize {
    return switch (op) {
        .sum => 5120,
        .sum_f32 => 10240,
        .gather, .gather_flat => 6144,
    };
}
const Bufs = struct { cold: cuda.DeviceBuffer, work: cuda.DeviceBuffer, src: cuda.DeviceBuffer, dst: cuda.DeviceBuffer };

fn timing(t: *T, m: *Mailbox, label: []const u8) !void {
    var bufs: Bufs = .{
        .cold = try cuda.DeviceBuffer.alloc(t.d, cold_bytes),
        .work = try cuda.DeviceBuffer.alloc(t.d, cold_bytes),
        .src = try cuda.DeviceBuffer.alloc(t.d, 128 * 10240),
        .dst = try cuda.DeviceBuffer.alloc(t.d, 128 * 12288),
    };
    defer {
        bufs.cold.free();
        bufs.work.free();
        bufs.src.free();
        bufs.dst.free();
    }
    try bufs.cold.fill8(1, null);
    try bufs.src.fill8(0x3c, null);
    // heat soak (the method's ~10 s), base arm only; a fixed count, so both ranks meet at the same barriers
    for (0..30) |_| _ = try stepGraph(t, m, &bufs, .sum, 8, false, 1000);
    // 1-4 rows: one user's decode (two-rank calls this small take the LL kernel unless TF_TP_MAILBOX_LL_KB=0)
    for ([_]Op{ .sum, .sum_f32, .gather, .gather_flat }) |op| for ([_]usize{ 1, 2, 4, 8, 16, 32, 64, 128 }) |rows| {
        const replays: u32 = if (rows <= 16) 100 else 40;
        var adds: [3]f64 = undefined;
        var base_us: [3]f64 = undefined;
        var with_us: [3]f64 = undefined;
        for (0..3) |i| {
            base_us[i] = try stepGraph(t, m, &bufs, op, rows, false, replays);
            with_us[i] = try stepGraph(t, m, &bufs, op, rows, true, replays);
            adds[i] = (with_us[i] - base_us[i]) / per_graph;
        }
        std.mem.sort(f64, &adds, {}, std.sort.asc(f64));
        std.debug.print("RESULT {{\"inbox\":\"{s}\",\"rank\":{d},\"op\":\"{t}\",\"rows\":{d},\"bytes_a_rank\":{d},\"per_exchange_us\":{d:.2},\"min_us\":{d:.2},\"max_us\":{d:.2},\"base_step_us\":{d:.1},\"with_step_us\":{d:.1}}}\n", .{ label, t.rank, op, rows, rows * rowBytes(op), adds[1], adds[0], adds[2], base_us[1], with_us[1] });
    };
}
