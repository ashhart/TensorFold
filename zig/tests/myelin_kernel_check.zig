//! GPU 0-ULP bit-exactness and real M5 Max speedup verification for Myelin synthesized Metal kernels.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const lane = tf.lane_projection;
const myelin = tf.myelin;
const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

fn fillWeights(a: std.mem.Allocator, device: mtl.Device, order: lane.RegOrder, l: lane.Layout, rng: std.Random) !myelin.bench.WeightSet {
    const raw = try a.alloc(u32, l.weightWords());
    defer a.free(raw);
    for (raw) |*v| v.* = rng.int(u32);
    const scales = try a.alloc(u16, l.n * (l.k / 64));
    defer a.free(scales);
    const biases = try a.alloc(u16, l.n * (l.k / 64));
    defer a.free(biases);
    for (scales, biases) |*s, *b| {
        s.* = bf16(0.002 + rng.float(f32) * 0.02);
        b.* = bf16(-rng.float(f32) * 0.15);
    }
    const w = try device.buffer(l.weightWords() * 4, opts);
    errdefer w.deinit();
    const sb = try device.buffer(l.metadataElements() * 2, opts);
    errdefer sb.deinit();
    try lane.pack(l, raw, scales, biases, w.slice(u32, raw.len), sb.slice(u16, l.metadataElements()));
    if (l.format.bits == 4) {
        try order.run(&.{.{ .w = .{ .buf = w }, .n = l.n, .k = l.k }});
    } else {
        try lane.regOrder8(w.slice(u32, raw.len), l.n, l.k);
    }
    return .{ .w = .{ .buf = w }, .sb = .{ .buf = sb } };
}

fn verifyCorrectness(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, order: lane.RegOrder, rng: std.Random) !usize {
    var passed: usize = 0;
    const shapes = [_]struct { n: usize, k: usize, bits: u8, sk: u8 }{
        .{ .n = 96, .k = 256, .bits = 4, .sk = 1 },
        .{ .n = 128, .k = 512, .bits = 4, .sk = 2 },
        .{ .n = 128, .k = 512, .bits = 4, .sk = 4 },
        .{ .n = 96, .k = 256, .bits = 8, .sk = 2 },
    };
    const genomes = [_]myelin.Genome{
        .{ .sg_m = 2, .max_tg = true },
        .{ .sg_m = 4, .pf = 2, .swizzle = 4, .max_tg = true },
        .{ .rm = 2 },
        .{ .rm = 4, .swizzle = 2, .max_tg = true },
        .{ .tn = 2, .pf = 1, .max_tg = true },
        .{ .tn = 2, .pf = 2, .unroll = 2 },
        .{ .tn = 2, .compact_m1 = true, .pf = 0 },
        .{ .tn = 2, .compact_m1 = true, .inline_sums = true },
        .{ .tn = 4, .compact_m1 = true, .pf = 0 },
        .{ .tn = 4, .compact_m1 = true, .pf = 0, .max_tg = true },
        .{ .tn = 4, .compact_m1 = true, .pf = 0, .inline_sums = true },
        .{ .rm = 2, .tn = 2, .pf = 1 },
        .{ .rm = 2, .tn = 2, .pf = 0, .swizzle = 4, .max_tg = true },
        .{ .tn = 2, .inline_sums = true, .pf = 1 },
        .{ .rm = 1, .pf = 2, .unroll = 4, .swizzle = 4, .max_tg = true },
        .{ .inline_sums = true, .max_tg = true },
    };
    const max_rows: u32 = 160;
    for (shapes) |sh| {
        const base_l = lane.Layout{ .n = sh.n, .k = sh.k, .format = .{ .bits = sh.bits, .group = 64 }, .sk = sh.sk, .precompute_sums = true, .reg = true, .rows = lane.max_reg_rows };
        const wt = try fillWeights(a, device, order, base_l, rng);
        defer wt.w.buf.deinit();
        defer wt.sb.buf.deinit();
        const x = try device.buffer(@as(usize, max_rows) * sh.k * 2, opts);
        defer x.deinit();
        const xs_raw = x.slice(u16, @as(usize, max_rows) * sh.k);
        for (xs_raw) |*v| v.* = bf16((rng.float(f32) - 0.5) * 3.0);
        const given = try device.buffer((sh.k / 64) * @as(usize, max_rows) * 4, opts);
        defer given.deinit();
        const g_sl = given.slice(f32, (sh.k / 64) * @as(usize, max_rows));
        for (0..max_rows) |m| for (0..sh.k / 64) |grp| {
            var acc: f32 = 0;
            for (0..64) |i| acc += @as(f32, @bitCast(@as(u32, xs_raw[m * sh.k + grp * 64 + i]) << 16));
            g_sl[grp * max_rows + m] = acc;
        };
        const y_ref = try device.buffer(@as(usize, max_rows) * sh.n * 2, opts);
        defer y_ref.deinit();
        const y_cand = try device.buffer(@as(usize, max_rows) * sh.n * 2, opts);
        defer y_cand.deinit();
        const base_p = try lane.Projection.init(a, device, base_l);
        defer base_p.deinit();
        for (genomes) |gen| {
            const key = myelin.ShapeKey{ .n = @intCast(sh.n), .k = @intCast(sh.k), .bits = sh.bits, .group = 64, .sk = sh.sk, .phase = if (gen.inline_sums or gen.compact_m1) .decode else .prefill, .external_sums = !gen.inline_sums };
            if (!gen.isValid(key, false)) continue;
            const rows_list: []const u32 = if (gen.compact_m1) &.{1} else if (gen.inline_sums) &.{ 1, 7, 16 } else &.{ 1, 17, 65, 137 };
            for (rows_list) |rows| {
                const sums: ?lane.Sums = if (gen.inline_sums) null else .{ .ref = .{ .buf = given }, .stride = max_rows };
                const out = try myelin.bench.evaluate(a, io, device, queue, key, base_p, gen, &.{wt}, x, sums, y_ref, y_cand, rows, rows, null);
                defer if (out.projection) |p| p.deinit();
                if (!out.passed_exact or !out.bit_exact) {
                    var dbuf: [96]u8 = undefined;
                    std.debug.print("BIT MISMATCH n={d} k={d} q{d} sk={d} rows={d} dna={s}\n", .{ sh.n, sh.k, sh.bits, sh.sk, rows, gen.formatDna(&dbuf) });
                    return error.MyelinBitMismatch;
                }
                passed += 1;
            }
        }
    }
    return passed;
}

fn benchQwenShapes(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, order: lane.RegOrder, rng: std.Random, allow_sk: bool, verbose: bool) !void {
    const shapes = [_]struct { name: []const u8, n: u32, k: u32, sk: u8, rows: u32, phase: myelin.Phase, ext: bool }{
        .{ .name = "gate_up_prefill", .n = 34816, .k = 5120, .sk = 1, .rows = 512, .phase = .prefill, .ext = true },
        .{ .name = "down_prefill", .n = 5120, .k = 17408, .sk = 2, .rows = 512, .phase = .prefill, .ext = true },
        .{ .name = "gdn_qkv_prefill", .n = 10240, .k = 5120, .sk = 1, .rows = 512, .phase = .prefill, .ext = true },
        .{ .name = "gdn_out_decode", .n = 5120, .k = 6144, .sk = 4, .rows = 1, .phase = .decode, .ext = false },
        .{ .name = "gdn_zba_decode", .n = 6240, .k = 5120, .sk = 4, .rows = 1, .phase = .decode, .ext = true },
        .{ .name = "attn_kv_decode", .n = 2048, .k = 5120, .sk = 8, .rows = 1, .phase = .decode, .ext = true },
        .{ .name = "gdn_qkv_decode", .n = 10240, .k = 5120, .sk = 2, .rows = 1, .phase = .decode, .ext = true },
        .{ .name = "down_decode", .n = 5120, .k = 17408, .sk = 4, .rows = 1, .phase = .decode, .ext = true },
        .{ .name = "gate_up_decode", .n = 34816, .k = 5120, .sk = 2, .rows = 1, .phase = .decode, .ext = true },
    };
    for (shapes) |sh| {
        const key = myelin.ShapeKey{ .n = sh.n, .k = sh.k, .bits = 4, .group = 64, .sk = sh.sk, .phase = sh.phase, .external_sums = sh.ext };
        const base_g = myelin.Genome.baseline(false);
        var ranges: [2][2]usize = undefined;
        const base_l = myelin.bench.layoutFor(key, base_g, &ranges);
        const wbytes = key.weightBytes();
        const rot: usize = @intCast(std.math.clamp((64 * 1024 * 1024 + wbytes - 1) / wbytes, 2, 6));
        const wts = try a.alloc(myelin.bench.WeightSet, rot);
        defer {
            for (wts) |w| {
                w.w.buf.deinit();
                w.sb.buf.deinit();
            }
            a.free(wts);
        }
        for (wts) |*w| w.* = try fillWeights(a, device, order, base_l, rng);
        const stride = ((sh.rows + 15) / 16) * 16;
        const x = try device.buffer(@as(usize, stride) * sh.k * 2, opts);
        defer x.deinit();
        const xs_raw = x.slice(u16, @as(usize, sh.rows) * sh.k);
        for (xs_raw) |*v| v.* = bf16((rng.float(f32) - 0.5) * 2.0);
        const given = try device.buffer((sh.k / 64) * @as(usize, stride) * 4, opts);
        defer given.deinit();
        const g_sl = given.slice(f32, (sh.k / 64) * @as(usize, stride));
        @memset(g_sl, 0);
        for (0..sh.rows) |m| for (0..sh.k / 64) |grp| {
            var acc: f32 = 0;
            for (0..64) |i| acc += @as(f32, @bitCast(@as(u32, xs_raw[m * sh.k + grp * 64 + i]) << 16));
            g_sl[grp * stride + m] = acc;
        };
        const y_ref = try device.buffer(@as(usize, sh.rows) * sh.n * 2, opts);
        defer y_ref.deinit();
        const y_cand = try device.buffer(@as(usize, sh.rows) * sh.n * 2, opts);
        defer y_cand.deinit();
        const base_p = try lane.Projection.init(a, device, base_l);
        defer base_p.deinit();
        const sums: ?lane.Sums = if (sh.ext) .{ .ref = .{ .buf = given }, .stride = stride } else null;
        var cands: [32]myelin.Genome = undefined;
        const nc = myelin.Genome.stage1Candidates(key, base_g, sh.rows, allow_sk, &cands);
        var best_g = base_g;
        var best_gain: f64 = 0;
        var best_base_us: f64 = 0;
        var best_us: f64 = 0;
        var best_exact = true;
        for (cands[0..nc]) |cand| {
            const out = try myelin.bench.evaluate(a, io, device, queue, key, base_p, cand, wts, x, sums, y_ref, y_cand, @min(sh.rows, 144), sh.rows, null);
            defer if (out.projection) |p| p.deinit();
            if (verbose) {
                var cb: [96]u8 = undefined;
                std.debug.print("   cand {s:<28} ok={} exact={} base={d:>7.1}us cand={d:>7.1}us gain={d:>6.2}%\n", .{ cand.formatDna(&cb), out.passed_exact, out.bit_exact, out.baseline_us, out.candidate_us, out.gain_pct });
            }
            if (!out.passed_exact) continue;
            if (out.gain_pct > best_gain) {
                best_gain = out.gain_pct;
                best_g = cand;
                best_base_us = out.baseline_us;
                best_us = out.candidate_us;
                best_exact = out.bit_exact;
            }
        }
        var dbuf: [96]u8 = undefined;
        std.debug.print("MYELIN {s:<16} rows={d:<4} base={d:>8.1}us -> best={d:>8.1}us gain={d:>6.1}% exact={} dna={s}\n", .{ sh.name, sh.rows, best_base_us, best_us, best_gain, best_exact, best_g.formatDna(&dbuf) });
    }
}

/// 8-bit g64 at the 27B's shapes and K splits: wide-slot schedules against the served kernel at each dispatch width.
fn benchWideQ8(a: std.mem.Allocator, io: std.Io, device: mtl.Device, queue: mtl.Queue, order: lane.RegOrder, rng: std.Random) !void {
    const shapes = [_]struct { name: []const u8, n: u32, k: u32, sk: u8 }{
        .{ .name = "gate_up", .n = 34816, .k = 5120, .sk = 2 },
        .{ .name = "down", .n = 5120, .k = 17408, .sk = 8 },
        .{ .name = "gdn_qkv", .n = 10240, .k = 5120, .sk = 4 },
        .{ .name = "attn_q", .n = 12288, .k = 5120, .sk = 4 },
    };
    const genomes = [_]myelin.Genome{ .{ .pf = 0 }, .{ .rm = 2, .pf = 0 }, .{ .rm = 4, .pf = 0 }, .{ .rm = 2, .pf = 0, .swizzle = 4 }, .{ .sg_m = 2, .pf = 0 } };
    const widths = [_]u32{ 16, 32, 48, 64, 96, 128 };
    const rows = myelin.exact.wide_rows;
    for (shapes) |sh| {
        const key = myelin.ShapeKey{ .n = sh.n, .k = sh.k, .bits = 8, .group = 64, .sk = sh.sk, .phase = .prefill, .external_sums = true };
        var ranges: [2][2]usize = undefined;
        const base_l = myelin.bench.layoutFor(key, myelin.Genome.baseline(false), &ranges);
        const wbytes = key.weightBytes();
        const wts = try a.alloc(myelin.bench.WeightSet, @intCast(std.math.clamp((64 * 1024 * 1024 + wbytes - 1) / wbytes, 2, 6)));
        defer {
            for (wts) |w| {
                w.w.buf.deinit();
                w.sb.buf.deinit();
            }
            a.free(wts);
        }
        for (wts) |*w| w.* = try fillWeights(a, device, order, base_l, rng);
        const x = try device.buffer(@as(usize, rows) * sh.k * 2, opts);
        defer x.deinit();
        const xs_raw = x.slice(u16, @as(usize, rows) * sh.k);
        for (xs_raw) |*v| v.* = bf16((rng.float(f32) - 0.5) * 2.0);
        const given = try device.buffer((sh.k / 64) * @as(usize, rows) * 4, opts);
        defer given.deinit();
        const g_sl = given.slice(f32, (sh.k / 64) * @as(usize, rows));
        for (0..rows) |m| for (0..sh.k / 64) |grp| {
            var acc: f32 = 0;
            for (0..64) |i| acc += @as(f32, @bitCast(@as(u32, xs_raw[m * sh.k + grp * 64 + i]) << 16));
            g_sl[grp * rows + m] = acc;
        };
        const y_ref = try device.buffer(@as(usize, rows) * sh.n * 2, opts);
        defer y_ref.deinit();
        const y_cand = try device.buffer(@as(usize, rows) * sh.n * 2, opts);
        defer y_cand.deinit();
        const base_p = try lane.Projection.init(a, device, base_l);
        defer base_p.deinit();
        const sums: lane.Sums = .{ .ref = .{ .buf = given }, .stride = rows };
        for (genomes) |g| {
            if (!g.isValid(key, false)) continue;
            var dbuf: [96]u8 = undefined;
            var c = myelin.bench.compileCandidate(a, io, device, key, g) catch |e| {
                std.debug.print("Q8WIDE {s:<8} sk{d} {s:<18} does not compile: {s}\n", .{ sh.name, sh.sk, g.formatDna(&dbuf), @errorName(e) });
                continue;
            };
            defer c.deinit(a);
            const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
            const found = try myelin.bench.checkRows(queue, key, base_p, c.projection, wts[0], x, sums, y_ref, y_cand, 1, rows, null);
            const check_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).toNanoseconds() - t0)) / 1e6;
            std.debug.print("Q8WIDE {s:<8} sk{d} {s:<18} rows 1..{d} {s} in {d:.0} ms |", .{ sh.name, sh.sk, g.formatDna(&dbuf), rows, @tagName(found), check_ms });
            if (found != .equal) return error.MyelinBitMismatch;
            for (widths) |r| {
                const tm = try myelin.bench.timePair(queue, base_p, c.projection, wts, x, sums, y_ref, y_cand, r, 3, null);
                std.debug.print(" r{d}: {d:.0}->{d:.0}us {d:.1}%", .{ r, tm.base_us, tm.cand_us, if (tm.base_us > 0) (tm.base_us - tm.cand_us) / tm.base_us * 100.0 else 0 });
            }
            std.debug.print("\n", .{});
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    var allow_sk = false;
    var verbose = false;
    var q8 = false;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--sk")) allow_sk = true;
        if (std.mem.eql(u8, arg, "--verbose")) verbose = true;
        if (std.mem.eql(u8, arg, "--q8")) q8 = true;
    }
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const order = try lane.RegOrder.init(device);
    defer order.deinit();
    var prng = std.Random.DefaultPrng.init(0x5eed_f09e);
    const rng = prng.random();
    const n = try verifyCorrectness(a, init.io, device, queue, order, rng);
    std.debug.print("MYELIN BIT-EXACT CHECK PASS: {d} GPU cases 100% byte-identical to baseline tf_lane_reg\n", .{n});
    if (q8) return benchWideQ8(a, init.io, device, queue, order, rng);
    try benchQwenShapes(a, init.io, device, queue, order, rng, allow_sk, verbose);
}
