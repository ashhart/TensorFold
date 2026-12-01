//! Kolibri 1.1 past 16,384 keys and the prefill exit on the checkpoint, against float64 and against full prefill.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const lt = @import("kolibri_layer_tests.zig");

const fwd = kolibri1.forward;
const Gpu = check.Gpu;
const fp4 = core.nvfp4_round;
const D = 128;
const B = 16;

fn bf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn download(gpu: Gpu, comptime T: type, src: u64, n: usize) ![]T {
    const out = try gpu.gpa.alloc(T, n);
    errdefer gpu.gpa.free(out);
    try cuda.memory.download(gpu.d, src, std.mem.sliceAsBytes(out));
    return out;
}

/// `ids` into `slot` in the given chunk ends, each chunk's late layers from `late` (0: every row).
fn chunks(rig: *lt.Rig, slot: usize, ids: []const u32, ends: []const usize, late: usize) ![]f32 {
    var at: usize = 0;
    for (ends) |e| {
        try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = at, .tokens = ids[at..e], .late = late }}, true, null, rig.logits.ptr);
        at = e;
    }
    return rig.read(1);
}

/// One of the engine's taps as `dir/name` (tools/kolibri11_oracle.py pool reads them).
fn tap(gpu: Gpu, dir: []const u8, name: []const u8, data: []const u8) !void {
    const path = try std.fmt.allocPrint(gpu.gpa, "{s}/{s}", .{ dir, name });
    defer gpu.gpa.free(path);
    try std.Io.Dir.cwd().writeFile(gpu.io, .{ .sub_path = path, .data = data });
}

const Scored = struct { i: u32, s: f64 };

fn before(_: void, a: Scored, b: Scored) bool {
    return a.s > b.s or (a.s == b.s and a.i < b.i);
}

/// The k best of `xs` (higher score, then lower index), ascending by index.
fn best(a: std.mem.Allocator, xs: []Scored, k: usize) ![]u32 {
    std.mem.sort(Scored, xs, {}, before);
    const out = try a.alloc(u32, @min(k, xs.len));
    for (out, xs[0..out.len]) |*o, x| o.* = x.i;
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return out;
}

/// Mean over the heads of ReLU(q_h . key) in float64.
fn score(q: []const f32, heads: usize, key: []const f32) f64 {
    var acc: f64 = 0;
    for (0..heads) |h| {
        var dot: f64 = 0;
        for (q[h * D ..][0..D], key) |a, b| dot += @as(f64, a) * b;
        acc += @max(dot, 0);
    }
    return acc / @as(f64, @floatFromInt(heads));
}

/// Entries of a (ascending) and b (ascending) the other lacks; each pair's scores must tie within 1e-5 relative.
fn compare(a: []const u32, b: []const u32, sa: anytype, ctx: anytype) struct { swaps: usize, bad: bool } {
    var only_a: [4096]u32 = undefined;
    var only_b: [4096]u32 = undefined;
    var na: usize = 0;
    var nb: usize = 0;
    var i: usize = 0;
    var j: usize = 0;
    while (i < a.len or j < b.len) {
        if (j >= b.len or (i < a.len and a[i] < b[j])) {
            if (na < only_a.len) only_a[na] = a[i];
            na += 1;
            i += 1;
        } else if (i >= a.len or b[j] < a[i]) {
            if (nb < only_b.len) only_b[nb] = b[j];
            nb += 1;
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    if (na != nb or na > only_a.len) return .{ .swaps = na, .bad = true };
    var worst: f64 = 0;
    for (only_a[0..na], only_b[0..nb]) |x, y| {
        const sx = sa(ctx, x);
        const sy = sa(ctx, y);
        worst = @max(worst, @abs(sx - sy) / (@abs(sx) + @abs(sy) + 1e-30));
    }
    return .{ .swaps = na, .bad = worst > 1e-5 };
}

const Ctx = struct { q: []const f32, heads: usize, keys: []const f32 };

fn keyScore(c: Ctx, i: u32) f64 {
    return score(c.q, c.heads, c.keys[@as(usize, i) * D ..][0..D]);
}

/// Positions a rig holds for `n`: 32,768 as the gates at 16,384 had, else n in whole 1,024s (262,144 at the top).
fn fit(n: usize) usize {
    return @max(32768, (n + 1023) / 1024 * 1024);
}

/// Gate a: indexer 4's summaries == fp32 emulation (T2 L134-137); blocks and lists == float64 (fp32 ties only).
pub fn pool(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 3) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const n = try std.fmt.parseInt(usize, rest[2], 10);
    const first = @max(16000, n -| 4096); // the last chunk's rows are checked (to 20,000: 16,000 as before)
    if (n <= first or n > first + fwd.prompt_rows or n > ids.len) return error.BadLength;
    const context = fit(n);
    kolibri1.pool.ring_rows_override = context; // every key as written stays readable for the reference
    defer kolibri1.pool.ring_rows_override = null;
    kolibri1.indexed.keep_picks = true; // every row's picks read back below
    defer kolibri1.indexed.keep_picks = false;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], 5, context, 1, fwd.prompt_rows);
    defer rig.deinit();
    const a = gpu.gpa;
    const c = rig.m.c;
    const ix = rig.m.ix orelse return error.NoSelection;
    const p = ix.pool orelse return error.NoPool;
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(a);
    var end: usize = fwd.prompt_rows;
    while (end < first) : (end += fwd.prompt_rows) try ends.append(a, end);
    try ends.appendSlice(a, &.{ first, n });
    a.free(try chunks(&rig, 0, ids[0..n], ends.items, 0));
    const raw = try download(gpu, u16, p.ring[4], n * D); // keys as written (R = context)
    defer a.free(raw);
    const nb_all = n / B;
    const sums = try download(gpu, u16, p.sums[4], nb_all * D);
    defer a.free(sums);
    // (1) summaries bit-equal to fp32; float64 flips counted; planted: mean of the ROUNDED keys must differ.
    const kc = try download(gpu, u16, rig.m.k[4], n * c.kv_heads * D);
    defer a.free(kc);
    var exact_bad: usize = 0;
    var f64_flips: usize = 0;
    var rounded_differ: usize = 0;
    const summ = try a.alloc(f32, nb_all * D); // the exact summaries the host scores
    defer a.free(summ);
    for (0..nb_all) |b| {
        var e32: [D]f32 = undefined;
        var e64: [D]f32 = undefined;
        var r32: [D]f32 = undefined;
        for (0..D) |d| {
            var acc: f32 = 0;
            var acc64: f64 = 0;
            var accr: f32 = 0;
            for (0..B) |j| {
                const x = bf(raw[(b * B + j) * D + d]);
                acc = if (j == 0) x else acc + x;
                acc64 += x;
                const y = bf(kc[(b * B + j) * c.kv_heads * D + d]);
                accr = if (j == 0) y else accr + y;
            }
            e32[d] = acc / B;
            e64[d] = @floatCast(acc64 / B);
            r32[d] = accr / B;
        }
        fp4.roundRow(&e32);
        fp4.roundRow(&e64);
        fp4.roundRow(&r32);
        for (0..D) |d| {
            const dev = bf(sums[b * D + d]);
            exact_bad += @intFromBool(@as(u32, @bitCast(dev)) != @as(u32, @bitCast(e32[d])));
            f64_flips += @intFromBool(e64[d] != e32[d]);
            rounded_differ += @intFromBool(r32[d] != e32[d]);
            summ[b * D + d] = dev;
        }
    }
    std.debug.print("RESULT kolibri11-long pool summaries: {d} blocks, {d} values differ from the fp32 emulation, {d} from float64 means (NVFP4 edges), planted mean of rounded keys differs in {d}\n", .{ nb_all, exact_bad, f64_flips, rounded_differ });
    // (2) blocks and (3) lists at rows of the last chunk
    const rows = n - first;
    const h = c.heads;
    const heads = try kolibri1.sparse.indexHeads(c);
    const qd = try download(gpu, u16, rig.m.s.q, rows * h * D);
    defer a.free(qd);
    const picks = try download(gpu, i32, p.picks[4], rows * p.kb);
    defer a.free(picks);
    const pc = try download(gpu, i32, p.counts[4], rows);
    defer a.free(pc);
    const k = ix.p.topk;
    const top = try download(gpu, i32, ix.top[4], rows * k);
    defer a.free(top);
    const picked = try download(gpu, i32, ix.picked[4], rows);
    defer a.free(picked);
    if (rest.len > 3) { // indexer 4's inputs as written and its blocks and lists, for the Transformers reference
        for ([_][]const u8{ "keys.bin", "q.bin", "sums.bin", "blocks.bin", "counts.bin", "top.bin", "picked.bin" }, [_][]const u8{
            std.mem.sliceAsBytes(raw), std.mem.sliceAsBytes(qd),  std.mem.sliceAsBytes(sums),   std.mem.sliceAsBytes(picks),
            std.mem.sliceAsBytes(pc),  std.mem.sliceAsBytes(top), std.mem.sliceAsBytes(picked),
        }) |name, data| try tap(gpu, rest[3], name, data);
        const meta = try std.fmt.allocPrint(a, "{{\"layer\": 4, \"n\": {d}, \"first\": {d}, \"heads\": {d}, \"kb\": {d}, \"topk\": {d}}}\n", .{ n, first, h, p.kb, k });
        defer a.free(meta);
        try tap(gpu, rest[3], "meta.json", meta);
    }
    const keys = try a.alloc(f32, n * D); // key head 0 as cached (NVFP4 values)
    defer a.free(keys);
    for (0..n) |i| for (0..D) |d| {
        keys[i * D + d] = bf(kc[i * c.kv_heads * D + d]);
    };
    var bad: usize = 0;
    var swaps: usize = 0;
    var want: std.ArrayList(usize) = .empty;
    defer want.deinit(a);
    try want.appendSlice(a, &.{ 16383, 16384, 16398, 16399, 16400, 16415, 16416, 16417, 18000, n - 2, n - 1 });
    var at: usize = 16448;
    while (at < n) : (at += 64) try want.append(a, at);
    var flat_differs: usize = 0; // rows whose one-stage list (every key) is not the two-stage one
    var past: usize = 0;
    for (want.items) |t| {
        if (t < first or t >= n) continue;
        const r = t - first;
        var q: [12 * D]f32 = undefined;
        for (q[0 .. heads * D], 0..) |*v, e| v.* = bf(qd[r * h * D + e]);
        fp4.roundRow(q[0 .. heads * D]);
        const nb = (t + 1) / B;
        const bs = try a.alloc(Scored, nb);
        defer a.free(bs);
        for (bs, 0..) |*x, b| x.* = .{ .i = @intCast(b), .s = score(&q, heads, summ[b * D ..][0..D]) };
        const host_blocks = try best(a, bs, p.kb);
        defer a.free(host_blocks);
        const dev_blocks = try a.alloc(u32, @intCast(pc[r]));
        defer a.free(dev_blocks);
        for (dev_blocks, picks[r * p.kb ..][0..dev_blocks.len]) |*o, v| o.* = @intCast(v);
        const cb = compare(dev_blocks, host_blocks, keyScore, Ctx{ .q = &q, .heads = heads, .keys = summ });
        // the fine stage over the device's pool: tokens past the sinks and before the local keys
        var cands: std.ArrayList(Scored) = .empty;
        defer cands.deinit(a);
        for (dev_blocks) |b| for (b * B..b * B + B) |i| if (i >= ix.p.sink and i + ix.p.local < t + 1) {
            try cands.append(a, .{ .i = @intCast(i), .s = score(&q, heads, keys[i * D ..][0..D]) });
        };
        const host_list = try best(a, cands.items, k);
        defer a.free(host_list);
        const dev_list = try a.alloc(u32, @intCast(picked[r]));
        defer a.free(dev_list);
        for (dev_list, top[r * k ..][0..dev_list.len]) |*o, v| o.* = @intCast(@as(usize, @intCast(v)) + ix.p.sink);
        std.mem.sort(u32, dev_list, {}, std.sort.asc(u32));
        const cl = compare(dev_list, host_list, keyScore, Ctx{ .q = &q, .heads = heads, .keys = keys });
        if (nb > p.kb) { // planted: the one-stage answer over every key must lose to the two-stage reference somewhere
            past += 1;
            var every: std.ArrayList(Scored) = .empty;
            defer every.deinit(a);
            for (ix.p.sink..t + 1 - ix.p.local) |i| try every.append(a, .{ .i = @intCast(i), .s = score(&q, heads, keys[i * D ..][0..D]) });
            const flat = try best(a, every.items, k);
            defer a.free(flat);
            flat_differs += @intFromBool(!std.mem.eql(u32, flat, host_list));
        }
        const all = nb <= p.kb; // up to 16,399 keys every complete block is the pool
        const full = !all or dev_blocks.len == nb;
        std.debug.print("RESULT kolibri11-long pool row {d}: {d} blocks ({d} kept, {d} swapped{s}), {d} picks ({d} swapped{s}){s}\n", .{ t, nb, dev_blocks.len, cb.swaps, if (cb.bad) " NOT A TIE" else "", dev_list.len, cl.swaps, if (cl.bad) " NOT A TIE" else "", if (full) "" else " NOT EVERY BLOCK" });
        swaps += cb.swaps + cl.swaps;
        bad += @intFromBool(cb.bad or cl.bad or !full or dev_list.len != host_list.len);
    }
    std.debug.print("RESULT kolibri11-long pool: planted one-stage lists differ from the two-stage reference at {d} of {d} rows past 1,024 blocks\n", .{ flat_differs, past });
    try check.expect(exact_bad == 0 and rounded_differ > 0 and bad == 0 and flat_differs > 0, "kolibri11-long pool: summaries off {d} (planted differs {d}), rows off {d}, one stage differs at {d}", .{ exact_bad, rounded_differ, bad, flat_differs });
    check.pass("kolibri11-long pool: summaries exact, blocks and lists equal the float64 reference ({d} swaps at fp32 ties)", .{swaps});
}

/// Gate b to 16,384 keys: pool (32,768) == one stage (16,384): picks, logits, fresh and used slots; chunked == serial.
pub fn paths(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 4) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const n = try std.fmt.parseInt(usize, rest[2], 10);
    const long = try std.fmt.parseInt(usize, rest[3], 10);
    const other = ids[5000..][0..16384]; // the prompt a slot held before (16,384 rows fit both models)
    if (n > 16384 or long + 48 > ids.len or ids.len < 5000 + 16384) return error.BadLength;
    const a = gpu.gpa;
    const last = n - (n - 1) / fwd.prompt_rows * fwd.prompt_rows; // rows of the last chunk
    var tops: [kolibri1.config.max_layers]?[]i32 = @splat(null);
    defer for (tops) |t| if (t) |x| a.free(x);
    var logits: [2][2][]f32 = undefined; // [16,384 model, 32,768 model][fresh slot, after another prompt]
    var lists_off: usize = 0;
    var scored: usize = 0;
    var diff: ?usize = null;
    kolibri1.indexed.keep_picks = true; // the last chunk's picks read back below
    defer kolibri1.indexed.keep_picks = false;
    for ([_]usize{ 16384, 32768 }, 0..) |context, mi| {
        var rig: lt.Rig = undefined;
        try rig.init(gpu, rest[0], null, context, 2, fwd.prompt_rows);
        defer rig.deinit();
        try check.expect((rig.m.ix.?.pool != null) == (mi == 1), "kolibri11-long paths: a pool past 16,384 only", .{});
        const k = rig.m.ix.?.p.topk;
        logits[mi][0] = try rig.prompt(0, ids[0..n]);
        const picked = try download(gpu, i32, rig.m.ix.?.picked[4], last); // 2,048 picks: a stage ran
        defer a.free(picked);
        try check.expect(picked[last - 1] == k, "kolibri11-long paths: context {d}: the last row picked {d}", .{ context, picked[last - 1] });
        for (rig.m.ix.?.roles, 0..) |e, i| if (kolibri1.indexed.scores(e, i)) {
            const t = try download(gpu, i32, rig.m.ix.?.top[i], last * k);
            if (mi == 0) {
                tops[i] = t;
                scored += 1;
                continue;
            }
            defer a.free(t);
            if (std.mem.indexOfDiff(i32, tops[i].?, t)) |at| {
                lists_off += 1;
                std.debug.print("RESULT kolibri11-long paths: layer {d}: row {d} pick {d}: {d} one stage, {d} pool\n", .{ i, at / k, at % k, tops[i].?[at], t[at] });
            }
        };
        a.free(try rig.prompt(1, other));
        logits[mi][1] = try rig.prompt(1, ids[0..n]);
        if (mi == 1) { // chunked vs one row at a time past 16,400 keys, then 48 greedy decode rows
            var c1: [48]u32 = undefined;
            var c2: [48]u32 = undefined;
            try greedy(&rig, 0, ids[0..long], null, &c1);
            try greedy(&rig, 1, ids[0..long], 1, &c2);
            diff = std.mem.indexOfDiff(u32, &c1, &c2);
        }
    }
    defer for (logits) |l| for (l) |x| a.free(x);
    const eq = struct {
        fn f(x: []const f32, y: []const f32) bool {
            return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
        }
    }.f;
    const word = struct {
        fn f(b: bool) []const u8 {
            return if (b) "bit-equal" else "DIFFER";
        }
    }.f;
    const same = eq(logits[0][0], logits[1][0]);
    const pool_again = eq(logits[1][0], logits[1][1]);
    const one_again = eq(logits[0][0], logits[0][1]);
    std.debug.print("RESULT kolibri11-long paths: prompt {d}, fresh slots: {d} of {d} scoring layers' picks differ, logits {s}\n", .{ n, lists_off, scored, word(same) });
    std.debug.print("RESULT kolibri11-long paths: after another 16,384-row prompt in the slot: pool logits {s}; one stage {s}\n", .{ word(pool_again), word(one_again) });
    std.debug.print("RESULT kolibri11-long paths: prompt {d} chunked vs one row at a time, 48 greedy tokens: {s}\n", .{ long, if (diff) |_| "DIFFER" else "equal" });
    try check.expect(lists_off == 0 and same and pool_again and diff == null, "kolibri11-long paths: picks {d}, logits {}, pool again {}, serial {?d}", .{ lists_off, same, pool_again, diff });
    check.pass("kolibri11-long paths: pool == one stage at {d} keys, also in a used slot; chunked == serial at {d}", .{ n, long });
}

/// The prompt in chunks (`serial_from` set: chunks to there, then one row at a time), then greedy decode rows.
fn greedy(rig: *lt.Rig, slot: usize, prompt: []const u32, serial_from: ?usize, out: []u32) !void {
    var last: []f32 = undefined;
    if (serial_from) |from| {
        last = try rig.prompt(slot, prompt[0..from]);
        for (from..prompt.len) |p| {
            rig.gpu.gpa.free(last);
            try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = p, .tokens = prompt[p .. p + 1] }}, true, null, rig.logits.ptr);
            last = try rig.read(1);
        }
    } else last = try rig.prompt(slot, prompt);
    var p = prompt.len;
    for (out) |*o| {
        o.* = @intCast(std.mem.indexOfMax(f32, last));
        rig.gpu.gpa.free(last);
        last = try rig.decode(slot, p, o.*);
        p += 1;
    }
    rig.gpu.gpa.free(last);
}

/// Gate e: late layers from n - 8,193 == full prefill (logits, late rings, 16 decode rows); n - 8,192 differs.
pub fn exit(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 4) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const n = try std.fmt.parseInt(usize, rest[2], 10);
    const context = try std.fmt.parseInt(usize, rest[3], 10);
    if (n + 16 > ids.len or n + 16 > context) return error.BadLength;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], null, context, 3, fwd.prompt_rows);
    defer rig.deinit();
    const a = gpu.gpa;
    const c = rig.m.c;
    const span = kolibri1.exit.rows(c);
    try check.expect(span == 8193 and n > span, "kolibri11-long exit: 8,193 rows ({d}), prompt {d}", .{ span, n });
    var ends: std.ArrayList(usize) = .empty;
    defer ends.deinit(a);
    var e: usize = 0;
    while (e < n) {
        e = @min(n, e + fwd.prompt_rows);
        try ends.append(a, e);
    }
    var logits: [3][]f32 = undefined;
    for ([_]usize{ 0, n - span, n - span + 1 }, 0..) |late, slot| logits[slot] = try chunks(&rig, slot, ids[0..n], ends.items, late);
    defer for (logits) |l| a.free(l);
    const eq = std.mem.eql(u8, std.mem.sliceAsBytes(logits[0]), std.mem.sliceAsBytes(logits[1]));
    const planted = !std.mem.eql(u8, std.mem.sliceAsBytes(logits[0]), std.mem.sliceAsBytes(logits[2]));
    // the late sliding layers' last window - 1 rows of K and V, slots 0 and 1
    var rings_off: usize = 0;
    var rings: usize = 0;
    const rb = c.kv_heads * c.head_dim;
    for (kolibri1.exit.layer(c)..c.layers) |i| if (!c.full[i]) for ([_]u64{ rig.m.k[i], rig.m.v[i] }) |base| {
        const all = try download(gpu, u16, base, 2 * rig.m.ring * rb);
        defer a.free(all);
        for (n - (c.window - 1)..n) |pos| {
            const row = pos % rig.m.ring;
            rings_off += @intFromBool(!std.mem.eql(u16, all[row * rb ..][0..rb], all[(rig.m.ring + row) * rb ..][0..rb]));
        }
        rings += 1;
    };
    // 16 decode rows from slots 0 and 1, each step's logits bit for bit
    var decode_off: usize = 0;
    var tok: u32 = @intCast(std.mem.indexOfMax(f32, logits[0]));
    for (0..16) |j| {
        const x = try rig.decode(0, n + j, tok);
        defer a.free(x);
        const y = try rig.decode(1, n + j, tok);
        defer a.free(y);
        decode_off += @intFromBool(!std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y)));
        tok = @intCast(std.mem.indexOfMax(f32, x));
    }
    std.debug.print("RESULT kolibri11-long exit: prompt {d}, late from {d}: logits {s}, {d} of {d} late ring rows differ, {d} of 16 decode rows differ; planted from {d}: {s}\n", .{ n, n - span, if (eq) "bit-equal" else "DIFFER", rings_off, rings * (c.window - 1), decode_off, n - span + 1, if (planted) "differs (red)" else "EQUAL (control failed)" });
    try check.expect(eq and rings_off == 0 and decode_off == 0 and planted, "kolibri11-long exit: logits {}, rings {d}, decode {d}, planted red {}", .{ eq, rings_off, decode_off, planted });
    check.pass("kolibri11-long exit: the last {d} rows past layer {d} == full prefill bit for bit; 8,192 differs", .{ span, kolibri1.exit.layer(c) });
}

/// Kept at 16,384 + {0, 1, 5, 15}, restored into a fresh slot, run to n: equal to slot 0; a zeroed ring differs.
pub fn resumed(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 3) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const n = try std.fmt.parseInt(usize, rest[2], 10);
    if (n < 16600 or n > 24000 or n > ids.len) return error.BadLength;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], null, 32768, 3, fwd.prompt_rows);
    defer rig.deinit();
    const a = gpu.gpa;
    const p = rig.m.ix.?.pool orelse return error.NoPool;
    const per = p.blocks_a_slot * D;
    var bad: usize = 0;
    for ([_]usize{ 16384, 16385, 16389, 16399 }) |mark| {
        a.free(try chunks(&rig, 0, ids[0..mark], &.{ 8192, 16000, mark }, 0)); // chunks of at most 8,192 rows
        const kept = try kolibri1.snap.save(a, &rig.m, rig.s, 0, @intCast(mark), 0, &.{});
        defer kolibri1.snap.drop(a, rig.s, kept);
        try rig.m.forward(rig.ops(), &.{.{ .slot = 0, .p0 = mark, .tokens = ids[mark..n] }}, true, null, rig.logits.ptr);
        const want = try rig.read(1);
        defer a.free(want);
        var same: [2]bool = undefined;
        var sums_same: [2]bool = undefined;
        for ([_]usize{ 1, 2 }, 0..) |slot, arm| { // slot 2: the planted arm, its ring zeroed after the restore
            try kolibri1.snap.restore(&rig.m, rig.s, slot, kept);
            if (arm == 1) for (p.owned, 0..) |own, o| if (own) {
                const b: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = p.ring[o] + slot * p.ring_rows * D * 2, .len = p.ring_rows * D * 2 };
                try b.fill8(0, rig.s.handle);
            };
            try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = mark, .tokens = ids[mark..n] }}, true, null, rig.logits.ptr);
            const got = try rig.read(1);
            defer a.free(got);
            same[arm] = std.mem.eql(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
            sums_same[arm] = true;
            for (p.owned, 0..) |own, o| if (own) {
                const all = try download(gpu, u16, p.sums[o], 3 * per);
                defer a.free(all);
                const closed = n / B * D;
                sums_same[arm] = sums_same[arm] and std.mem.eql(u16, all[0..closed], all[slot * per ..][0..closed]);
            };
        }
        const planted_red = !(same[1] and sums_same[1]) and (mark % B == 0 or !sums_same[1]);
        std.debug.print("RESULT kolibri11-long resume at {d} (mod 16 = {d}): logits {s}, summaries {s}; planted zero ring: summaries {s}, logits {s}\n", .{ mark, mark % B, if (same[0]) "bit-equal" else "DIFFER", if (sums_same[0]) "bit-equal" else "DIFFER", if (sums_same[1]) "equal" else "differ", if (same[1]) "equal" else "differ" });
        bad += @intFromBool(!same[0] or !sums_same[0] or (mark % B != 0 and !planted_red));
    }
    try check.expect(bad == 0, "kolibri11-long resume: {d} marks off", .{bad});
    check.pass("kolibri11-long resume: kept states at four marks resume bit for bit; a zeroed ring differs mid-block", .{});
}

/// Gate b past the pool: a prompt to n in chunks == the same prompt one row at a time from `from` on, 32 greedy rows.
pub fn serial(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 4) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const n = try std.fmt.parseInt(usize, rest[2], 10);
    const from = try std.fmt.parseInt(usize, rest[3], 10);
    if (from <= 16400 or from >= n or n > ids.len) return error.BadLength;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, rest[0], null, fit(n + 32), 2, fwd.prompt_rows);
    defer rig.deinit();
    var c1: [32]u32 = undefined;
    var c2: [32]u32 = undefined;
    try greedy(&rig, 0, ids[0..n], null, &c1);
    try greedy(&rig, 1, ids[0..n], from, &c2);
    const diff = std.mem.indexOfDiff(u32, &c1, &c2);
    std.debug.print("RESULT kolibri11-long serial: prompt {d} in chunks vs one row at a time from {d}, 32 greedy tokens: {s}\n", .{ n, from, if (diff) |_| "DIFFER" else "equal" });
    try check.expect(diff == null, "kolibri11-long serial: token {?d} differs", .{diff});
    check.pass("kolibri11-long serial: chunked == one row at a time from {d} to {d}, 32 greedy tokens", .{ from, n });
}

/// Rejected rows: 16 rows from 16,389 (one kept, 15 wrong), then the right ones == never sent; a 16-row ring is red.
pub fn rejected(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 2) return error.MissingArguments;
    const ids = try lt.readIds(gpu, rest[1]);
    defer gpu.gpa.free(ids);
    const at = 16389;
    const n = 16420;
    if (ids.len < n) return error.BadLength;
    const a = gpu.gpa;
    const wrong = try a.dupe(u32, ids[0 .. at + 16]);
    defer a.free(wrong);
    for (wrong[at + 1 ..], 200..) |*w, j| w.* = ids[j]; // the 15 rejected rows' tokens
    var same: [2][2]bool = undefined; // [ring as built, planted 16 rows][logits, summaries]
    for ([_]?usize{ null, 16 }, 0..) |ring, arm| {
        kolibri1.pool.ring_rows_override = ring;
        defer kolibri1.pool.ring_rows_override = null;
        var rig: lt.Rig = undefined;
        try rig.init(gpu, rest[0], null, 32768, 2, fwd.prompt_rows);
        defer rig.deinit();
        const p = rig.m.ix.?.pool orelse return error.NoPool;
        a.free(try chunks(&rig, 0, ids[0 .. at + 1], &.{ 8192, 16384, at, at + 1 }, 0)); // slot 0: never sent
        a.free(try chunks(&rig, 1, wrong, &.{ 8192, 16384, at, at + 16 }, 0)); // slot 1: 16 rows, row 16,389 kept
        var logits: [2][]f32 = undefined;
        for (0..2) |slot| {
            try rig.m.forward(rig.ops(), &.{.{ .slot = slot, .p0 = at + 1, .tokens = ids[at + 1 .. n] }}, true, null, rig.logits.ptr);
            logits[slot] = try rig.read(1);
        }
        defer for (logits) |l| a.free(l);
        same[arm][0] = std.mem.eql(u8, std.mem.sliceAsBytes(logits[0]), std.mem.sliceAsBytes(logits[1]));
        same[arm][1] = true;
        const per = p.blocks_a_slot * D;
        for (p.owned, 0..) |own, o| if (own) {
            const all = try download(gpu, u16, p.sums[o], 2 * per);
            defer a.free(all);
            same[arm][1] = same[arm][1] and std.mem.eql(u16, all[0 .. n / B * D], all[per..][0 .. n / B * D]);
        };
        std.debug.print("RESULT kolibri11-long rejected, ring {s}: logits {s}, summaries {s}\n", .{ if (ring == null) "as built" else "16 (planted)", if (same[arm][0]) "bit-equal" else "DIFFER", if (same[arm][1]) "bit-equal" else "DIFFER" });
    }
    try check.expect(same[0][0] and same[0][1] and !same[1][1], "kolibri11-long rejected: as built {any}, planted {any}", .{ same[0], same[1] });
    check.pass("kolibri11-long rejected: rows past a kept one leave the open block's keys; a 16-row ring loses them", .{});
}

pub fn run(gpu: Gpu, rest: []const []const u8) !void {
    if (rest.len < 1) return error.MissingArguments;
    const sub = rest[0];
    if (std.mem.eql(u8, sub, "pool")) return pool(gpu, rest[1..]);
    if (std.mem.eql(u8, sub, "paths")) return paths(gpu, rest[1..]);
    if (std.mem.eql(u8, sub, "exit")) return exit(gpu, rest[1..]);
    if (std.mem.eql(u8, sub, "resume")) return resumed(gpu, rest[1..]);
    if (std.mem.eql(u8, sub, "serial")) return serial(gpu, rest[1..]);
    if (std.mem.eql(u8, sub, "rejected")) return rejected(gpu, rest[1..]);
    return error.UnknownCommand;
}
