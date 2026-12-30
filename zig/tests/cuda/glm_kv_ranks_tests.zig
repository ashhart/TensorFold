//! `glm-kv-ranks CKPT`: full GLM's latent rows over three ranks give every rank's logits, and in 4.5 bits near ones.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const glm = @import("glm_cuda");

/// Prompts: dense, past the indexer's 2,048 keys, past a chunk, long; an odd position's window gathers its picks alone.
const lengths = [_]usize{ 500, 2020, 2331, 5000, 7001 };
/// Windows of `rows` after each: past the positions a row reads in bf16 and round their ring of 96, after the first.
const windows = [lengths.len]usize{ 40, 16, 16, 16, 16 };
const rows = 4;
const all = blk: {
    var n: usize = 0;
    for (windows) |w| n += w;
    break :blk n * rows;
};

/// `logits`: every row as first read, then the rows read again.
const Run = struct { firsts: [lengths.len]u32, logits: [2][]u16, exchanges: usize };

/// Rows on every rank, over them, and in 4.5 bits; those again, the first prompt alone, a decode's first four blanked.
const Form = enum { each, over, tfq, blank };

/// A window's logits, `n` rows of the whole vocabulary: each of the three shares holds a part of it.
fn whole(gpu: check.Gpu, a: std.mem.Allocator, e: *const glm.engine.Engine, out: []u16, n: usize) !void {
    const V = out.len / n;
    var at: usize = 0;
    for (0..e.local.len + 1) |j| {
        const v = if (j == 0) e.share.vocab.len() else e.local[j - 1].w.share.vocab.len();
        const part = try a.alloc(u16, n * v);
        try cuda.memory.download(gpu.d, if (j == 0) e.bd.logits else e.local[j - 1].bd.logits, std.mem.sliceAsBytes(part));
        for (0..n) |r| @memcpy(out[r * V + at ..][0..v], part[r * v ..][0..v]);
        at += v;
    }
    try check.expect(at == V and e.local.len == 2, "{d} shares hold {d} of {d} logits", .{ e.local.len + 1, at, V });
}

/// Every verify row's bf16 logits, the three shares in this process, the rows over them or on each, `step` a window.
fn one(gpu: check.Gpu, a: std.mem.Allocator, lib: *const cuda.nccl.Library, checkpoint: []const u8, form: Form, step: usize) !Run {
    const over = form != .each;
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, lib, 0, 1, "");
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    set.pair = false;
    set.kv_ranks = over;
    set.kvt = form == .tfq or form == .blank;
    set.kv_ranks_poison = over; // NaN under every gather: a row no rank sent would show
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, lib, comm, 0, 1, .{ .capacity = 8256, .mtp = false, .settings = set });
    defer e.deinit();
    var V = e.share.vocab.len();
    for (e.local) |*l| V += l.w.share.vocab.len();
    var out: Run = .{ .firsts = undefined, .logits = undefined, .exchanges = 0 };
    for (&out.logits) |*x| {
        x.* = try a.alloc(u16, all * V);
        @memset(x.*, 0);
    }
    var first: usize = 0; // a prompt's, of all rows
    for (lengths[0..if (form == .blank) 1 else lengths.len], windows[0..if (form == .blank) 1 else lengths.len], 0..) |len, count, i| {
        const ids = try a.alloc(u32, len);
        for (ids, 0..) |*u, n| u.* = @intCast(100 + (n * 7919 + i * 31) % 5000);
        try e.bind(@intCast(i));
        try e.begin(null);
        out.firsts[i] = try e.prefill(ids, null, null, null);
        for (0..count) |w| {
            if (form == .blank and w == blanked / rows + 1) try blank(e, len, blanked);
            var win: [rows]u32 = undefined;
            for (&win, 0..) |*u, r| u.* = @intCast(100 + (w * 1009 + r * 13 + i * 7) % 5000);
            var picks: [rows]u32 = undefined;
            var r: usize = 0;
            var seen: usize = 0;
            while (r < rows) { // the first pass keeps one row to all four, and another reads the rest again
                const n = @min(step, rows - r);
                try e.verify(win[r..][0..n], picks[r..][0..n], 0);
                try whole(gpu, a, e, out.logits[@intFromBool(r < seen)][(first + w * rows + r) * V ..][0 .. n * V], n);
                seen = r + n;
                const kept = if (r == 0) @min(n, 1 + w % rows) else n;
                try e.keep(kept);
                r += kept;
            }
        }
        first += count * rows;
        if (form == .tfq) try asKept(gpu, a, e, len + count * rows);
    }
    if (e.bd.kv_ranks) |*room| out.exchanges = room.picks.?.runs;
    return out;
}

/// Rows of the first window whose stored form the `blank` run zeroes: positions a later row alone reads from the cache.
const blanked = rows;

/// The first `n` rows after a prompt of `len`, as a decode stored them, zeroed in every layer on every share.
fn blank(e: *glm.engine.Engine, len: usize, n: usize) !void {
    for (0..e.local.len + 1) |j| for ((if (j == 0) &e.cur.st else &e.cur.more[j - 1]).caches) |x|
        try e.d.check(e.d.api.cuMemsetD8Async(x.lc + len * glm.kvt.row_bytes, 0, n * glm.kvt.row_bytes, e.stream.handle), "cuMemsetD8Async"); // before the head's end: on every share
}

/// The rows before `end`, all a decode's: each as stored lies near the bf16 row its share's ring holds, not the next.
fn asKept(gpu: check.Gpu, a: std.mem.Allocator, e: *glm.engine.Engine, end: usize) !void {
    const reach = glm.kvt_ranks.reach;
    const ring = reach + glm.forward.window_rows;
    const W = glm.kvt.width;
    try e.stream.synchronize();
    const kept = try a.alloc(u16, ring * W);
    for (0..e.local.len + 1) |j| {
        const b = if (j == 0) &e.bd else &e.local[j - 1].bd;
        const st = if (j == 0) &e.cur.st else &e.cur.more[j - 1];
        for (st.caches, 0..) |x, layer| {
            try cuda.memory.download(gpu.d, b.kv_ranks.?.kvt.?.ring.ptr + layer * ring * W * 2, std.mem.sliceAsBytes(kept));
            var sums: [3]f64 = @splat(0); // of the rows' squares, and of their distances from their own and the next
            for (end - reach..end - 1) |p| {
                const past = p -| glm.kv_ranks.head;
                if (p >= glm.kv_ranks.head and past % (e.local.len + 1) != j) continue; // another share's
                const at = if (p < glm.kv_ranks.head) p else glm.kv_ranks.head + past / (e.local.len + 1);
                var stored: [glm.kvt.row_bytes]u8 = undefined;
                try cuda.memory.download(gpu.d, x.lc + at * glm.kvt.row_bytes, &stored);
                var back: [W]u16 = undefined;
                try @import("contract_glm_kvt_ref.zig").readBack(&stored, &back);
                for (back, kept[p % ring * W ..][0..W], kept[(p + 1) % ring * W ..][0..W]) |v, own, next| {
                    sums[0] += wide(own) * wide(own);
                    sums[1] += (wide(v) - wide(own)) * (wide(v) - wide(own));
                    sums[2] += (wide(v) - wide(next)) * (wide(v) - wide(next));
                }
            }
            const own = 10 * std.math.log10(sums[0] / sums[1]);
            const next = 10 * std.math.log10(sums[0] / sums[2]);
            try check.expect(own > 20 and next < 10, "glm-kv-ranks: share {d}, layer {d}: rows a decode stored lie {d:.1} dB from theirs and {d:.1} from the next", .{ j, layer, own, next });
        }
    }
}

pub fn run(gpu: check.Gpu, checkpoint: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const each = try one(gpu, a, &lib, checkpoint, .each, rows);
    const over = try one(gpu, a, &lib, checkpoint, .over, rows);
    try check.expect(std.meta.eql(over.firsts, each.firsts), "first tokens differ: rows over the ranks {any}, on every rank {any}", .{ over.firsts, each.firsts });
    for (over.logits, each.logits) |x, y| try check.sameBytes("glm-kv-ranks: every verify logit, then the rows read again", std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
    try check.expect(over.exchanges > 0 and each.exchanges == 0, "{d} exchanges brought a list's rows", .{over.exchanges});
    check.pass("glm-kv-ranks: latent rows over three ranks give the logits of rows on every rank bit for bit, {d} windows of four rows after prompts of 500 to 7,001 tokens, three in four with rows taken back and read again", .{all / rows});
    const tfq = try one(gpu, a, &lib, checkpoint, .tfq, rows);
    const alone = try one(gpu, a, &lib, checkpoint, .tfq, 1);
    try check.sameBytes("glm-kv-ranks: 4.5-bit rows, windows of one row versus four", std.mem.sliceAsBytes(alone.logits[0]), std.mem.sliceAsBytes(tfq.logits[0]));
    const V = alone.logits[0].len / all;
    for (0..all / rows) |w| for (w * rows + 1 + w % rows..(w + 1) * rows) |r| // what the first pass did not keep
        try check.sameBytes("glm-kv-ranks: 4.5-bit rows read again", std.mem.sliceAsBytes(tfq.logits[1][r * V ..][0..V]), std.mem.sliceAsBytes(alone.logits[0][r * V ..][0..V]));
    const lost = try one(gpu, a, &lib, checkpoint, .blank, rows); // a control: the first row to read a blanked one, and none before
    const changed = for (0..windows[0] * rows) |r| {
        if (!std.mem.eql(u16, lost.logits[0][r * V ..][0..V], tfq.logits[0][r * V ..][0..V])) break r;
    } else all;
    try check.expect(changed == glm.kvt_ranks.reach, "rows a decode stored, blanked, change the logits from row {d} on, not from {d}", .{ changed, glm.kvt_ranks.reach });
    const far = try apart(tfq.logits[0], each.logits[0]);
    try check.expect(far > 0 and far < 0.035, "4.5-bit rows' logits stand {e:.3} of a row's spread from bf16 rows', on synthetic weights", .{far});
    check.pass("glm-kv-ranks: 4.5-bit rows over three ranks give logits {e:.3} of a row's spread from bf16 rows', the same in windows of one row and of four; a row a decode stored is near its own, and read {d} positions on", .{ far, glm.kvt_ranks.reach });
}

/// The mean over the verify rows of two runs' distance, each over its second's spread.
fn apart(x: []const u16, y: []const u16) !f64 {
    const V = x.len / all;
    var sum: f64 = 0;
    for (0..all) |r| {
        var mean: f64 = 0;
        for (y[r * V ..][0..V]) |v| mean += wide(v) / @as(f64, @floatFromInt(V));
        var diff: f64 = 0;
        var spread: f64 = 0;
        for (x[r * V ..][0..V], y[r * V ..][0..V]) |u, v| {
            if (!std.math.isFinite(wide(u)) or !std.math.isFinite(wide(v))) return error.NonFiniteLogits;
            diff += (wide(u) - wide(v)) * (wide(u) - wide(v));
            spread += (wide(v) - mean) * (wide(v) - mean);
        }
        sum += @sqrt(diff / spread) / @as(f64, @floatFromInt(all));
    }
    return sum;
}

fn wide(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}
