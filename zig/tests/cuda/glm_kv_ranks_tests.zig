//! `glm-kv-ranks CKPT`: full GLM's latent rows over its three ranks give the logits of rows on every rank, bit for bit.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const glm = @import("glm_cuda");

/// Prompts: dense, past the indexer's 2,048 keys, past a chunk, long; an odd position's window gathers its picks alone.
const lengths = [_]usize{ 500, 2020, 2331, 5000, 7001 };
const windows = 16;
const rows = 4;

/// `logits`: every row as first read, then the rows read again.
const Run = struct { firsts: [lengths.len]u32, logits: [2][]u16, exchanges: usize };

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

/// Every verify row's bf16 logits, the three shares in this process, the rows over them or on each.
fn one(gpu: check.Gpu, a: std.mem.Allocator, lib: *const cuda.nccl.Library, checkpoint: []const u8, over: bool) !Run {
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, lib, 0, 1, "");
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    set.pair = false;
    set.kv_ranks = over;
    set.kv_ranks_poison = over; // NaN under every gather: a row no rank sent would show
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, lib, comm, 0, 1, .{ .capacity = 8256, .mtp = false, .settings = set });
    defer e.deinit();
    var V = e.share.vocab.len();
    for (e.local) |*l| V += l.w.share.vocab.len();
    var out: Run = .{ .firsts = undefined, .logits = undefined, .exchanges = 0 };
    for (&out.logits) |*x| {
        x.* = try a.alloc(u16, lengths.len * windows * rows * V);
        @memset(x.*, 0);
    }
    for (lengths, 0..) |len, i| {
        const ids = try a.alloc(u32, len);
        for (ids, 0..) |*u, n| u.* = @intCast(100 + (n * 7919 + i * 31) % 5000);
        try e.bind(@intCast(i));
        try e.begin(null);
        out.firsts[i] = try e.prefill(ids, null, null, null);
        for (0..windows) |w| {
            var win: [rows]u32 = undefined;
            for (&win, 0..) |*u, r| u.* = @intCast(100 + (w * 1009 + r * 13 + i * 7) % 5000);
            var picks: [rows]u32 = undefined;
            var r: usize = 0;
            var seen: usize = 0;
            while (r < rows) { // the first pass keeps one row to all four, and another reads the rest again
                const n = rows - r;
                try e.verify(win[r..], picks[r..], 0);
                try whole(gpu, a, e, out.logits[@intFromBool(r < seen)][((i * windows + w) * rows + r) * V ..][0 .. n * V], n);
                seen = r + n;
                const kept = if (r == 0) 1 + w % rows else n;
                try e.keep(kept);
                r += kept;
            }
        }
    }
    if (e.bd.kv_ranks) |*room| out.exchanges = room.picks.?.runs;
    return out;
}

pub fn run(gpu: check.Gpu, checkpoint: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    const each = try one(gpu, a, &lib, checkpoint, false);
    const over = try one(gpu, a, &lib, checkpoint, true);
    try check.expect(std.meta.eql(over.firsts, each.firsts), "first tokens differ: rows over the ranks {any}, on every rank {any}", .{ over.firsts, each.firsts });
    for (over.logits, each.logits) |x, y| try check.sameBytes("glm-kv-ranks: every verify logit, then the rows read again", std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
    try check.expect(over.exchanges > 0 and each.exchanges == 0, "{d} exchanges brought a list's rows", .{over.exchanges});
    check.pass("glm-kv-ranks: latent rows over three ranks give the logits of rows on every rank bit for bit, {d} windows of four rows after prompts of 500 to 7,001 tokens, three in four with rows taken back and read again", .{lengths.len * windows});
}
