//! TEST-ONLY scoring, not in the serving path: a reference's greedy replies teacher-forced through the served prompt
//! engine (the kernels the server runs: Thor experts, the Thor lane per TF_THOR_LANE, passes of TF_FLASHNEXT_CHUNK
//! rows), every reply position's scores. The Thor quality rule (2026-10-30): top-1 agreement and KL against production.
//!
//!   flashnext-score <model-dir> <in-file>...
//!
//! An in-file holds whitespace-separated ids: "L n k", L prompt ids, n reply ids, then k ids a reply position (the
//! reference's top-k there). The prompt but its last id takes the engine's own passes; its last id and the reply but its
//! last id take one pass that returns every row's scores. Each reply position prints one line "SCORE {json}": the file,
//! the position j, our argmax, the log-sum-exp over the vocabulary, the reply token's score, our top-20 ids and scores,
//! and the scores of the reference's k ids (scores are the head's bf16 values; a logprob is score - lse).

const std = @import("std");
const cuda = @import("cuda");
const flash = @import("flashnext");

const prompt = flash.prompt;
const vocab = prompt.vocabulary;
const top_n = 20;
/// Reply rows one scoring pass takes at most.
const rows_max = 512;

fn score(raw: u16) f32 {
    return @bitCast(@as(u32, raw) << 16);
}

fn readIds(gpa: std.mem.Allocator, io: std.Io, path: []const u8) ![]u32 {
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 26));
    defer gpa.free(text);
    var ids: std.ArrayList(u32) = .empty;
    errdefer ids.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, text, ", \t\r\n");
    while (it.next()) |part| try ids.append(gpa, try std.fmt.parseInt(u32, part, 10));
    return ids.toOwnedSlice(gpa);
}

/// One row: argmax (first of equal maxima, as the engine's), top-20 (equal scores in id order), log-sum-exp in f64.
const Row = struct {
    am: u32 = 0,
    lse: f64 = 0,
    ids: [top_n]u32 = @splat(0),
    vals: [top_n]f32 = @splat(-std.math.inf(f32)),

    fn of(row: []const u16) Row {
        var r: Row = .{};
        var count: usize = 0;
        var best = -std.math.inf(f32);
        for (row, 0..) |raw, i| {
            const v = score(raw);
            if (v > best) {
                best = v;
                r.am = @intCast(i);
            }
            if (count < top_n or v > r.vals[top_n - 1]) {
                var at: usize = @min(count, top_n - 1);
                while (at > 0 and r.vals[at - 1] < v) : (at -= 1) {
                    if (at < top_n) {
                        r.vals[at] = r.vals[at - 1];
                        r.ids[at] = r.ids[at - 1];
                    }
                }
                r.vals[at] = v;
                r.ids[at] = @intCast(i);
                count = @min(count + 1, top_n);
            }
        }
        var sum: f64 = 0;
        for (row) |raw| sum += @exp(@as(f64, score(raw)) - best);
        r.lse = @as(f64, best) + @log(sum);
        return r;
    }
};

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 3) {
        std.debug.print("usage: flashnext-score <model-dir> <in-file>... (TEST-ONLY; SCORE lines on stderr)\n", .{});
        return 2;
    }
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var glue = try flash.Glue.load(&driver);
    defer glue.deinit();
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    // the server's kernels: no captured set, our glue for every entry
    const own: flash.Tri = .{ .own = &glue, .s = stream };
    var e = try prompt.Engine.init(gpa, io, &driver, &stream, args[1]);
    defer e.deinit();
    var out = try cuda.DeviceBuffer.alloc(&driver, rows_max * vocab * 2);
    defer out.free();
    const host = try gpa.alloc(u16, rows_max * vocab);
    defer gpa.free(host);
    for (args[2..]) |path| {
        const all = try readIds(gpa, io, path);
        defer gpa.free(all);
        if (all.len < 3) return error.BadScoreInput;
        const l: usize = all[0];
        const n: usize = all[1];
        const k: usize = all[2];
        if (l < 1 or n < 1 or n > rows_max or n > e.chunk or all.len != 3 + l + n + n * k) return error.BadScoreInput;
        const ids = all[3..][0..l];
        const reply = all[3 + l ..][0..n];
        const tops = all[3 + l + n ..][0 .. n * k];
        var seq = try e.newSeq(l + n + 1);
        defer seq.deinit(gpa);
        const began = std.Io.Clock.awake.now(io).toNanoseconds();
        if (l > 1) try e.forward(flash.Tri, own, &seq, ids[0 .. l - 1], .{ .logits = .none, .prompt = true });
        const in = try gpa.alloc(u32, n);
        defer gpa.free(in);
        in[0] = ids[l - 1];
        if (n > 1) @memcpy(in[1..], reply[0 .. n - 1]);
        try e.forward(flash.Tri, own, &seq, in, .{ .logits = .all, .logits_out = out.ptr });
        try stream.synchronize();
        const ms = @divTrunc(std.Io.Clock.awake.now(io).toNanoseconds() - began, 1_000_000);
        try out.download(0, std.mem.sliceAsBytes(host[0 .. n * vocab]));
        const name = std.fs.path.basename(path);
        for (0..n) |j| {
            const row = host[j * vocab ..][0..vocab];
            const r = Row.of(row);
            std.debug.print("SCORE {{\"f\":\"{s}\",\"j\":{d},\"am\":{d},\"lse\":{d:.6},\"r\":{d},\"t\":[", .{ name, j, r.am, r.lse, score(row[reply[j]]) });
            for (r.ids, 0..) |v, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ",", v });
            std.debug.print("],\"tl\":[", .{});
            for (r.vals, 0..) |v, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ",", v });
            std.debug.print("],\"q\":[", .{});
            for (tops[j * k ..][0..k], 0..) |t, i| std.debug.print("{s}{d}", .{ if (i == 0) "" else ",", score(row[t]) });
            std.debug.print("]}}\n", .{});
        }
        std.debug.print("SCORED {s}: {d} prompt ids, {d} reply positions, {d} ms (passes of {d} rows)\n", .{ name, l, n, ms, e.chunk });
    }
    return 0;
}
