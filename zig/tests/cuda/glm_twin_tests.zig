//! `glm-twin-check A B`: two checkpoints of the same values in two formats, one GPU: how far their logits stand apart.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Gpu = check.Gpu;

/// A dense prompt, one past the indexer's 2,048 keys, and one past a prompt chunk.
const lengths = [_]usize{ 500, 2330, 5000 };
const windows = 16;
const rows = 4;

/// What one checkpoint gives: each prompt's first token and two drafts, then every verify row's bf16 logits.
const Run = struct { heads: [lengths.len][3]u32, logits: []u16, vocab: usize };

fn one(gpu: Gpu, a: std.mem.Allocator, lib: *const cuda.nccl.Library, checkpoint: []const u8, filed: ?bool) !Run {
    const glm = @import("glm_cuda");
    const comm = try @import("glm_lanes_tests.zig").openComm(gpu, lib, 0, 1, "");
    defer _ = lib.api.ncclCommDestroy(comm);
    var problem: []const u8 = "";
    var set = glm.ranks.Settings.read(&glm.ranks.environment, &problem) catch |err| {
        std.debug.print("REFUSE {s}\n", .{problem});
        return err;
    };
    if (filed) |v| set.embed_file = v;
    const capacity = 8256;
    const e = try glm.engine.Engine.init(gpu.gpa, gpu.io, gpu.d, gpu.ctx, checkpoint, lib, comm, 0, 1, .{ .capacity = capacity, .mtp = true, .settings = set });
    defer e.deinit();
    if (filed) |v| try check.expect((e.w.table != null) == v, "glm-twin-check: the token table is not {s} as asked, so there is nothing to compare", .{if (v) "in its file" else "loaded"});
    var link = try glm.follow.Link.init(gpu.gpa, gpu.d, lib, comm, e.stream, capacity);
    defer link.deinit();
    const x: glm.follow.Leader = .{ .e = e, .link = &link };
    defer x.end() catch {};
    const V = e.share.vocab.len();
    var out: Run = .{ .heads = undefined, .logits = try a.alloc(u16, lengths.len * windows * rows * V), .vocab = V };
    for (lengths, 0..) |len, i| {
        const ids = try a.alloc(u32, len);
        for (ids, 0..) |*u, n| u.* = @intCast(100 + (n * 7919 + i * 31) % 5000);
        try x.bind(@intCast(i));
        try x.begin(null);
        const first = try x.prefill(ids, null, null, null);
        var drafts: [glm.engine.max_drafts]u32 = undefined;
        try x.draft(true, &.{first}, 2, &drafts, null);
        out.heads[i] = .{ first, drafts[0], drafts[1] };
        for (0..windows) |w| { // the same ids for both checkpoints, whatever they picked
            var win: [rows]u32 = undefined;
            for (&win, 0..) |*u, r| u.* = @intCast(100 + (w * 1009 + r * 13 + i * 7) % 5000);
            var picks: [rows]u32 = undefined;
            try x.verify(&win, &picks, 0);
            const at = (i * windows + w) * rows * V;
            try cuda.memory.download(gpu.d, e.bd.logits, std.mem.sliceAsBytes(out.logits[at..][0 .. rows * V]));
        }
    }
    return out;
}

fn wide(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

/// `second`: a checkpoint, or `file`: the first's token table left in its file against loaded, bit for bit.
pub fn run(gpu: Gpu, first: []const u8, second: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var lib = try cuda.nccl.Library.open();
    defer lib.close();
    if (std.mem.eql(u8, second, "file")) {
        const at = try one(gpu, a, &lib, first, true);
        const in = try one(gpu, a, &lib, first, false);
        try check.expect(std.meta.eql(at.heads, in.heads), "first tokens and drafts: {any} from the file, {any} loaded", .{ at.heads, in.heads });
        try check.sameBytes("glm-twin-check: every verify logit, the token table in its file against loaded", std.mem.sliceAsBytes(at.logits), std.mem.sliceAsBytes(in.logits));
        return check.pass("glm-twin-check: a token table left in its file gives a loaded one's {d} rows of logits bit for bit", .{lengths.len * windows * rows});
    }
    const p = try one(gpu, a, &lib, first, null);
    const q = try one(gpu, a, &lib, second, null);
    try check.expect(p.vocab == q.vocab, "vocabularies {d} and {d}", .{ p.vocab, q.vocab });
    const V = p.vocab;
    for (lengths, 0..) |len, i| {
        var same: usize = 0;
        var worst: f64 = 0;
        var sum: f64 = 0;
        for (0..windows * rows) |r| {
            const at = (i * windows * rows + r) * V;
            const x = p.logits[at..][0..V];
            const y = q.logits[at..][0..V];
            var mean: f64 = 0;
            for (x) |v| mean += wide(v) / @as(f64, @floatFromInt(V));
            var diff: f64 = 0;
            var spread: f64 = 0;
            var top: [2]usize = .{ 0, 0 };
            for (x, y, 0..) |u, v, t| {
                if (!std.math.isFinite(wide(u)) or !std.math.isFinite(wide(v))) return error.NonFiniteLogits;
                diff += (wide(u) - wide(v)) * (wide(u) - wide(v));
                spread += (wide(u) - mean) * (wide(u) - mean);
                if (wide(u) > wide(x[top[0]])) top[0] = t;
                if (wide(v) > wide(y[top[1]])) top[1] = t;
            }
            const apart = @sqrt(diff / spread);
            same += @intFromBool(top[0] == top[1]);
            worst = @max(worst, apart);
            sum += apart;
        }
        std.debug.print("twin: prompt {d}: logits apart {e:.3} of their spread on average, {e:.3} at worst; top token the same on {d} of {d} rows; first token and drafts {any} / {any}\n", .{ len, sum / (windows * rows), worst, same, windows * rows, p.heads[i], q.heads[i] });
    }
    std.debug.print("twin: done, {d} rows of {d} logits\n", .{ lengths.len * windows * rows, V });
}
