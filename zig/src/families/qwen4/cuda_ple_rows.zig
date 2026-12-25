//! PLE row selection and lookup share one ID window and write the CUDA copy source without intermediate rows.
const std = @import("std");
const rows = @import("ple_rows.zig");
const bound = @import("ple_bound.zig");

pub fn stage(comptime C: type, g: anytype, a: std.mem.Allocator, weights: anytype, w: anytype, tokens: []const u32, embedding: anytype, offset: usize, problem: anytype) !void {
    const c = g.c;
    const bytes = try std.math.mul(usize, tokens.len, try std.math.mul(usize, c.ple_dim, 2));
    const to = try std.math.add(usize, embedding.offset, try std.math.mul(usize, offset, c.ple_dim * 2));
    if (to > embedding.buffer.len or bytes > embedding.buffer.len - to) return error.Qwen4StateRange;
    if (comptime @hasField(@TypeOf(g.*), "decode_graph")) {
        if (g.decode_graph) |*dg| if (dg.active and tokens.len == 1 and offset == 0) {
            return g.backend.copy(embedding.buffer, to, dg.d_ple, 0, bytes);
        };
    }
    const heads = (c.ngram - 1) * c.ngram_heads;
    const width = c.ple_dim / heads;
    const early: ?[]const u16 = if (comptime @hasField(@TypeOf(g.*), "prompt_rows")) if (g.prompt_rows) |work| work.take(w.table, tokens, offset) else null else null;
    const n = if (early != null) 0 else try std.math.mul(usize, tokens.len, heads);
    var local: [256]usize = undefined;
    const ids = if (n <= local.len) local[0..n] else try a.alloc(usize, n);
    defer if (n > local.len) a.free(ids);
    if (early == null) try g.ple_history.ids(w.policy, offset, tokens, ids);
    try g.backend.enter();
    if (embedding.buffer.d != g.backend.driver) return error.Qwen4DeviceContext;
    var upload = try C.copy_source.Stage.temporary(g.backend.driver, bytes);
    defer upload.deinit();
    const dst = std.mem.bytesAsSlice(u16, upload.buf.?.bytes[0..bytes]);
    if (early) |staged| @memcpy(dst, staged) else try fill(a, weights, w.table, ids, tokens.len, heads, width, dst, problem, g.ple_bound, if (g.ple_readahead) .{} else null);
    try upload.copyTo(embedding.buffer, to, g.backend.stream);
    upload.abandon();
}

pub fn fill(a: std.mem.Allocator, weights: anytype, table: []const u8, ids: []const usize, count: usize, heads: usize, width: usize, dst: []u16, problem: anytype, held: ?*bound.Bound, advise: ?@import("core").safetensors.mapped_rows.Advise) !void {
    if (held) |b| {
        var bounded: bound.Bounded(@TypeOf(weights.*)) = .{ .inner = weights, .bound = b };
        var clip = b.advise(advise orelse .{});
        if (advise != null) rows.adviseIds(a, &bounded, table, ids, width, problem, clip.advice()) catch {};
        for (ids, 0..) |id, i| try bounded.lookup(table, id, dst[i * width ..][0..width], problem);
    } else {
        if (advise) |hint| rows.adviseIds(a, weights, table, ids, width, problem, hint) catch {};
        try weights.lookupPleBatch(table, ids, count, heads, width, dst, problem);
    }
}
