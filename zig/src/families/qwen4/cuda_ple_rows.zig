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
    const n = try std.math.mul(usize, tokens.len, heads);
    const diagnostics = if (comptime @hasField(@TypeOf(g.*), "ple_diagnostics")) g.ple_diagnostics else false;
    var counts: @import("ple_prefill.zig").IdCounts = .{};
    var consumed: usize = 0;
    var looked_up: usize = 0;
    defer if (diagnostics) std.debug.print("qwen4_ple_stage ids_planned={d} ids_attempted={d} ids_completed={d} ids_lookup_completed={d} ids_consumed={d} ids_discarded={d}\n", .{ n, counts.attempted, counts.completed, looked_up, consumed, counts.completed - consumed });
    var local: [256]usize = undefined;
    const ids = if (n <= local.len) local[0..n] else try a.alloc(usize, n);
    defer if (n > local.len) a.free(ids);
    try g.ple_history.idsCounted(w.policy, offset, tokens, ids, if (diagnostics) &counts else null);
    try g.backend.enter();
    if (embedding.buffer.d != g.backend.driver) return error.Qwen4DeviceContext;
    var upload = try C.copy_source.Stage.temporary(g.backend.driver, bytes);
    defer upload.deinit();
    const dst = std.mem.bytesAsSlice(u16, upload.buf.?.bytes[0..bytes]);
    try fill(a, weights, w.table, ids, tokens.len, heads, width, dst, problem, g.ple_bound, if (g.ple_readahead) .{} else null);
    looked_up = n;
    var id_digest: [32]u8 = undefined;
    var token_digest: [32]u8 = undefined;
    var staged_digest: [32]u8 = undefined;
    if (diagnostics) {
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(ids), &id_digest, .{});
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(tokens), &token_digest, .{});
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(dst), &staged_digest, .{});
    }
    try upload.copyTo(embedding.buffer, to, g.backend.stream);
    upload.abandon();
    if (diagnostics) {
        try g.backend.drain();
        consumed = n;
        const id_hex = std.fmt.bytesToHex(id_digest, .lower);
        const token_hex = std.fmt.bytesToHex(token_digest, .lower);
        const staged_hex = std.fmt.bytesToHex(staged_digest, .lower);
        std.debug.print("qwen4_ple_stage_sha256 rows={d} offset={d} bytes={d} tokens_sha256={s} id_sha256={s} sha256={s}\n", .{ tokens.len, offset, bytes, &token_hex, &id_hex, &staged_hex });
    }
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
