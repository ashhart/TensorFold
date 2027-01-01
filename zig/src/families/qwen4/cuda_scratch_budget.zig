const std = @import("std");
const cfg = @import("config.zig");
const qsa = @import("cuda_attention.zig");
const life = @import("scratch_lifetime.zig");

const Builder = struct {
    requests: [64]life.Request = undefined,
    count: usize = 0,

    fn add(b: *Builder, rows: usize, width: usize, element_bytes: usize, first: usize, last: usize) !void {
        const n = try std.math.mul(usize, try std.math.mul(usize, rows, width), element_bytes);
        b.requests[b.count] = .{ .bytes = n, .first = first, .last = last };
        b.count += 1;
    }

    fn hc(b: *Builder, c: *const cfg.Config, rows: usize, first: usize, last: usize, inject: bool) !void {
        try b.add(rows, c.wide() / 256, 4, first, last);
        for ([_]usize{ c.wide(), c.lowrank, c.lowrank, c.wide(), c.hidden }) |width|
            try b.add(rows, width, 2, first, last);
        try b.add(rows, c.hidden / 32, 4, first, last);
        if (inject) for (0..2) |_| try b.add(rows, c.streams, 2, first, last);
    }
};

/// Reservation intervals retain bump allocations until writeback; QSA and GDN are alternative mixer envelopes.
pub fn bytes(c: *const cfg.Config, g: qsa.Geometry, s: @import("native_admission.zig").ScratchShape) !usize {
    if (s.rows == 0 or s.call_rows == 0 or s.call_rows > s.capacity or s.streams == 0)
        return error.Qwen4ScratchShape;
    var b: Builder = .{};
    try b.add(s.rows, c.wide(), 2, 0, 4);
    if (c.ple_count > 0) {
        try b.add(s.rows, c.ple_dim, 2, 1, 2);
        try b.add(s.rows, try std.math.add(usize, c.wide(), c.hidden), 2, 1, 2);
        try b.add(s.rows, c.wide(), 2, 1, 2);
        for (0..2) |_| try b.add(s.rows, c.wide(), 2, 1, 2);
        const segments = @min(s.streams, s.rows);
        const tail = try std.math.mul(usize, c.ple_conv - 1, c.ngram);
        const cin_rows = try std.math.add(usize, s.rows, try std.math.mul(usize, segments, tail));
        try b.add(cin_rows, c.wide(), 2, 1, 2);
        try b.add(s.rows, c.streams, 4, 1, 2);
        try b.add(segments, 30, 1, 1, 2);
    }
    try b.hc(c, s.rows, 1, 2, true);
    const linear_width = try std.math.add(usize, c.convWidth(), try std.math.add(usize, c.valueWidth(), try std.math.mul(usize, 2, c.value_heads)));
    try b.add(s.rows, linear_width, 2, 1, 1);
    try b.add(s.rows, @max(c.convWidth(), @max(c.valueWidth(), c.value_heads)), 2, 1, 1);
    try b.add(s.rows, c.valueWidth(), 2, 1, 1);
    try b.add(s.rows, c.valueWidth() / 32, 4, 1, 1);
    try b.add(s.rows, c.hidden, 2, 1, 1);
    try b.add(s.rows, g.projectionWidth(), 2, 2, 2);
    const largest_projection = @max(2 * g.heads * 256, @max(g.kv * 256, (g.index_heads + 1) * g.index_dim));
    try b.add(s.rows, largest_projection, 2, 2, 2);
    try b.add(s.rows, g.heads * 256, 2, 2, 2);
    // Retain all QSA temporaries for packed lanes, whose combined rows may exceed a single cache capacity.
    const batch_rows = if (s.streams > 1) @min(s.rows, @import("cuda_batch_plan.zig").max_rows) else 0;
    const rows = @max(s.call_rows, batch_rows);
    const call: qsa.Call = .{ .rows = rows, .start = s.capacity -| rows, .capacity = @max(s.capacity, rows), .eps = c.eps, .gate = false, .phase_scratch = true, .retain_scratch = true };
    const workspace = try @import("cuda_scratch.zig").layout(try qsa.sizes(g, call), call);
    try b.add(1, try life.aligned(workspace.stats.peak, 4), 1, 2, 2);
    try b.add(s.rows, c.hidden, 2, 2, 2);
    try b.hc(c, s.rows, 3, 3, true);
    if (c.experts > 0) {
        try b.add(s.rows, c.experts, 2, 3, 3);
        try b.add(s.rows, 1, 2, 3, 3);
    }
    for (0..3) |_| try b.add(s.rows, c.intermediate, 2, 3, 3);
    try b.add(s.rows, c.hidden, 2, 3, 3);
    if (c.experts > 0) {
        try b.add(s.rows, c.hidden, 2, 3, 3);
        try b.add(s.rows, c.top_k, 4, 3, 3);
        try b.add(s.rows, c.top_k, 2, 3, 3);
        try b.add(s.rows, try std.math.mul(usize, c.top_k, c.hidden), 2, 3, 3);
        try b.add(s.rows, try std.math.mul(usize, c.top_k, c.intermediate), 2, 3, 3);
    }
    try b.hc(c, s.rows, 4, 4, false);
    const logits = try std.math.mul(usize, c.vocab, 2);
    const parts = try std.math.mul(usize, (try std.math.add(usize, c.vocab, 255)) / 256, 16);
    try b.add(s.logit_rows, @max(logits, parts), 1, 4, 4);
    var offsets: [64]usize = undefined;
    return (try life.plan(b.requests[0..b.count], offsets[0..b.count])).peak;
}
