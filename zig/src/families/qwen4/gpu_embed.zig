//! Fill the per-stream embedding rows and apply media patches before the first layer.
const std = @import("std");

pub fn fill(comptime G: type, o: anytype, tokens: []const u32, hidden: usize, streams: usize, h: anytype) !void {
    const bytes = try std.math.mul(usize, hidden, 2);
    try fillRows(G, o, tokens, hidden, streams, h, bytes);
    for (o.embed_patches) |pt| {
        for (0..pt.count) |k| {
            const dst_r = pt.dst_row + k;
            const src_off = (pt.src_row + k) * bytes;
            for (0..streams) |s| try o.scratch.backend.copy(h.buffer, h.offset + (dst_r * streams + s) * bytes, pt.src, src_off, bytes);
        }
    }
}

fn fillRows(comptime G: type, o: anytype, tokens: []const u32, hidden: usize, streams: usize, h: anytype, bytes: usize) !void {
    const B = G.Storage;
    if (comptime @hasDecl(G, "stageEmbed")) {
        if (try o.gpu.stageEmbed(hidden, streams, tokens.len, h)) return;
    }
    if (o.model.weights.input.buffer) |table| {
        for (tokens, 0..) |token, r| {
            if (token >= o.model.c.vocab) return error.TokenOutOfRange;
            for (0..streams) |s| try o.scratch.backend.copy(h.buffer, h.offset + (r * streams + s) * bytes, table, token * bytes, bytes);
        }
    } else if (comptime @hasDecl(B, "beginStage")) {
        var done = false;
        if (comptime @hasDecl(G, "embedBroadcast")) {
            if (tokens.len >= 32 and streams > 1 and (hidden & 7) == 0) {
                const mark = o.scratch.used;
                if (o.scratch.take(tokens.len, hidden, .bf16)) |tmp| {
                    defer o.scratch.rewind(mark) catch {};
                    const count1 = try std.math.mul(usize, tokens.len, hidden);
                    const stage = try o.scratch.backend.beginStage(count1 * 2);
                    var stage_owned = true;
                    errdefer if (stage_owned) o.scratch.backend.release(stage);
                    const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
                    try o.model.weights.lookupEmbedBatch(o.model.embedding, tokens, hidden, 1, dst[0..count1], o.problem);
                    stage_owned = false;
                    try o.scratch.backend.commitStage(tmp.buffer, tmp.offset, stage, count1 * 2);
                    done = try o.gpu.embedBroadcast(tmp, h, hidden, streams);
                } else |_| {}
            }
        }
        if (!done) {
            const count = try std.math.mul(usize, tokens.len, try std.math.mul(usize, streams, hidden));
            const stage = try o.scratch.backend.beginStage(count * 2);
            var stage_owned = true;
            errdefer if (stage_owned) o.scratch.backend.release(stage);
            const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
            try o.model.weights.lookupEmbedBatch(o.model.embedding, tokens, hidden, streams, dst[0..count], o.problem);
            stage_owned = false;
            try o.scratch.backend.commitStage(h.buffer, h.offset, stage, count * 2);
        }
    } else {
        // Every stream's copy of every row goes up in one staged write.
        const rows = try o.host.alloc(u16, try std.math.mul(usize, tokens.len, try std.math.mul(usize, streams, hidden)));
        defer o.host.free(rows);
        try o.model.weights.lookupEmbedBatch(o.model.embedding, tokens, hidden, streams, rows, o.problem);
        try o.scratch.backend.write(h.buffer, h.offset, std.mem.sliceAsBytes(rows));
    }
}
