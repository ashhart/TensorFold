//! Clef-2 routes all rows before executing a layer's experts. Each expert's
//! token count determines its reduction order. Keep the larger temporary
//! projections and the recurrent solve confined to the existing 64-row tile.
const std = @import("std");
const cfg = @import("config.zig");
const tile = @import("metal_clef.zig").tile_rows;
const arena = @import("arena.zig");

pub fn bytes(n: usize) usize {
    // Seven views. Allow a page per alignment boundary and space for 256 counts.
    return 8 * 16384 + n * (8192 * 4 + 2048 * 2 + 4 * 2 + 256 * 2 + 8 * (4 + 2 + 4));
}

fn copy(b: anytype, dst: anytype, src: anytype) !void {
    if (try dst.bytes() != try src.bytes()) return error.Clef2MetalShape;
    try b.copy(dst.buffer, dst.offset, src.buffer, src.offset, try src.bytes());
}

pub fn forward(e: anytype, state: anytype, stream: anytype, joint: anytype, req: *anyopaque) !void {
    const E = @TypeOf(e.*);
    const Ops = @import("gpu_ops.zig").Ops(E.Gpu);
    const tokens = stream.prompt();
    const n = tokens.len;
    const k = if (e.gpu.clef) |*kern| kern else return error.Clef2MissingKernels;
    if (!e.healthy() or state.pos != 0 or n == 0 or n > 8192 or k.record_rows != n or e.trace != null or e.features)
        return error.Clef2NeedsDecisionRows;
    const size = bytes(n);
    var work = try arena.Arena(E.Storage).open(e.backend, size, try E.Storage.allocationBytes(size));
    defer work.close() catch {
        k.retained = work.buffer;
        e.fail();
    };
    const counts = try work.take(1, 256 + n * 8, .i32);
    const h = try work.take(n, 8192, .f32);
    const x = try work.take(n, 2048, .bf16);
    const inject = try work.take(n, 4, .bf16);
    const logits = try work.take(n, 256, .bf16);
    const picks = try work.take(n, 8, .i32);
    const weights = try work.take(n, 8, .bf16);
    var problem: cfg.Problem = .{};
    var o: Ops = .{ .gpu = &e.gpu, .model = &e.model, .scratch = &e.scratch, .host = e.a, .problem = &problem, .head_rows = .none };
    e.gpu.last_state_only = true;
    defer e.gpu.last_state_only = false;
    try e.gpu.begin();
    var cancelled = false;
    errdefer {
        e.gpu.discard();
        // A readout always starts with an empty stream. Do not expose a
        // partially computed layer as a state the lane owner can keep.
        if (cancelled) {
            state.reset() catch e.fail();
        } else {
            state.poison();
            e.fail();
        }
    }
    try state.beginMode(n, true);
    for (0..40) |layer| {
        const l = e.model.layers[layer];
        o.finished = layer;
        var start: usize = 0;
        while (start < n) : (start += tile) {
            if (stream.isCancelled()) {
                cancelled = true;
                return error.Cancelled;
            }
            k.start = @intCast(start);
            const len = @min(n - start, tile);
            const ids = tokens[start..][0..len];
            var lane = state.*;
            lane.pos = start;
            lane.base_pos = start;
            lane.rows = len;
            lane.tokens = @constCast(tokens);
            const res = try h.subRows(start, len);
            try e.scratch.rewind(0);
            if (layer == 0) {
                var patches: [64]Ops.EmbedPatch = undefined;
                var count: usize = 0;
                if (lane.vision) |v| for (v.spans) |s| {
                    const lo = @max(start, s.at);
                    const hi = @min(start + len, @as(usize, s.at) + s.n);
                    if (lo >= hi) continue;
                    if (count == patches.len) return error.Qwen4BatchRows;
                    patches[count] = .{ .dst_row = lo - start, .src = v.rows, .src_row = s.row + (lo - s.at), .count = hi - lo };
                    count += 1;
                };
                o.embed_patches = patches[0..count];
                try copy(e.backend, res, try o.embed(ids, 2048, 4));
                o.embed_patches = &.{};
                try e.scratch.rewind(0);
            }
            o.hidden = res;
            if (layer == 1) {
                _ = try o.ple(layer, &lane, ids, res);
                try e.scratch.rewind(0);
            }
            const a = (try o.hyper(layer, .attention, res, true)).?;
            const branch = if (layer % 4 == 3) try o.indexed(layer, &lane, a.mixed) else try o.delta(layer, &lane, a.mixed);
            _ = try o.writeback(res, branch, a.injection.?);
            const layout = lane.layout.layers[layer];
            if (start + len < n) {
                for ([_]@TypeOf(layout.conv){ layout.conv, layout.recurrent, layout.ple }) |range| {
                    if (range.bytes == 0) continue;
                    const dst = try lane.current(range);
                    const src = try lane.row(0, range);
                    try e.backend.copy(dst.buffer, dst.offset, src.buffer, src.offset, range.bytes);
                }
            }
            try e.scratch.rewind(0);
            const m = (try o.hyper(layer, .mlp, res, true)).?;
            try copy(e.backend, try x.subRows(start, len), m.mixed);
            try copy(e.backend, try inject.subRows(start, len), m.injection.?);
            try e.gpu.project(l.router.?, m.mixed, try logits.subRows(start, len));
            if (start / tile % 4 == 3) try e.gpu.flush();
        }
        try state.captured(layer);
        try k.route(try e.gpu.encoder(), logits, picks, weights);
        try k.ranks(try e.gpu.encoder(), picks, counts.buffer);
        const shared = l.dense orelse return error.Qwen4RoutedLayer;
        start = 0;
        while (start < n) : (start += tile) {
            if (stream.isCancelled()) {
                cancelled = true;
                return error.Cancelled;
            }
            k.start = @intCast(start);
            const len = @min(n - start, tile);
            const input = try x.subRows(start, len);
            try e.scratch.rewind(0);
            const gate = try o.project(l.shared_router.?, input);
            const gu = try o.swiglu(try o.project(shared.gate, input), try o.project(shared.up, input));
            const dense = try o.project(shared.down, gu);
            const acts = try e.scratch.take(len, 4096, .bf16);
            const routed = try e.scratch.take(len, 16384, .bf16);
            const out = try e.scratch.take(len, 2048, .f32);
            try k.routedProducts(try e.gpu.encoder(), e.gpu.bf16_moe.?.layers.items[layer], input, picks, counts.buffer, acts, routed);
            try k.experts(try e.gpu.encoder(), routed, try weights.subRows(start, len), dense, gate, out);
            try k.inject(try e.gpu.encoder(), try h.subRows(start, len), out, try inject.subRows(start, len), layer == 0);
            if (start / tile % 4 == 3) try e.gpu.flush();
        }
        try e.gpu.flush();
    }
    o.finished = 40;
    var start: usize = 0;
    while (start < n) : (start += tile) {
        if (stream.isCancelled()) {
            cancelled = true;
            return error.Cancelled;
        }
        const len = @min(n - start, tile);
        k.start = @intCast(start);
        try e.scratch.rewind(0);
        const final = (try o.hyper(0, .readout, try h.subRows(start, len), false)).?;
        try copy(e.backend, try x.subRows(start, len), final.mixed);
    }
    try state.advanced(tokens);
    try state.keep(n);
    try e.gpu.submit();
    try joint.consume(joint.ptr, req, x, 0, n);
}
