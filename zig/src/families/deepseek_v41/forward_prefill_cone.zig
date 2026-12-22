//! TF_DSV41_PREFILL=cone's device side: its planned programs and the decoder pass over a call's exact cone (cone.zig).

const std = @import("std");
const block_prefill = @import("block_prefill.zig");
const buffers = @import("buffers.zig");
const longpf = @import("longpf.zig");
const image_opts = @import("image_opts.zig");
const fwd = @import("forward.zig");
const cone = @import("cone.zig");
const pf = @import("forward_prefill.zig");
const pf_glue = @import("forward_prefill_glue.zig");
const Forward = fwd.Forward;
const decoderLayers = pf.decoderLayers;
const encoderLayers = pf.encoderLayers;
const lastStart = pf.lastStart;
const glueFn = pf_glue.glueFn;

/// The boot check's workspace term for this forward: `workspace` plus, in cone mode, its stash ring.
pub fn bootWorkspace(f: *const Forward, workspace: u64) u64 {
    return cone.priced(pf.state(f).mode, f.cfg, f.opts.stash_rows, workspace);
}

/// TF_DSV41_PREFILL=cone's programs: replay's encoder segment, then a decoder pass at each row count its paths change.
pub fn plan(f: *Forward, p: *buffers.Plan, rows: u32, layers: []const u32) !void {
    const enc = try encoderLayers(f, layers);
    const dec = try decoderLayers(f, layers);
    var ea = std.heap.ArenaAllocator.init(f.gpa);
    defer ea.deinit();
    try p.add(try block_prefill.emitReplay(ea.allocator(), f.cfg, f.widths, image_opts.planOptions(f), enc, rows, 0, .encoder));
    for ([_]u32{ 16, 17, 32, 33, 127, 128, rows }) |m| {
        if (m > rows) continue;
        const top = try lastStart(f, dec, m, .decoder);
        for ([_]i64{ 0, top }) |start| {
            var da = std.heap.ArenaAllocator.init(f.gpa);
            defer da.deinit();
            try p.add(try block_prefill.emitCone(da.allocator(), f.cfg, f.widths, image_opts.planOptions(f), dec, m, start, start));
        }
    }
}

/// TF_DSV41_PREFILL=cone: the decoder over a call's exact cone [end - R, end) from the stash, windows from end - R.
pub fn decoder(f: *Forward, ids: []const u32) !void {
    const st = pf.state(f);
    if (f.slot.pending != null) return error.BadWindow;
    const R: u64 = try cone.rows(f.cfg);
    const end = f.slot.pos;
    if (ids.len < R or end < ids.len) return error.BadWindow;
    // Release any wide encoder workspace before decoder passes so peak memory stays bounded and passes stay <= 2K.
    try pf.k4Release(f);
    const lo = end - R;
    const p0 = end - ids.len;
    const seg: u64 = @intCast(f.opts.prefill_rows);
    var sa = std.heap.ArenaAllocator.init(f.gpa);
    defer sa.deinit();
    const layers = try decoderLayers(f, try f.backbone(sa.allocator()));
    // one pass per call segment the cone meets, the first cut at end - R; nothing committed, rows read past `end` exact
    var at = lo;
    while (at < end) {
        const n = cone.pass(p0, seg, at, end);
        var pa = std.heap.ArenaAllocator.init(f.gpa);
        defer pa.deinit();
        // the pass's ids are the call's; no decoder layer reads Engram
        const rows = ids[@intCast(at - p0)..][0..@intCast(n)];
        const cs = try block_prefill.emitCone(pa.allocator(), f.cfg, f.widths, image_opts.segmentOptions(f, rows), layers, @intCast(n), @intCast(at), @intCast(lo));
        f.ids = rows;
        f.slot.pending = .{ .start = at, .n = @intCast(n) };
        defer f.slot.pending = null;
        st.layers = layers;
        st.moe = 0;
        f.runner.glue = .{ .ctx = f, .run = glueFn };
        try longpf.window(&st.long, f.gpa, f.runner, f.kv, at, cs);
        if (f.runner.prof) |pr| pr.prefillRows(@intCast(n), true);
        // the drafter's context rows: the last pass's taps, the call's last segment's as in full mode
        st.taps_at = at;
        st.taps_rows = @intCast(n);
        at += n;
    }
    f.last_rows = 0;
    // TF_DSV41_STREAM_LAZY: the prompt is prefilled, its stream scratch goes back (as the replay's `finish`)
    try longpf.release(&st.long, f.runner);
}
