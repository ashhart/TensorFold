//! tf-inkling2-forward-xpu: Inkling 2's forward on a card: smoke, bar, trace, taps, time, chunks, digest, reopen.
const std = @import("std");
const r = @import("inkling2_run");
const open = @import("inkling2_forward_open.zig");
const bar = @import("inkling2_forward_bar.zig");
const dig = @import("inkling2_forward_digest.zig");
const chunks = @import("inkling2_forward_chunks.zig");

const F = open.F;
const S = open.S;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var args = try init.minimal.args.iterateAllocator(gpa);
    defer args.deinit();
    _ = args.skip();
    const mode = args.next() orelse return error.Usage;
    const dir = args.next() orelse return error.Usage;
    const is_trace = std.mem.eql(u8, mode, "trace");
    const is_taps = std.mem.eql(u8, mode, "taps");
    const is_time = std.mem.eql(u8, mode, "time");
    const is_chunks = std.mem.eql(u8, mode, "chunks");
    const is_digest = std.mem.eql(u8, mode, "digest");
    const is_reopen = std.mem.eql(u8, mode, "reopen");
    const is_bar = is_digest or is_reopen or is_chunks or is_trace or is_time or is_taps or std.mem.eql(u8, mode, "bar");
    if (!is_bar and !std.mem.eql(u8, mode, "smoke")) return error.Usage;
    const ref = if (is_bar) args.next() orelse return error.Usage else "";
    const prompt = if (is_bar) args.next() orelse return error.Usage else "";
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;

    var ids: []i32 = &.{};
    if (is_bar) ids = try bar.readIds(gpa, io, ref, prompt);
    defer gpa.free(ids);
    // chunks DIR REF PROMPT ORDINAL ROWS...: the prompt at 64 rows against each ROWS (the open fits them to the card)
    var sizes: [8]u32 = undefined;
    var n_sizes: usize = 0;
    if (is_chunks) while (args.next()) |a| : (n_sizes += 1) {
        if (n_sizes == sizes.len) return error.TooManyChunkSizes;
        sizes[n_sizes] = try std.fmt.parseInt(u32, a, 10);
    };
    var widest: u32 = 64;
    for (sizes[0..n_sizes]) |s| widest = @max(widest, s);
    const fed = if (is_digest) dig.wrap_tokens else ids.len;
    const context: u32 = if (is_bar) @intCast(std.mem.alignForward(usize, fed + 64, 256)) else 1024;
    if (is_reopen) return dig.reopen(gpa, io, dir, ordinal, context, ids[0..@min(ids.len, 600)]);
    const o = try open.open(gpa, io, dir, ordinal, context, if (is_chunks) 1 else 2, widest);
    defer o.deinit();
    const t = o.c.text;
    const ex = o.experts();
    const rg: bar.Rig(F, S, @TypeOf(o.loaded)) = .{ .gpa = gpa, .stream = o.stream, .ctx = &o.ctx, .loaded = o.loaded, .k = &o.kern, .x = &o.x, .ex = ex, .pool = &o.pool, .state = &o.view.state, .rows = o.rows, .hidden = t.hidden, .slots = o.slots };
    if (is_chunks) {
        const g = try r.glue.Geometry.fromText(t);
        return chunks.run(rg, g.vocab, ids, sizes[0..n_sizes], o.rows);
    }
    if (is_digest) return dig.queuedReplayed(rg, try r.glue.Geometry.fromText(t), ids);
    if (is_time) return bar.timing(rg, F, io, ids);
    if (is_taps) return bar.taps(rg, io, ref, prompt, ids);
    if (is_trace) return bar.trace(rg, io, ref, prompt, ids);
    if (is_bar) return bar.run(rg, io, ref, prompt, ids);
    const tokens = [_]u32{ 17, 301, 4096, 9 };
    for (tokens, 0..) |tok, i| {
        const chain = [_]r.forward.Chain{.{ .slot = 0, .p0 = @intCast(i), .tokens = &.{tok} }};
        try F.run(&o.kern, o.stream, o.loaded, &o.view.state, &o.x, ex, &chain, .{ .heads = 1 });
        try o.stream.synchronize();
        var id: i32 = 0;
        var val: f32 = 0;
        try o.stream.copy(&id, o.x.top_id, 4);
        try o.stream.copy(&val, o.x.top_v, 4);
        try o.stream.synchronize();
        std.debug.print("token {d} at {d}: top id {d} value {d}\n", .{ tok, i, id, val });
    }
}
