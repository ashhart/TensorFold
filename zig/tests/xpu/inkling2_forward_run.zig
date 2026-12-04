//! tf-inkling2-forward-xpu: Inkling 2's forward on a card: `smoke DIR`, `bar DIR REF PROMPT`, `trace DIR REF PROMPT`.
const std = @import("std");
const r = @import("inkling2_run");
const open = @import("inkling2_forward_open.zig");
const bar = @import("inkling2_forward_bar.zig");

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
    const is_bar = is_trace or is_time or is_taps or std.mem.eql(u8, mode, "bar");
    if (!is_bar and !std.mem.eql(u8, mode, "smoke")) return error.Usage;
    const ref = if (is_bar) args.next() orelse return error.Usage else "";
    const prompt = if (is_bar) args.next() orelse return error.Usage else "";
    const ordinal: ?u32 = if (args.next()) |o| try std.fmt.parseInt(u32, o, 10) else null;

    var ids: []i32 = &.{};
    if (is_bar) ids = try bar.readIds(gpa, io, ref, prompt);
    defer gpa.free(ids);
    const context: u32 = if (is_bar) @intCast(std.mem.alignForward(usize, ids.len + 64, 256)) else 1024;
    const o = try open.open(gpa, io, dir, ordinal, context, 2, 64);
    defer o.deinit();
    const t = o.c.text;
    const ex = o.experts();
    const rg: bar.Rig(F, S, @TypeOf(o.loaded)) = .{ .gpa = gpa, .stream = o.stream, .ctx = &o.ctx, .loaded = o.loaded, .k = &o.kern, .x = &o.x, .ex = ex, .pool = &o.pool, .state = &o.view.state, .rows = o.rows, .hidden = t.hidden, .slots = o.slots };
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
