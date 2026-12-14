//! tf-ling-vision's further checks: the shared plan's positions, the clip's frames, and the MRoPE kernel.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const qv = @import("qwen_vision");
const lv = @import("ling_vision");

const vl = core.qwen_vl;

/// The shared plan's positions (a run a picture or frame pair) against get_rope_index's.
pub fn layout(a: std.mem.Allocator, ids: []const u32, grids: []const qv.Grid, marks: [2]u32, want: []const i32) !bool {
    const runs = try a.alloc(qv.media.Run, grids.len);
    var g: usize = 0;
    for (ids, 0..) |t, i| if ((t == marks[0] or t == marks[1]) and (i == 0 or ids[i - 1] != t)) {
        if (g == grids.len) return false;
        runs[g] = .{ .at = @intCast(i), .gh = grids[g].h, .gw = grids[g].w };
        g += 1;
    };
    if (g != grids.len) return false;
    const src = try a.alloc(i32, ids.len);
    const pos = try a.alloc(i32, 3 * ids.len);
    const delta = qv.media.layout(ids.len, runs, src, pos);
    const same = std.mem.eql(i32, pos, want);
    std.debug.print("  shared plan positions: delta {d}, {s}\n", .{ delta, if (same) "equal" else "DIFFER" });
    return same;
}

const Frames = struct { rgb: [8]core.picture.Rgb };

fn decode(ctx: *anyopaque, indices: []const u32, sink: *vl.video.Sink) anyerror!void {
    const f: *Frames = @ptrCast(@alignCast(ctx));
    for (indices, 0..) |i, k| {
        const r = f.rgb[i];
        try sink.take(k, r.pixels, @intCast(r.width), @intCast(r.height), r.width * 3);
    }
}

/// The clip's eight frames (2 fps) through Ling's video sampling, against the processor's pixels.
pub fn video(a: std.mem.Allocator, io: std.Io, ref: []const u8, c: vl.Config, want: []const f32) !bool {
    var f: Frames = undefined;
    for (&f.rgb, 0..) |*r, i| {
        const path = try std.fmt.allocPrint(a, "{s}/frame{d}.png", .{ ref, i });
        r.* = try core.picture.decode(io, a, try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 24)));
    }
    const w: u32 = @intCast(f.rgb[0].width);
    const h: u32 = @intCast(f.rgb[0].height);
    const src: vl.video.Source = .{ .frames = 8, .rate_num = 2, .rate_den = 1, .width = w, .height = h, .ctx = &f, .decode = decode };
    const p = try vl.video.preparePlan(a, src, c, try lv.clipPlan(vl.video.Plan, a, src, 16384, lv.video_frames, 4096));
    var got: std.ArrayList(f32) = .empty;
    for (p.groups, p.times) |g, t| {
        std.debug.print("  pair: grid {d}x{d}, {d} tokens, at {d:.2} s\n", .{ g.gh, g.gw, g.tokens, t });
        try got.appendSlice(a, g.pixels);
    }
    var max: f32 = 0;
    if (got.items.len == want.len) for (got.items, want) |x, y| {
        max = @max(max, @abs(x - y));
    };
    std.debug.print("video preprocessing: {d} pairs, {d} values (reference {d}), max diff {e:.3}\n", .{ p.groups.len, got.items.len, want.len, max });
    return got.items.len == want.len and max <= 0.03;
}

/// tf_ling_rope3 at equal positions against tf_mla_rope (the same bits), and at 3D positions against float64.
pub fn rope(a: std.mem.Allocator, d: *const cuda.Driver, s: cuda.Stream) !bool {
    const rows = 96;
    const heads = 2;
    const width = heads * 64;
    var rng = std.Random.DefaultPrng.init(7);
    const x = try a.alloc(u16, rows * width);
    for (x) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    var inv: [32]f32 = undefined;
    for (&inv, 0..) |*v, i| v.* = @floatCast(1.0 / std.math.pow(f64, 6e6, @as(f64, @floatFromInt(2 * i)) / 64));
    var pos3: [3 * rows]i32 = undefined;
    for (0..rows) |r| for (0..3) |k| {
        pos3[k * rows + r] = 1000 + @as(i32, @intCast(r));
    };
    var buf = try cuda.DeviceBuffer.alloc(d, 3 * rows * width * 2 + 4 * 3 * rows + 4 + 128);
    defer buf.free();
    const xo = buf.ptr;
    const o1 = xo + rows * width * 2;
    const o2 = o1 + rows * width * 2;
    const pp = o2 + rows * width * 2;
    const p0 = pp + 4 * 3 * rows;
    const fq = p0 + 4;
    try buf.upload(0, std.mem.sliceAsBytes(x));
    try buf.upload(pp - xo, std.mem.sliceAsBytes(&pos3));
    try buf.upload(p0 - xo, std.mem.asBytes(&@as(i32, 1000)));
    try buf.upload(fq - xo, std.mem.sliceAsBytes(&inv));
    var mla = try cuda.Module.load(d, cuda.kernels.mla);
    defer mla.unload();
    var own = try cuda.Module.load(d, cuda.kernels.ling_rope3);
    defer own.unload();
    const grid: cuda.launch.Dim3 = .{ .x = rows, .y = heads };
    const sz: i64 = width;
    var a1: cuda.Args = .{};
    inline for (.{ xo, sz, @as(i64, 64), o1, sz, @as(i64, 64), p0, fq, @as(f32, 1) }) |v| a1.add(v);
    try cuda.launch.launch(try mla.function("tf_mla_rope"), .{ .grid = grid, .block = .{ .x = 32 } }, s, &a1);
    const run3 = struct {
        fn f(fun: cuda.Function, st: cuda.Stream, xx: u64, out: u64, p: u64, q: u64, g: cuda.launch.Dim3) !void {
            var args: cuda.Args = .{};
            inline for (.{ xx, @as(i64, width), @as(i64, 64), out, @as(i64, width), @as(i64, 64) }) |v| args.add(v);
            inline for (.{ p, @as(i64, rows), lv.hw_pairs, q, @as(f32, 1) }) |v| args.add(v);
            try cuda.launch.launch(fun, .{ .grid = g, .block = .{ .x = 32 } }, st, &args);
        }
    }.f;
    const fun = try own.function("tf_ling_rope3");
    try run3(fun, s, xo, o2, pp, fq, grid);
    try s.synchronize();
    const g1 = try a.alloc(u16, rows * width);
    const g2 = try a.alloc(u16, rows * width);
    try buf.download(o1 - xo, std.mem.sliceAsBytes(g1));
    try buf.download(o2 - xo, std.mem.sliceAsBytes(g2));
    const same = std.mem.eql(u16, g1, g2);
    // 3D positions: time r / 4, height 7 + r % 5, width 300 + r
    for (0..rows) |r| {
        pos3[r] = @intCast(r / 4);
        pos3[rows + r] = @intCast(7 + r % 5);
        pos3[2 * rows + r] = @intCast(300 + r);
    }
    try buf.upload(pp - xo, std.mem.sliceAsBytes(&pos3));
    try run3(fun, s, xo, o2, pp, fq, grid);
    try s.synchronize();
    try buf.download(o2 - xo, std.mem.sliceAsBytes(g2));
    var worst: f64 = 0;
    for (0..rows) |r| for (0..heads) |hh| for (0..32) |i| {
        const ax: usize = @backingInt(lv.axis(i, .{ 8, 12, 12 }));
        const ang = @as(f64, @floatFromInt(pos3[ax * rows + r])) * @as(f64, inv[i]);
        const at = r * width + hh * 64 + 2 * i;
        const x0 = bf(x[at]);
        const x1 = bf(x[at + 1]);
        const w0 = x0 * @cos(ang) - x1 * @sin(ang);
        const w1 = x1 * @cos(ang) + x0 * @sin(ang);
        worst = @max(worst, @abs(bf(g2[at]) - w0) / @max(1, @abs(w0)), @abs(bf(g2[at + 1]) - w1) / @max(1, @abs(w1)));
    };
    std.debug.print("mrope kernel: equal positions {s} tf_mla_rope; 3D positions worst diff {e:.3}\n", .{ if (same) "byte-equal to" else "DIFFER from", worst });
    return same and worst < 1.0 / 64.0;
}

fn bf(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}
