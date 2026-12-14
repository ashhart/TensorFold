//! `tf-ling-vision <vision dir> <pack dir> <reference dir>`: Ling-3.2's tower, preprocessing and 3D rope positions.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const qv = @import("qwen_vision");
const lv = @import("ling_vision");
const more = @import("ling_vision_more.zig");

const vl = core.qwen_vl;
const cases = [_][]const u8{ "red", "doc", "video" };

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    f32_arena = a;
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 4) {
        std.debug.print("usage: tf-ling-vision <vision dir> <pack dir> <reference dir>\n", .{});
        return 2;
    }
    const ref = args[3];
    const config = try readFile(a, io, args[2], "config.json");
    const vc = (try vl.Config.parse(a, config, try readFile(a, io, args[2], "preprocessor_config.json"), null)) orelse
        return error.NoVisionConfig;
    if (vc.patch != qv.patch or vc.temporal != qv.temporal or vc.merge != qv.merge) return error.UnsupportedVision;
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, config, .{});
    const text_hidden: usize = @intCast(root.object.get("text_config").?.object.get("hidden_size").?.integer);
    const c = lv.tower(qv.Config, vc, text_hidden);
    var fail = false;

    // pictures: the engine's decode, resize and patch order against the processor's pixel_values
    for ([_][]const u8{ "red", "doc" }) |name| {
        const png = try readFile(a, io, ref, try std.fmt.allocPrint(a, "{s}.png", .{name}));
        const p = try vl.geometry.prepare(io, a, png, vc, qv.max_patches / 4);
        const grid = try readNpy(a, io, ref, try std.fmt.allocPrint(a, "{s}_grid.npy", .{name}));
        const g = i32Slice(grid.data);
        const want = f32Slice((try readNpy(a, io, ref, try std.fmt.allocPrint(a, "{s}_pixels.npy", .{name}))).data);
        const same = p.gh == g[1] and p.gw == g[2] and p.pixels.len == want.len;
        std.debug.print("{s} preprocessing: grid {d}x{d} (reference {d}x{d})\n", .{ name, p.gh, p.gw, g[1], g[2] });
        if (!same) {
            fail = true;
            continue;
        }
        const st = compare(want, p.pixels, qv.patch_width);
        report("  pixels", st);
        if (st.max_abs > 0.03) fail = true; // two 8-bit levels after normalising
    }

    // 3D rope positions from the reference's token ids and grids
    for (cases) |name| {
        const ids_raw = i32Slice((try readNpy(a, io, ref, try std.fmt.allocPrint(a, "{s}_ids.npy", .{name}))).data);
        const want = i32Slice((try readNpy(a, io, ref, try std.fmt.allocPrint(a, "{s}_pos.npy", .{name}))).data);
        const grids = try gridsOf(a, io, ref, name);
        const ids = try a.alloc(u32, ids_raw.len);
        for (ids, ids_raw) |*o, x| o.* = @intCast(x);
        const n = ids.len;
        const got = try a.alloc(i32, 3 * n);
        const lg = try a.alloc(lv.Grid, grids.len);
        for (lg, grids) |*o, g| o.* = .{ .h = g.h, .w = g.w };
        const delta = try lv.positions(ids, vc.image_token, vc.video_token.?, lg, vc.merge, .{
            got[0..n], got[n .. 2 * n], got[2 * n ..],
        });
        const same = std.mem.eql(i32, got, want);
        const verdict = if (same) "equal" else "DIFFER";
        std.debug.print("{s} positions: {d} tokens, delta {d}, {s}\n", .{ name, n, delta, verdict });
        if (!same) fail = true;
        if (!try more.layout(a, ids, grids, .{ vc.image_token, vc.video_token.? }, want)) fail = true;
    }

    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    var stream = try cuda.Stream.init(ctx.d, true);
    defer stream.deinit();
    const clip = f32Slice((try readNpy(a, io, ref, "video_pixels.npy")).data);
    if (!try more.video(a, io, ref, vc, clip)) fail = true;
    if (!try more.rope(a, ctx.d, stream)) fail = true;
    const tower = try qv.Tower.load(init.gpa, io, ctx.d, stream, args[1], c);
    defer tower.deinit();
    for (cases) |name| {
        const px = f32Slice((try readNpy(a, io, ref, try std.fmt.allocPrint(a, "{s}_pixels.npy", .{name}))).data);
        const grids = try gridsOf(a, io, ref, name);
        const tokens = px.len / qv.patch_width / 4;
        var out = try cuda.DeviceBuffer.alloc(ctx.d, tokens * c.out_hidden * 2);
        defer out.free();
        const t0 = now(io);
        try tower.encode(px, grids, out.ptr);
        try ctx.synchronize();
        const took = ms(io, t0);
        const got16 = try a.alloc(u16, tokens * c.out_hidden);
        try out.download(0, std.mem.sliceAsBytes(got16));
        const got = try a.alloc(f32, got16.len);
        for (got, got16) |*o, h| o.* = @bitCast(@as(u32, h) << 16);
        std.debug.print("{s} tower: {d} tokens in {d:.1} ms\n", .{ name, tokens, took });
        const f32_name = try std.fmt.allocPrint(a, "{s}_out_fp32.npy", .{name});
        const s32 = compare(f32Slice((try readNpy(a, io, ref, f32_name)).data), got, c.out_hidden);
        report("  against fp32", s32);
        const bf16_name = try std.fmt.allocPrint(a, "{s}_out_bf16.npy", .{name});
        const b16 = f32Slice((try readNpy(a, io, ref, bf16_name)).data);
        report("  against bf16", compare(b16, got, c.out_hidden));
        const own = compare(f32Slice((try readNpy(a, io, ref, f32_name)).data), b16, c.out_hidden).cosine;
        if (s32.cosine < @min(0.999, own)) fail = true; // the checkpoint's bf16 run misses 0.999 on some inputs
    }
    std.debug.print("{s}\n", .{if (fail) "FAIL" else "PASS"});
    return if (fail) 1 else 0;
}

fn gridsOf(a: std.mem.Allocator, io: std.Io, ref: []const u8, name: []const u8) ![]qv.Grid {
    const g = i32Slice((try readNpy(a, io, ref, try std.fmt.allocPrint(a, "{s}_grid.npy", .{name}))).data);
    const out = try a.alloc(qv.Grid, g.len / 3);
    for (out, 0..) |*o, i| {
        if (g[i * 3] != 1) return error.BadFixture; // the processor splits video into one pair a grid
        o.* = .{ .h = @intCast(g[i * 3 + 1]), .w = @intCast(g[i * 3 + 2]) };
    }
    return out;
}

fn readFile(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, name }), a, .limited(1 << 26));
}

const Stats = struct { max_abs: f64, rel: f64, cosine: f64, row_min: f64, rows: usize };

/// `got` against `want`, both row-major with rows of `width`.
fn compare(want: []const f32, got: []const f32, width: usize) Stats {
    std.debug.assert(want.len == got.len);
    var s: Stats = .{ .max_abs = 0, .rel = 0, .cosine = 0, .row_min = 1, .rows = got.len / width };
    var dot: f64 = 0;
    var nw: f64 = 0;
    var ng: f64 = 0;
    var dd: f64 = 0;
    for (0..s.rows) |r| {
        var rd: f64 = 0;
        var rw: f64 = 0;
        var rg: f64 = 0;
        for (want[r * width ..][0..width], got[r * width ..][0..width]) |w0, g0| {
            const w: f64 = w0;
            const g: f64 = g0;
            s.max_abs = @max(s.max_abs, @abs(w - g));
            rd += w * g;
            rw += w * w;
            rg += g * g;
            dd += (w - g) * (w - g);
        }
        dot += rd;
        nw += rw;
        ng += rg;
        if (rw > 0 and rg > 0) s.row_min = @min(s.row_min, rd / @sqrt(rw * rg));
    }
    s.cosine = dot / @sqrt(nw * ng);
    s.rel = @sqrt(dd / nw);
    return s;
}

fn report(name: []const u8, s: Stats) void {
    std.debug.print("{s}: {d} rows, max|d| {e:.3}, rel {e:.3}, cosine {d:.6}, worst row {d:.6}\n", .{
        name, s.rows, s.max_abs, s.rel, s.cosine, s.row_min,
    });
}

const Npy = struct { descr: []const u8, shape: []usize, data: []const u8 };

/// A little-endian C-order .npy (version 1 or 2 header).
fn readNpy(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) !Npy {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 31));
    if (bytes.len < 10 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.BadNpy;
    const v2 = bytes[6] >= 2;
    const hl: usize = if (v2) std.mem.readInt(u32, bytes[8..12], .little) else std.mem.readInt(u16, bytes[8..10], .little);
    const start: usize = if (v2) 12 else 10;
    const header = bytes[start..][0..hl];
    if (std.mem.indexOf(u8, header, "'fortran_order': True") != null) return error.BadNpy;
    const d0 = (std.mem.indexOf(u8, header, "'descr': '") orelse return error.BadNpy) + 10;
    const d1 = std.mem.indexOfScalarPos(u8, header, d0, '\'') orelse return error.BadNpy;
    const s0 = (std.mem.indexOf(u8, header, "'shape': (") orelse return error.BadNpy) + 10;
    const s1 = std.mem.indexOfScalarPos(u8, header, s0, ')') orelse return error.BadNpy;
    var shape: std.ArrayList(usize) = .empty;
    var it = std.mem.tokenizeAny(u8, header[s0..s1], ", ");
    while (it.next()) |tok| try shape.append(a, try std.fmt.parseInt(usize, tok, 10));
    return .{ .descr = header[d0..d1], .shape = shape.items, .data = bytes[start + hl ..] };
}

var f32_arena: std.mem.Allocator = undefined;

/// The npy payload as f32 (copied: the file's bytes need not be 4-aligned in memory).
fn f32Slice(b: []const u8) []const f32 {
    const out = f32_arena.alloc(f32, b.len / 4) catch @panic("out of memory");
    @memcpy(std.mem.sliceAsBytes(out), b[0 .. out.len * 4]);
    return out;
}

fn i32Slice(b: []const u8) []const i32 {
    const out = f32_arena.alloc(i32, b.len / 4) catch @panic("out of memory");
    @memcpy(std.mem.sliceAsBytes(out), b[0 .. out.len * 4]);
    return out;
}

fn now(io: std.Io) i96 {
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn ms(io: std.Io, t0: i96) f64 {
    return @as(f64, @floatFromInt(now(io) - t0)) / 1e6;
}
