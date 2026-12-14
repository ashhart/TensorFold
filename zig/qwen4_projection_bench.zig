//! One BF16 Qwen4 projection on Metal, scalar body against wide body: median GPU time, GB/s and an output bit check.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const wo = core.weight_only;
const W = core.weight_only_wide.Adapter(wo, mtl);
const Body = core.weight_only_wide.Body;
const Setup = struct { p: wo.Params, x: mtl.Buffer, w: mtl.Buffer, empty: mtl.Buffer, out: [2]mtl.Buffer };
fn view(b: mtl.Buffer) W.View {
    return .{ .buffer = b, .len = b.length() };
}
fn run(k: *const W.Kernels, queue: mtl.Queue, s: Setup, body: Body) !f64 {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const e = cb.compute(.serial);
    try k.encode(e, body, s.p, view(s.x), view(s.w), view(s.empty), view(s.empty), view(s.out[@backingInt(body)]));
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("projection GPU failure: {s}", .{msg});
        return error.ProjectionGpuFailure;
    }
    const seconds = cb.gpuSeconds();
    if (!std.math.isFinite(seconds) or seconds <= 0) return error.GpuTimestampUnavailable;
    return seconds;
}
fn median(v: []f64) f64 {
    std.mem.sort(f64, v, {}, std.sort.asc(f64));
    return if (v.len % 2 == 1) v[v.len / 2] else (v[v.len / 2 - 1] + v[v.len / 2]) / 2;
}
fn shape(device: mtl.Device, queue: mtl.Queue, k: *const W.Kernels, n: usize, kk: usize, rows: usize, repeats: usize) !void {
    const opts = mtl.ResourceOptions.shared;
    const p: wo.Params = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(kk), .format = .bf16, .group = 64, .scale_kind = .bf16 };
    const sizes = try wo.validate(p);
    const s: Setup = .{ .p = p, .x = try device.buffer(sizes.x, opts), .w = try device.buffer(sizes.weight, opts), .empty = try device.buffer(16, opts), .out = .{ try device.buffer(sizes.out, opts), try device.buffer(sizes.out, opts) } };
    defer for ([_]mtl.Buffer{ s.x, s.w, s.empty, s.out[0], s.out[1] }) |b| b.deinit();
    var prng = std.Random.DefaultPrng.init(n * 31 + kk);
    const r = prng.random();
    for (s.x.slice(u16, sizes.x / 2)) |*v| v.* = (r.int(u16) & 0x807f) | 0x3e00;
    for (s.w.slice(u16, sizes.weight / 2)) |*v| v.* = (r.int(u16) & 0x807f) | 0x3c00;
    for (s.out) |o| @memset(o.contents()[0..sizes.out], 0xff);
    const picked = k.pick(.wide, p, view(s.x), view(s.w));
    if (picked != core.weight_only_wide.forRows(.wide, rows)) return error.ProjectionDispatch;
    var times: [2][100]f64 = undefined;
    for (0..3) |_| for ([_]Body{ .scalar, .wide }) |body| {
        _ = try run(k, queue, s, body);
    };
    for (0..repeats) |i| for ([_]Body{ .scalar, .wide }) |body| {
        times[@backingInt(body)][i] = try run(k, queue, s, body);
    };
    const same = std.mem.eql(u8, s.out[0].contents()[0..sizes.out], s.out[1].contents()[0..sizes.out]);
    const bytes: f64 = @floatFromInt(sizes.x + sizes.weight + sizes.out);
    const old = median(times[1][0..repeats]);
    const new = median(times[0][0..repeats]);
    std.debug.print("n={d} k={d} rows={d} picked={t} repeats={d} scalar_us={d:.2} scalar_gbs={d:.1} candidate_us={d:.2} candidate_gbs={d:.1} outputs_equal={}\n", .{ n, kk, rows, picked, repeats, old * 1e6, bytes / old / 1e9, new * 1e6, bytes / new / 1e9, same });
    if (!same) return error.ProjectionOutputsDiffer;
}
/// tf-qwen4-projection-bench [N K] [--rows M] [--repeats R]: Ultra BF16 shapes; M defaults to 1, R to 20.
pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var repeats: usize = 20;
    var rows: usize = 1;
    var one: ?[2]usize = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--repeats") and i + 1 < args.len) {
            repeats = try std.fmt.parseInt(usize, args[i + 1], 10);
            i += 1;
        } else if (std.mem.eql(u8, args[i], "--rows") and i + 1 < args.len) {
            rows = try std.fmt.parseInt(usize, args[i + 1], 10);
            i += 1;
        } else if (i + 1 < args.len) {
            one = .{ try std.fmt.parseInt(usize, args[i], 10), try std.fmt.parseInt(usize, args[i + 1], 10) };
            i += 1;
        } else return error.InvalidArguments;
    }
    if (repeats == 0 or repeats > 100 or rows == 0 or rows > wo.max_rows) return error.InvalidArguments;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    const a = std.heap.page_allocator;
    const header = @embedFile("kernels/metal/core/weight_only.h");
    const scalar = try W.scalarSource(a, header, @embedFile("kernels/metal/core/weight_only.metal"), false);
    defer a.free(scalar);
    const wide = try W.source(a, header, @embedFile("kernels/metal/core/weight_only_wide.h"), @embedFile("kernels/metal/core/weight_only_wide.metal"), false);
    defer a.free(wide);
    var k = try W.Kernels.load(device, scalar, wide, false);
    defer k.deinit();
    if (one) |s| return shape(device, queue, &k, s[0], s[1], rows, repeats);
    for (core.weight_only_wide.ultra) |s| try shape(device, queue, &k, s[0], s[1], rows, repeats);
}
