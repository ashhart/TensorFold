//! Inkling 2's routed experts at load: the stored bits moved into the XPU kernels' tile order, a layer at a time.
const std = @import("std");
const core = @import("core");
const modelopt = @import("modelopt.zig");
const loop_model = @import("loop_model.zig");
const pack = @import("xpu_experts_pack.zig");

const max_threads = 8;

/// One expert range of a projection, packed apart: experts are independent in both layouts.
const Job = struct {
    nvfp4: bool,
    codes: []const u8,
    scales: []const u8,
    f: []const f32,
    out_codes: []u32,
    out_scales: []u8,
    nout: usize,
    nin: usize,
    err: ?pack.Error = null,

    pub fn run(j: *Job) void {
        const r = if (j.nvfp4)
            pack.pack(j.codes, j.scales, j.f, j.nout, j.nin, j.out_codes, j.out_scales)
        else
            pack.pack8(j.codes, j.scales, j.f.len, j.nout, j.nin, j.out_codes, j.out_scales);
        r catch |e| {
            j.err = e;
        };
    }
};

fn f32At(bytes: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

/// The expert factors of an NVFP4 matrix: bf16(amax) / bf16(denominator) in fp32, as the reference weights take them.
fn factors(gpa: std.mem.Allocator, amax: []const u8, denominator: []const u8, count: usize) ![]f32 {
    const f = try gpa.alloc(f32, count);
    const d = f32At(denominator, 0);
    for (f, 0..) |*x, e| x.* = @floatCast(loop_model.nvfp4OuterFactor(f32At(amax, e), d));
    return f;
}

fn projection(e: anytype, gpa: std.mem.Allocator, ck: *core.Checkpoint, prefix: []const u8, name: []const u8, format: modelopt.Format, count: usize, n: usize, k: usize) !modelopt.Projection {
    var wb: [256]u8 = undefined;
    var sb: [256]u8 = undefined;
    const nv = format == .nvfp4;
    const weight_name = try std.fmt.bufPrint(&wb, "{s}{s}_weight", .{ prefix, name });
    const scale_name = try std.fmt.bufPrint(&sb, "{s}{s}_weight_scale", .{ prefix, name });
    const w = if (nv) try ck.expect(weight_name, .u8, &.{ count, n, k / 2 }) else try ck.expect(weight_name, .f8_e4m3, &.{ count, n, k });
    const s = if (nv) try ck.expect(scale_name, .f8_e4m3, &.{ count, n, k / 16 }) else try ck.expect(scale_name, .u8, &.{ count, n, k / 32 });
    var fac: []f32 = &.{};
    defer gpa.free(fac);
    if (nv) {
        var ab: [256]u8 = undefined;
        var db: [256]u8 = undefined;
        const amax = try ck.expect(try std.fmt.bufPrint(&ab, "{s}{s}_weight_amax", .{ prefix, name }), .f32, &.{count});
        const den = try ck.expect(try std.fmt.bufPrint(&db, "{s}{s}_weight_outer_scale_denominator", .{ prefix, name }), .f32, &.{1});
        fac = try factors(gpa, amax.bytes, den.bytes, count);
    } else fac = try gpa.alloc(f32, count);
    const out_codes = try gpa.alloc(u32, w.bytes.len / 4);
    defer gpa.free(out_codes);
    const out_scales = try gpa.alloc(u8, s.bytes.len);
    defer gpa.free(out_scales);
    var jobs: [max_threads]Job = undefined;
    const t = @min(max_threads, count);
    const per = (count + t - 1) / t;
    const code_stride = w.bytes.len / count;
    const scale_stride = s.bytes.len / count;
    var made: usize = 0;
    var e0: usize = 0;
    while (e0 < count) : (e0 += per) {
        const e1 = @min(count, e0 + per);
        jobs[made] = .{
            .nvfp4 = nv,
            .codes = w.bytes[e0 * code_stride .. e1 * code_stride],
            .scales = s.bytes[e0 * scale_stride .. e1 * scale_stride],
            .f = fac[e0..e1],
            .out_codes = out_codes[e0 * code_stride / 4 .. e1 * code_stride / 4],
            .out_scales = out_scales[e0 * scale_stride .. e1 * scale_stride],
            .nout = n,
            .nin = k,
        };
        made += 1;
    }
    var threads: [max_threads]?std.Thread = @splat(null);
    for (1..made) |j| {
        threads[j] = std.Thread.spawn(.{}, Job.run, .{&jobs[j]}) catch null;
        if (threads[j] == null) jobs[j].run();
    }
    jobs[0].run();
    for (threads[0..made]) |th| if (th) |x| x.join();
    for (jobs[0..made]) |j| if (j.err) |err| return err;
    var p: modelopt.Projection = .{ .codes = try e.put(std.mem.sliceAsBytes(out_codes)), .scales = try e.put(out_scales), .n = @intCast(n), .k = @intCast(k) };
    if (nv) p.amax = try e.put(std.mem.sliceAsBytes(fac));
    return p;
}

/// A layer's two projections in the kernels' order; NVFP4 keeps its factors in `amax`, MXFP8 reads none.
pub fn load(e: anytype, gpa: std.mem.Allocator, ck: *core.Checkpoint, prefix: []const u8, format: modelopt.Format, count: usize, hidden: usize, intermediate: usize) !modelopt.Layer {
    if (count == 0 or hidden % 128 != 0 or intermediate % 128 != 0) return error.BadExperts;
    return .{
        .format = format,
        .experts = @intCast(count),
        .w13 = try projection(e, gpa, ck, prefix, "w13", format, count, 2 * intermediate, hidden),
        .w2 = try projection(e, gpa, ck, prefix, "w2", format, count, hidden, intermediate),
    };
}
