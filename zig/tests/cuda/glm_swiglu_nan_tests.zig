//! GLM's and Ling's SwiGLU on the device: each bf16 gate or up by edge partners; NaN kept, other bits unchanged.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const image align(16) = @embedFile("fatbin_contract_glm_swiglu").*;

const partners = [_]u32{
    0x7fc00000, 0xffc00000, 0x7f800001, 0x00000000, 0x80000000, 0x00010000, 0x80400000,
    0x3f800000, 0xc0400000, 0x40e00000, 0x40f00000, 0x7f800000, 0xff800000,
};

/// Each bf16 gate, then up, beside each partner: NaN in, NaN out; GLM's order keeps the old clamps' other bits.
fn sweep(gpu: check.Gpu, s: cuda.Stream, mod: cuda.Module, lim: f32) !usize {
    const n = 2 * partners.len << 16;
    const a = gpu.gpa;
    const gates = try a.alloc(u32, n);
    defer a.free(gates);
    const ups = try a.alloc(u32, n);
    defer a.free(ups);
    for (0..1 << 16) |b| for (partners, 0..) |p, j| {
        const at = 2 * (b * partners.len + j);
        const v: u32 = @as(u32, @intCast(b)) << 16;
        gates[at] = v;
        ups[at] = p;
        gates[at + 1] = p;
        ups[at + 1] = v;
    };
    var g = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(gates));
    defer g.free();
    var u = try cuda.DeviceBuffer.fromHost(gpu.d, std.mem.sliceAsBytes(ups));
    defer u.free();
    var out = try cuda.DeviceBuffer.alloc(gpu.d, n * 3 * 4);
    defer out.free();
    var args: cuda.Args = .{};
    args.add(g.ptr);
    args.add(u.ptr);
    args.add(out.ptr);
    args.add(lim);
    args.add(@as(i32, @intCast(n)));
    try cuda.launch.launch(try mod.function("tf_ctl_glm_swiglu"), .{ .grid = .{ .x = @intCast((n + 255) / 256) }, .block = .{ .x = 256 } }, s, &args);
    try s.synchronize();
    const got = try a.alloc([3]f32, n);
    defer a.free(got);
    try out.download(0, std.mem.sliceAsBytes(got));
    var hidden: usize = 0; // NaN inputs the old clamps turned into a number
    for (got, gates, ups) |o, gate, up| {
        const nan = std.math.isNan(@as(f32, @bitCast(gate))) or std.math.isNan(@as(f32, @bitCast(up)));
        const now: u32 = @bitCast(o[0]);
        const old: u32 = @bitCast(o[2]);
        const same = now == old or (std.math.isNan(o[0]) and std.math.isNan(o[2]));
        try check.expect(if (nan) std.math.isNan(o[0]) else same, "GLM swiglu(0x{x:0>8}, 0x{x:0>8}) at {d}: 0x{x:0>8}, the old clamps gave 0x{x:0>8}", .{ gate, up, lim, now, old });
        try check.expect(!nan or std.math.isNan(o[1]), "Ling swiglu(0x{x:0>8}, 0x{x:0>8}) at {d}: 0x{x:0>8}", .{ gate, up, lim, @as(u32, @bitCast(o[1])) });
        if (nan and !std.math.isNan(o[2])) hidden += 1;
    }
    return hidden;
}

pub fn run(gpu: check.Gpu, s: cuda.Stream) !void {
    var mod = try cuda.Module.load(gpu.d, &image);
    defer mod.unload();
    for ([_]f32{ 7, std.math.inf(f32) }) |lim| {
        const hidden = try sweep(gpu, s, mod, lim);
        try check.expect(hidden > 0, "the old GLM clamps hid no NaN at {d}: the control is dead", .{lim});
        check.pass("GLM and Ling SwiGLU at limit {d}: {d} pairs, NaN stays NaN ({d} hidden before), other bits unchanged", .{ lim, 2 * partners.len << 16, hidden });
    }
}
