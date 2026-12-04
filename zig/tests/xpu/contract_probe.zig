//! The card's own log and rsqrt, run on the exact fp32 arguments a host model reaches (contract_probe.cl).
const std = @import("std");
const xpu = @import("xpu");
const rig_ = @import("contract_rig.zig");

pub const Fn = enum { exp, log, rsqrt, erf };

/// `out[i]` = the card's `f(in[i])`; the buffers are the rig's scratch, so the case's inputs and outputs are untouched.
pub fn run(r: *rig_.Rig, f: Fn, in: []const f32, out: []f32) !void {
    return runIn(r, .builtins, f, in, out);
}

/// The same in another image: the glue's own module, where its builtins are compiled as its kernels are.
pub fn runIn(r: *rig_.Rig, img: rig_.Image, f: Fn, in: []const f32, out: []f32) !void {
    std.debug.assert(in.len == out.len);
    if (in.len == 0) return;
    const name: [:0]const u8 = switch (f) {
        .exp => "probe_exp",
        .log => "probe_log",
        .rsqrt => "probe_rsqrt",
        .erf => "probe_erf",
    };
    var k = try r.dev.kernel(img, name, .{ 16, 1, 1 });
    defer k.deinit();
    const x = try r.scratch(in.len * 4);
    const y = try r.scratch(in.len * 4);
    try r.put(x, std.mem.sliceAsBytes(in));
    try r.launch(k, .{ @intCast((in.len + 15) / 16), 1, 1 }, .{ x, y, @as(i32, @intCast(in.len)) });
    @memcpy(std.mem.sliceAsBytes(out), try r.bytes(y, in.len * 4));
}

/// `out[i]` = the card's `tanh(in[i] / cap) * cap`, compiled in the glue's module as `ink2_softcap` is.
pub fn softcap(r: *rig_.Rig, in: []const f32, cap: f32, out: []f32) !void {
    std.debug.assert(in.len == out.len);
    if (in.len == 0) return;
    var k = try r.dev.kernel(.probe_glue, "probe_softcap", .{ 16, 1, 1 });
    defer k.deinit();
    const x = try r.scratch(in.len * 4);
    const y = try r.scratch(in.len * 4);
    try r.put(x, std.mem.sliceAsBytes(in));
    try r.launch(k, .{ @intCast((in.len + 15) / 16), 1, 1 }, .{ x, y, @as(i32, @intCast(in.len)), cap });
    @memcpy(std.mem.sliceAsBytes(out), try r.bytes(y, in.len * 4));
}

/// bf16 bits as the kernels' `bf` gives them.
pub fn bf32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// The kernels' `to_bf`: round to nearest even, a NaN quieted by its top mantissa bit.
pub fn toBf(f: f32) u16 {
    const u: u32 = @bitCast(f);
    if (u & 0x7fffffff > 0x7f800000) return @intCast((u >> 16) | 0x40);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// The kernels' `bfr`: a value rounded to bf16 and back.
pub fn bfr(f: f32) f32 {
    return bf32(toBf(f));
}

/// What `sub_group_reduce_add` makes of 16 lanes on the card: halves onto halves, 8 then 4 then 2 then 1.
pub fn reduce16(lane: [16]f32) f32 {
    var v = lane;
    var half: usize = 8;
    while (half > 0) : (half /= 2) for (0..half) |i| {
        v[i] += v[i + half];
    };
    return v[0];
}
