//! Synthetic ERNIE 5.5 weights for the layer gates, made from each tensor's name (tools/zig/ernie5_5_synth.py too).
const std = @import("std");
const st = @import("safetensors");
/// The config and weight map these weights follow, for modules that import this one (load.zig).
pub const config = @import("config.zig");
pub const names = @import("names.zig");

/// The release's sizes for the weight map's `any` dims (fixtures/release_header.txt): the VHA rank, MultiMax's pieces.
pub const vha_rank = 16;
pub const multimax_pieces = 4;

/// 32-bit FNV-1a of a tensor name: its seed.
pub fn fnv1a(name: []const u8) u32 {
    var h: u32 = 0x811C9DC5;
    for (name) |b| h = (h ^ b) *% 0x01000193;
    return h;
}

/// A 32-bit hash of (seed, index), as tools/zig/k3_synth.py's.
pub fn mix(seed: u32, i: u32) u32 {
    var x = i ^ (seed *% 0x9E3779B9);
    x ^= x >> 16;
    x *%= 0x7FEB352D;
    x ^= x >> 15;
    x *%= 0x846CA68B;
    return x ^ (x >> 16);
}

/// An FP8 E4M3 code the fill makes: exponent field 6 to 9, so a normal value from 2^-1 to 7.5, never NaN.
pub fn code8Value(code: u8) f64 {
    const v = std.math.ldexp(1 + @as(f64, @floatFromInt(code & 7)) / 8, @as(i32, (code >> 3) & 15) - 7);
    return if (code & 0x80 != 0) -v else v;
}

/// The RMS of the fill's E4M3 codes over their exponents and mantissas, which the block scales divide by.
pub fn code8Rms() f64 {
    var s: f64 = 0;
    for (6..10) |e| for (0..8) |m| {
        const v = code8Value(@intCast(e << 3 | m));
        s += v * v;
    };
    return @sqrt(s / 32);
}

fn roundHalfUp(x: f64) i32 {
    return @intFromFloat(@floor(x + 0.5));
}

/// The exponent that puts a fan_in-wide row of 'w' values (a byte minus 128, rms ~74) at unit scale, as k3_synth's.
pub fn fanExp(fan_in: u64) i32 {
    return roundHalfUp(std.math.log2(74.0 * @sqrt(@as(f64, @floatFromInt(fan_in))))) - 1;
}

/// The exponent of the block scales that puts a fan_in-wide row of the fill's E4M3 codes at unit scale.
pub fn scaleExp(fan_in: u64) i32 {
    return roundHalfUp(std.math.log2(code8Rms() * @sqrt(@as(f64, @floatFromInt(fan_in)))));
}

pub const Kind = enum { byte, e8, code8, pow2, one, w };
pub const Rule = struct { kind: Kind, e0: i32 };

fn ends(name: []const u8, tail: []const u8) bool {
    return std.mem.endsWith(u8, name, tail);
}

/// The fill of a tensor: its kind and base exponent, from its dtype and then its name.
pub fn rule(name: []const u8, dtype: st.DType, dims: []const u64) error{SynthDtype}!Rule {
    switch (dtype) {
        .i8 => return .{ .kind = .byte, .e0 = 0 },
        .f8_e8m0 => return .{ .kind = .e8, .e0 = 7 },
        .f8_e4m3 => return .{ .kind = .code8, .e0 = 0 },
        .bf16, .f32 => {},
        else => return error.SynthDtype,
    }
    if (ends(name, "_scale_inv")) return .{ .kind = .pow2, .e0 = scaleExp(128 * dims[dims.len - 1]) };
    if (ends(name, "norm.weight") or ends(name, "routed_scaling_factor_param")) return .{ .kind = .one, .e0 = 0 };
    if (ends(name, "bias")) return .{ .kind = .w, .e0 = 8 };
    if (ends(name, "mapping_proj.weight") or ends(name, "hc_head_fn")) return .{ .kind = .w, .e0 = fanExp(dims[0]) };
    if (ends(name, "embed_tokens.weight")) return .{ .kind = .w, .e0 = 7 };
    return .{ .kind = .w, .e0 = if (dims.len == 2) fanExp(dims[1]) else 6 };
}

/// One element from its hash: a byte, an E8M0 or E4M3 code, or an exact float (as f32 bits).
fn value(x: u32, r: Rule) u32 {
    return switch (r.kind) {
        .byte => x & 0xFF,
        .e8 => @intCast(127 - r.e0 - @as(i32, @intCast((x >> 8) & 3))),
        .code8 => ((x >> 8) & 1) << 7 | (6 + ((x >> 9) & 3)) << 3 | (x & 7),
        .pow2 => @bitCast(std.math.ldexp(@as(f32, 1), -(r.e0 + @as(i32, @intCast((x >> 8) & 1))))),
        .one => @bitCast(1 + (@as(f32, @floatFromInt(x & 63)) - 32) / 128),
        .w => @bitCast(std.math.ldexp(@as(f32, @floatFromInt(@as(i32, @intCast(x & 0xFF)) - 128)), -(r.e0 + @as(i32, @intCast((x >> 8) & 3))))),
    };
}

/// Elements start .. start + out.len / dtype size of tensor `name` into `out`, little-endian.
pub fn fill(name: []const u8, dtype: st.DType, dims: []const u64, start: u64, out: []u8) error{ SynthDtype, SynthShape }!void {
    const r = try rule(name, dtype, dims);
    const size = dtype.size();
    if (out.len % size != 0 or start + out.len / size > std.math.maxInt(u32)) return error.SynthShape;
    const seed = fnv1a(name);
    for (0..out.len / size) |n| {
        const v = value(mix(seed, @intCast(start + n)), r);
        const at = out[n * size ..][0..size];
        switch (size) {
            1 => at[0] = @intCast(v),
            2 => std.mem.writeInt(u16, at[0..2], @intCast(v >> 16), .little), // bf16: the values are on its grid
            4 => std.mem.writeInt(u32, at[0..4], v, .little),
            else => unreachable,
        }
    }
}

/// A tensor of the weight map with its `any` dims at the release's sizes.
pub const Spec = struct { name: []const u8, dtype: st.DType, dims: []const u64 };

/// Every tensor `names.all` gives for `c`, with the VHA rank and MultiMax's pieces filled in.
pub fn specs(arena: std.mem.Allocator, c: *const config.Config) ![]Spec {
    var sink: struct {
        a: std.mem.Allocator,
        out: std.ArrayList(Spec) = .empty,
        pub fn put(s: *@This(), name: []const u8, dtype: st.DType, dims: []const u64) !void {
            const d = try s.a.dupe(u64, dims);
            for (d) |*x| if (x.* == names.any) {
                x.* = if (std.mem.indexOf(u8, name, "multimax_") != null) multimax_pieces else vha_rank;
            };
            try s.out.append(s.a, .{ .name = try s.a.dupe(u8, name), .dtype = dtype, .dims = d });
        }
    } = .{ .a = arena };
    try names.all(c, &sink);
    return sink.out.items;
}
