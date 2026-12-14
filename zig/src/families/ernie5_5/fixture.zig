//! An ERNIE 5.5 model folder from synth.zig's weights: config.json and model.safetensors, written tensor by tensor.
const std = @import("std");
const synth = @import("synth.zig");

const DType = @FieldType(synth.Spec, "dtype");

/// Where each tensor's bytes start, and the data region after the padded header: 16 bytes, as checkpoint_fixture's.
const alignment = 16;
/// The bytes filled and written at a time, so a release-wide tensor never sits whole in memory.
const chunk = 1 << 20;

fn tag(d: DType) error{SynthDtype}![]const u8 {
    return switch (d) {
        .bf16 => "BF16",
        .f32 => "F32",
        .f8_e4m3 => "F8_E4M3",
        .f8_e8m0 => "F8_E8M0",
        .i8 => "I8",
        else => error.SynthDtype,
    };
}

fn size(s: synth.Spec) u64 {
    var n: u64 = s.dtype.size();
    for (s.dims) |d| n *= d;
    return n;
}

fn ends(name: []const u8, tail: []const u8) bool {
    return std.mem.endsWith(u8, name, tail);
}

/// Elements `start` .. of `s` in a checkpoint far from ties (Kolibri's decisive fixture), `topk` experts a token.
fn decisiveFill(s: synth.Spec, topk: u32, start: u64, out: []u8) !void {
    if (ends(s.name, "lm_head.multimax_ts")) return @memset(out, 0); // MultiMax: the identity
    if (ends(s.name, "lm_head.weight")) return headFill(s, start, out);
    try synth.fill(s.name, s.dtype, s.dims, start, out);
    if (ends(s.name, ".gate.weight") or ends(s.name, ".gate.weight_1")) { // routers at 2^-7 (not wgate)
        scaleBf16(out, -7);
    } else if (ends(s.name, "e_score_correction_bias")) { // levels topk .. 1 over both halves, then -1, -2
        const experts = s.dims[0];
        const half = experts / 2;
        var rest: f32 = 0;
        var level: [synth.config.max_experts]f32 = undefined;
        for (0..experts) |e| {
            const i = if (e < half) 2 * e else 2 * (e - half) + 1; // the favourite order: 0, half, 1, half + 1, ...
            level[e] = if (i < topk) @floatFromInt(topk - i) else blk: {
                rest -= 1;
                break :blk rest;
            };
        }
        const vals = std.mem.bytesAsSlice(u32, out);
        if (start + vals.len > experts) return error.SynthShape; // the levels end with the tensor
        for (vals, start..) |*v, e| v.* = std.mem.nativeToLittle(u32, @bitCast(level[e]));
    }
}

/// bf16 values times 2^e: exact on the bf16 grid away from its smallest exponents.
fn scaleBf16(out: []u8, e: i32) void {
    for (std.mem.bytesAsSlice(u16, out)) |*v| {
        const x: f32 = @bitCast(@as(u32, std.mem.littleToNative(u16, v.*)) << 16);
        v.* = std.mem.nativeToLittle(u16, @intCast(@as(u32, @bitCast(std.math.ldexp(x, e))) >> 16));
    }
}

/// The head: row v the embedding's row v + 1 at 2^-10, so greedy steps to the id below and sampling sees margins < 1.
fn headFill(s: synth.Spec, start: u64, out: []u8) !void {
    if (s.dims.len != 2) return error.SynthShape; // [vocab][hidden], the embedding's shape that it copies
    const rows = s.dims[0];
    const cols = s.dims[1];
    if (out.len % s.dtype.size() != 0) return error.SynthShape; // whole elements, as synth.fill asks
    var e = start;
    var o: usize = 0;
    while (o < out.len) {
        const c = e % cols;
        const take: usize = @intCast(@min(cols - c, (out.len - o) / 2));
        try synth.fill("model.embed_tokens.weight", s.dtype, s.dims, ((e / cols + 1) % rows) * cols + c, out[o..][0 .. take * 2]);
        e += take;
        o += take * 2;
    }
    scaleBf16(out, -10);
}

/// `dir`/`name` holding `specs` in order, header first; synth.fill's bytes, or decisiveFill's when `topk` is set.
pub fn writeTensors(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, specs: []const synth.Spec, topk: ?u32) !void {
    var header: std.Io.Writer.Allocating = .init(gpa);
    defer header.deinit();
    const w = &header.writer;
    try w.writeByte('{');
    var at: u64 = 0;
    for (specs, 0..) |s, i| {
        at = std.mem.alignForward(u64, at, alignment);
        try w.print("{s}\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ if (i == 0) "" else ",", s.name, try tag(s.dtype) });
        for (s.dims, 0..) |d, j| try w.print("{s}{d}", .{ if (j == 0) "" else ",", d });
        try w.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + size(s) });
        at += size(s);
    }
    try w.writeByte('}');
    const pad = (alignment - (8 + header.written().len) % alignment) % alignment;
    for (0..pad) |_| try w.writeByte(' ');
    const file = try dir.createFile(io, name, .{});
    defer file.close(io);
    var buf: [64 * 1024]u8 = undefined;
    var out = file.writer(io, &buf);
    try out.interface.writeInt(u64, header.written().len, .little);
    try out.interface.writeAll(header.written());
    const bytes = try gpa.alloc(u8, chunk);
    defer gpa.free(bytes);
    at = 0;
    for (specs) |s| {
        const begin = std.mem.alignForward(u64, at, alignment);
        try out.interface.splatByteAll(0, @intCast(begin - at));
        const total = size(s);
        var done: u64 = 0;
        while (done < total) {
            const n: usize = @intCast(@min(chunk, total - done));
            const start = done / s.dtype.size();
            if (topk) |k| try decisiveFill(s, k, start, bytes[0..n]) else try synth.fill(s.name, s.dtype, s.dims, start, bytes[0..n]);
            try out.interface.writeAll(bytes[0..n]);
            done += n;
        }
        at = begin + total;
    }
    try out.interface.flush();
}

/// `dir`/config.json as `json` and `dir`/model.safetensors with the config's weight map, decisive or synth's alone.
pub fn write(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, json: []const u8, decisive: bool) !void {
    var problem: synth.config.Problem = .{};
    const c = try synth.config.parse(gpa, json, &problem);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
    try writeTensors(gpa, io, dir, "model.safetensors", try synth.specs(arena.allocator(), &c), if (decisive) c.moe.topk else null);
}
